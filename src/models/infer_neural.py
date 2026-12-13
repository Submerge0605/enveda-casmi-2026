"""Unified GPU batch inference adapters for our two custom H100/A100 neural models.

1. `MultiSpecScorerAdapter`: encodes all spectra of a `MoleculeQuery` once into a molecule
   embedding z_spec, then batch-scores all Top-K candidate structures in <1 ms on GPU.
2. `ForwardMS2VerifierAdapter`: predicts conditioned bidirectional MS/MS spectra for Top-80
   same-formula candidates under each query spectrum's exact adduct & collision energy,
   returning cosine similarity and Top-10 observed peak explanation scores.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem

from colab.train_multispec_a100 import ADDUCT_TO_ID, parse_ce_stats
from src.data.candidate_pool import MoleculeQuery
from src.features.domain_prior import compute_stereo_free_descriptors, mol_to_morgan_bits
from src.models.forward_ms2 import ConditionalForwardMS2Verifier, bin_spectrum_sqrt
from src.models.graph_forward_ms2 import GraphForwardMS2Verifier, collate_graphs, mol_to_graph_arrays
from src.models.graph_multispec import GraphMultiSpecContrastiveScorer
from src.models.multispec_scorer import MultiSpecContrastiveScorer

_ADDUCT_PRIORITY: Dict[str, float] = {
    "[M+H]+": 3.0,
    "[M-H]-": 3.0,
    "[M+NH4]+": 1.6,
    "[M+FA-H]-": 1.6,
    "[M+H-H2O]+": 1.4,
    "[M-H2O-H]-": 1.2,
    "[M+Cl]-": 0.9,
    "[M+Na]+": 0.8,
    "[M+K]+": 0.6,
}


def select_prioritized_spectra(spectra: Sequence[dict], max_k: int) -> List[dict]:
    """Select up to `max_k` spectra prioritizing high-SNR adducts ([M+H]+/[M-H]-), polarity diversity, and peak richness."""
    if len(spectra) <= max_k:
        return list(spectra)

    def _rank_key(sp: dict) -> Tuple[float, int]:
        pri = _ADDUCT_PRIORITY.get(str(sp.get("adduct", "")), 0.7)
        npks = len(sp.get("mzs", []))
        return (pri * float(np.log1p(max(npks, 1))), npks)

    pos = sorted([s for s in spectra if not str(s.get("ion_mode", "")).strip().lower().startswith("neg")], key=_rank_key, reverse=True)
    neg = sorted([s for s in spectra if str(s.get("ion_mode", "")).strip().lower().startswith("neg")], key=_rank_key, reverse=True)
    if pos and neg and max_k >= 2:
        # Interleave strongest positive and negative spectra so neither polarity is crowded out
        out: List[dict] = []
        i = j = 0
        while len(out) < max_k and (i < len(pos) or j < len(neg)):
            if i < len(pos):
                out.append(pos[i])
                i += 1
            if len(out) < max_k and j < len(neg):
                out.append(neg[j])
                j += 1
        return out
    return sorted(spectra, key=_rank_key, reverse=True)[:max_k]


_RAW_MOL_FEAT_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
_RAW_MOL_CACHE_MAX = 200_000
_RAW_GRAPH_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_RAW_GRAPH_CACHE_MAX = 80_000


def _get_raw_graph(smi: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cached = _RAW_GRAPH_CACHE.get(smi)
    if cached is not None:
        return cached
    mol = Chem.MolFromSmiles(smi)
    g = mol_to_graph_arrays(mol)
    if len(_RAW_GRAPH_CACHE) >= _RAW_GRAPH_CACHE_MAX:
        _RAW_GRAPH_CACHE.clear()
    _RAW_GRAPH_CACHE[smi] = g
    return g


def _get_raw_mol_features(smi: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return bit-packed Morgan2048 (256 uint8) + raw 25 stereo-free descriptors, shared across all folds/models."""
    cached = _RAW_MOL_FEAT_CACHE.get(smi)
    if cached is not None:
        return cached
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        fp_packed = np.packbits(mol_to_morgan_bits(mol, 2048).astype(np.uint8))
        raw_d = compute_stereo_free_descriptors(mol).astype(np.float32)
    else:
        fp_packed = np.zeros(256, dtype=np.uint8)
        raw_d = np.zeros(25, dtype=np.float32)
    pair = (fp_packed, raw_d)
    if len(_RAW_MOL_FEAT_CACHE) >= _RAW_MOL_CACHE_MAX:
        _RAW_MOL_FEAT_CACHE.clear()
    _RAW_MOL_FEAT_CACHE[smi] = pair
    return pair


class _StructFeaturizerCache:
    """Shared-RDKit featurizer producing (Morgan 2048 bits, model-standardized 25 descriptors) per candidate SMILES."""

    def __init__(self, desc_mean: np.ndarray, desc_std: np.ndarray) -> None:
        self.mean = desc_mean.reshape(1, -1).astype(np.float32)
        self.std = desc_std.reshape(1, -1).astype(np.float32)

    def get_batch(self, smiles_list: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        n = len(smiles_list)
        if n == 0:
            return np.zeros((0, 2048), dtype=np.float32), np.zeros((0, 25), dtype=np.float32)
        packed = np.empty((n, 256), dtype=np.uint8)
        raw_descs = np.empty((n, 25), dtype=np.float32)
        for i, smi in enumerate(smiles_list):
            fp_p, rd = _get_raw_mol_features(smi)
            packed[i] = fp_p
            raw_descs[i] = rd
        fps = np.unpackbits(packed, axis=1).astype(np.float32)
        descs = np.clip((raw_descs - self.mean) / (self.std + 1e-6), -8.0, 8.0).astype(np.float32)
        return fps, descs


class MultiSpecScorerAdapter:
    """Loads MultiSpecContrastiveScorer weights and scores candidate SMILES lists per MoleculeQuery."""

    def __init__(
        self,
        model: MultiSpecContrastiveScorer,
        desc_mean: np.ndarray,
        desc_std: np.ndarray,
        device: Optional[torch.device] = None,
        max_spectra: int = 8,
        max_peaks: int = 128,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.cache = _StructFeaturizerCache(desc_mean, desc_std)
        self.max_spectra = max_spectra
        self.max_peaks = max_peaks

    @classmethod
    def from_checkpoint_dir(
        cls,
        ckpt_dir: Path,
        d_model: Optional[int] = None,
        n_layers: Optional[int] = None,
        n_heads: Optional[int] = None,
        embed_dim: Optional[int] = None,
    ) -> "MultiSpecScorerAdapter":
        ckpt_dir = Path(ckpt_dir)
        cfg = {}
        cfg_path = ckpt_dir / "model_config.json"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        dm = d_model if d_model is not None else int(cfg.get("d_model", 512))
        nl = n_layers if n_layers is not None else int(cfg.get("n_layers", 6))
        nh = n_heads if n_heads is not None else int(cfg.get("n_heads", 8))
        ed = embed_dim if embed_dim is not None else int(cfg.get("embed_dim", 256))
        scaler = np.load(ckpt_dir / "desc_scaler.npz")
        model = MultiSpecContrastiveScorer(d_model=dm, n_heads=nh, n_layers=nl, embed_dim=ed)
        state = torch.load(ckpt_dir / "best_weights.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return cls(model, scaler["mean"], scaler["std"])

    @torch.no_grad()
    def score_candidates(self, query: MoleculeQuery, candidate_smiles: Sequence[str]) -> np.ndarray:
        if not candidate_smiles or not query.spectra:
            return np.zeros(len(candidate_smiles), dtype=np.float32)

        specs = select_prioritized_spectra(query.spectra, self.max_spectra)
        s_len = len(specs)
        peak_mzs = np.zeros((1, s_len, self.max_peaks), dtype=np.float32)
        peak_ints = np.zeros((1, s_len, self.max_peaks), dtype=np.float32)
        peak_mask = np.zeros((1, s_len, self.max_peaks), dtype=bool)
        pre_mz = np.zeros((1, s_len), dtype=np.float32)
        add_id = np.zeros((1, s_len), dtype=np.int64)
        ce_stats = np.zeros((1, s_len, 4), dtype=np.float32)
        spec_mask = np.ones((1, s_len), dtype=bool)

        for i, sp in enumerate(specs):
            npk = min(len(sp["mzs"]), self.max_peaks)
            if npk > 0:
                peak_mzs[0, i, :npk] = sp["mzs"][:npk].astype(np.float32)
                peak_ints[0, i, :npk] = sp["ints"][:npk].astype(np.float32)
                peak_mask[0, i, :npk] = True
            pre_mz[0, i] = float(sp["precursor_mz"])
            add_id[0, i] = ADDUCT_TO_ID.get(sp["adduct"], 0)
            ce_stats[0, i] = parse_ce_stats(sp.get("ce_ev"))

        z_spec, _ = self.model.encode_molecule_spectra(
            torch.from_numpy(peak_mzs).to(self.device),
            torch.from_numpy(peak_ints).to(self.device),
            torch.from_numpy(peak_mask).to(self.device),
            torch.from_numpy(pre_mz).to(self.device),
            torch.from_numpy(add_id).to(self.device),
            torch.from_numpy(ce_stats).to(self.device),
            torch.from_numpy(spec_mask).to(self.device),
        )  # [1, E]

        fps, descs = self.cache.get_batch(candidate_smiles)
        z_cand = self.model.encode_structure(
            torch.from_numpy(fps).to(self.device),
            torch.from_numpy(descs).to(self.device),
        )  # [N, E]

        scores = (z_cand @ z_spec.squeeze(0)).float().cpu().numpy()
        return scores.astype(np.float32)


class ForwardMS2VerifierAdapter:
    """Loads ConditionalForwardMS2Verifier weights and scores Top-K isomers against query spectra."""

    def __init__(
        self,
        model: ConditionalForwardMS2Verifier,
        desc_mean: np.ndarray,
        desc_std: np.ndarray,
        device: Optional[torch.device] = None,
        max_eval_spectra: int = 3,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.cache = _StructFeaturizerCache(desc_mean, desc_std)
        self.max_eval_spectra = max_eval_spectra

    @classmethod
    def from_checkpoint_dir(
        cls,
        ckpt_dir: Path,
        hidden_dim: Optional[int] = None,
        n_blocks: Optional[int] = None,
        bin_width: Optional[float] = None,
    ) -> "ForwardMS2VerifierAdapter":
        ckpt_dir = Path(ckpt_dir)
        cfg = {}
        cfg_path = ckpt_dir / "model_config.json"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        hd = hidden_dim if hidden_dim is not None else int(cfg.get("hidden_dim", 1024))
        nb = n_blocks if n_blocks is not None else int(cfg.get("n_blocks", 6))
        bw = bin_width if bin_width is not None else float(cfg.get("bin_width", 0.2))
        scaler = np.load(ckpt_dir / "desc_scaler.npz")
        model = ConditionalForwardMS2Verifier(hidden_dim=hd, n_blocks=nb, bin_width=bw)
        state = torch.load(ckpt_dir / "best_weights.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return cls(model, scaler["mean"], scaler["std"])

    @torch.no_grad()
    def score_candidates(self, query: MoleculeQuery, candidate_smiles: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (mean_forward_cosine [N], top10_peak_recall_score [N]) across up to 3 query spectra."""
        n = len(candidate_smiles)
        if n == 0 or not query.spectra:
            return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)

        # Pick up to max_eval_spectra cleanest spectra prioritizing [M+H]+/[M-H]- and polarity diversity
        eval_specs = select_prioritized_spectra(query.spectra, self.max_eval_spectra)

        fps, descs = self.cache.get_batch(candidate_smiles)
        t_fp = torch.from_numpy(fps).to(self.device)
        t_desc = torch.from_numpy(descs).to(self.device)

        cos_accum = np.zeros(n, dtype=np.float64)
        top10_accum = np.zeros(n, dtype=np.float64)
        w_total = 0.0

        for sp in eval_specs:
            if len(sp["raw_mzs"]) == 0:
                continue
            mx = float(np.max(sp["raw_ints"])) if len(sp["raw_ints"]) > 0 else 0.0
            if mx <= 0.0:
                continue
            obs_vec = bin_spectrum_sqrt(
                sp["raw_mzs"],
                sp["raw_ints"] / mx,
                mz_min=self.model.mz_min,
                mz_max=self.model.mz_max,
                bin_width=self.model.bin_width,
            )
            obs_t = torch.from_numpy(obs_vec).to(self.device)
            top10_idx = torch.topk(obs_t, k=min(10, (obs_t > 0).sum().item() or 1)).indices

            add_id = torch.full((n,), ADDUCT_TO_ID.get(sp["adduct"], 0), dtype=torch.long, device=self.device)
            pre_mz = torch.full((n,), float(sp["precursor_mz"]), dtype=torch.float32, device=self.device)
            ce = torch.from_numpy(parse_ce_stats(sp.get("ce_ev"))).to(self.device).unsqueeze(0).expand(n, -1)

            pred = self.model(t_fp, t_desc, add_id, pre_mz, ce)  # [N, n_bins]
            cos = (pred @ obs_t).float().cpu().numpy()
            top10_mass = pred[:, top10_idx].sum(dim=-1).float().cpu().numpy()

            w_sp = _ADDUCT_PRIORITY.get(str(sp.get("adduct", "")), 0.8)
            cos_accum += w_sp * cos
            top10_accum += w_sp * top10_mass
            w_total += w_sp

        if w_total <= 0.0:
            return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
        return (cos_accum / w_total).astype(np.float32), (top10_accum / w_total).astype(np.float32)


class EnsembleMultiSpecAdapter:
    """Averages per-molecule candidate scores across multiple fold MultiSpecScorerAdapter models."""

    def __init__(self, adapters: Sequence[MultiSpecScorerAdapter]) -> None:
        self.adapters = list(adapters)
        self.device = self.adapters[0].device if self.adapters else torch.device("cpu")

    @classmethod
    def from_checkpoint_dirs(cls, ckpt_dirs: Sequence[Path]) -> "EnsembleMultiSpecAdapter":
        return cls([MultiSpecScorerAdapter.from_checkpoint_dir(Path(d)) for d in ckpt_dirs])

    def score_candidates(self, query: MoleculeQuery, candidate_smiles: Sequence[str]) -> np.ndarray:
        if not self.adapters or not candidate_smiles:
            return np.zeros(len(candidate_smiles), dtype=np.float32)
        acc = np.zeros(len(candidate_smiles), dtype=np.float64)
        for ad in self.adapters:
            acc += ad.score_candidates(query, candidate_smiles)
        return (acc / len(self.adapters)).astype(np.float32)


class EnsembleForwardMS2Adapter:
    """Averages forward cosine and Top-10 peak recall across multiple fold/resolution ForwardMS2 models."""

    def __init__(self, adapters: Sequence[ForwardMS2VerifierAdapter]) -> None:
        self.adapters = list(adapters)
        self.device = self.adapters[0].device if self.adapters else torch.device("cpu")

    @classmethod
    def from_checkpoint_dirs(cls, ckpt_dirs: Sequence[Path]) -> "EnsembleForwardMS2Adapter":
        return cls([ForwardMS2VerifierAdapter.from_checkpoint_dir(Path(d)) for d in ckpt_dirs])

    def score_candidates(self, query: MoleculeQuery, candidate_smiles: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        n = len(candidate_smiles)
        if not self.adapters or n == 0:
            return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
        c_acc = np.zeros(n, dtype=np.float64)
        t_acc = np.zeros(n, dtype=np.float64)
        for ad in self.adapters:
            c, t = ad.score_candidates(query, candidate_smiles)
            c_acc += c
            t_acc += t
        k = float(len(self.adapters))
        return (c_acc / k).astype(np.float32), (t_acc / k).astype(np.float32)


class GraphForwardMS2Adapter:
    """Loads GraphForwardMS2Verifier (2D Molecular Graph GINE-MPNN) and scores Top-K isomers."""

    def __init__(
        self,
        model: GraphForwardMS2Verifier,
        device: Optional[torch.device] = None,
        max_eval_spectra: int = 3,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.max_eval_spectra = max_eval_spectra

    @classmethod
    def from_checkpoint_dir(cls, ckpt_dir: Path) -> "GraphForwardMS2Adapter":
        ckpt_dir = Path(ckpt_dir)
        pt_path = ckpt_dir / "best_graph_forward.pt"
        if not pt_path.exists():
            pt_path = ckpt_dir / "best_weights.pt"
        ck = torch.load(pt_path, map_location="cpu", weights_only=False)
        args = ck.get("args", {})
        model = GraphForwardMS2Verifier(
            gnn_dim=int(args.get("gnn_dim", 256)),
            n_gnn_layers=int(args.get("n_gnn_layers", 5)),
            head_dim=int(args.get("head_dim", 512)),
            bin_width=float(args.get("bin_width", 0.10)),
            use_desc_norm=bool(args.get("use_desc_norm", False)),
        )
        state = ck["model_state"] if "model_state" in ck else ck
        model.load_state_dict(state)
        return cls(model)

    @torch.no_grad()
    def score_candidates(self, query: MoleculeQuery, candidate_smiles: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        n = len(candidate_smiles)
        if n == 0 or not query.spectra:
            return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)

        eval_specs = select_prioritized_spectra(query.spectra, self.max_eval_spectra)
        graphs = [_get_raw_graph(s) for s in candidate_smiles]
        nx, ei, ea, bt = [t.to(self.device) for t in collate_graphs(graphs)]
        raw_descs = np.stack([_get_raw_mol_features(s)[1] for s in candidate_smiles], axis=0)
        t_desc = torch.from_numpy(raw_descs).to(self.device)

        cos_accum = np.zeros(n, dtype=np.float64)
        top10_accum = np.zeros(n, dtype=np.float64)
        w_total = 0.0

        for sp in eval_specs:
            if len(sp["raw_mzs"]) == 0:
                continue
            mx = float(np.max(sp["raw_ints"])) if len(sp["raw_ints"]) > 0 else 0.0
            if mx <= 0.0:
                continue
            obs_vec = bin_spectrum_sqrt(
                sp["raw_mzs"],
                sp["raw_ints"] / mx,
                mz_min=self.model.mz_min,
                mz_max=self.model.mz_max,
                bin_width=self.model.bin_width,
            )
            obs_t = torch.from_numpy(obs_vec).to(self.device)
            top10_idx = torch.topk(obs_t, k=min(10, (obs_t > 0).sum().item() or 1)).indices

            add_id = torch.full((n,), ADDUCT_TO_ID.get(sp["adduct"], 0), dtype=torch.long, device=self.device)
            pre_mz = torch.full((n,), float(sp["precursor_mz"]), dtype=torch.float32, device=self.device)
            ce = torch.from_numpy(parse_ce_stats(sp.get("ce_ev"))).to(self.device).unsqueeze(0).expand(n, -1)

            pred = self.model(nx, ei, ea, bt, t_desc, add_id, pre_mz, ce)
            cos = (pred @ obs_t).float().cpu().numpy()
            top10_mass = pred[:, top10_idx].sum(dim=-1).float().cpu().numpy()
            w_sp = _ADDUCT_PRIORITY.get(str(sp.get("adduct", "")), 0.8)
            cos_accum += w_sp * cos
            top10_accum += w_sp * top10_mass
            w_total += w_sp

        if w_total <= 0.0:
            return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
        return (cos_accum / w_total).astype(np.float32), (top10_accum / w_total).astype(np.float32)


class EnsembleGraphForwardMS2Adapter:
    """Averages 2D GraphForwardMS2 predictions across multiple folds."""

    def __init__(self, adapters: Sequence[GraphForwardMS2Adapter]) -> None:
        self.adapters = list(adapters)
        self.device = self.adapters[0].device if self.adapters else torch.device("cpu")

    @classmethod
    def from_checkpoint_dirs(cls, ckpt_dirs: Sequence[Path]) -> "EnsembleGraphForwardMS2Adapter":
        return cls([GraphForwardMS2Adapter.from_checkpoint_dir(Path(d)) for d in ckpt_dirs])

    def score_candidates(self, query: MoleculeQuery, candidate_smiles: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        n = len(candidate_smiles)
        if not self.adapters or n == 0:
            return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
        c_acc = np.zeros(n, dtype=np.float64)
        t_acc = np.zeros(n, dtype=np.float64)
        for ad in self.adapters:
            c, t = ad.score_candidates(query, candidate_smiles)
            c_acc += c
            t_acc += t
        k = float(len(self.adapters))
        return (c_acc / k).astype(np.float32), (t_acc / k).astype(np.float32)


class GraphMultiSpecAdapter:
    """Loads 2D Molecular Graph Multi-Spectrum Contrastive Scorer (`best_graph_multispec.pt`)."""

    def __init__(
        self,
        model: GraphMultiSpecContrastiveScorer,
        device: Optional[torch.device] = None,
        max_spectra: int = 8,
        max_peaks: int = 96,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.max_spectra = max_spectra
        self.max_peaks = max_peaks

    @classmethod
    def from_checkpoint_dir(cls, ckpt_dir: Path) -> "GraphMultiSpecAdapter":
        ckpt_dir = Path(ckpt_dir)
        ck = torch.load(ckpt_dir / "best_graph_multispec.pt", map_location="cpu", weights_only=False)
        args = ck.get("args", {})
        model = GraphMultiSpecContrastiveScorer(
            d_model=int(args.get("d_model", 384)),
            n_heads=8,
            n_layers=int(args.get("n_layers", 4)),
            gnn_dim=int(args.get("gnn_dim", 320)),
            n_gnn_layers=int(args.get("n_gnn_layers", 6)),
            embed_dim=int(args.get("embed_dim", 512)),
        )
        state = ck["model_state"] if "model_state" in ck else ck
        model.load_state_dict(state)
        return cls(model)

    @torch.no_grad()
    def score_candidates(self, query: MoleculeQuery, candidate_smiles: Sequence[str]) -> np.ndarray:
        n = len(candidate_smiles)
        if n == 0 or not query.spectra:
            return np.zeros(n, dtype=np.float32)

        specs = select_prioritized_spectra(query.spectra, self.max_spectra)
        s_len = len(specs)
        peak_mzs = np.zeros((1, s_len, self.max_peaks), dtype=np.float32)
        peak_ints = np.zeros((1, s_len, self.max_peaks), dtype=np.float32)
        peak_mask = np.zeros((1, s_len, self.max_peaks), dtype=bool)
        pre_mz = np.zeros((1, s_len), dtype=np.float32)
        add_id = np.zeros((1, s_len), dtype=np.int64)
        ce_stats = np.zeros((1, s_len, 4), dtype=np.float32)
        spec_mask = np.ones((1, s_len), dtype=bool)

        for i, sp in enumerate(specs):
            npk = min(len(sp["mzs"]), self.max_peaks)
            if npk > 0:
                peak_mzs[0, i, :npk] = sp["mzs"][:npk].astype(np.float32)
                peak_ints[0, i, :npk] = sp["ints"][:npk].astype(np.float32)
                peak_mask[0, i, :npk] = True
            pre_mz[0, i] = float(sp["precursor_mz"])
            add_id[0, i] = ADDUCT_TO_ID.get(sp["adduct"], 0)
            ce_stats[0, i] = parse_ce_stats(sp.get("ce_ev"))

        z_spec = self.model.encode_molecule_spectra(
            torch.from_numpy(peak_mzs).to(self.device),
            torch.from_numpy(peak_ints).to(self.device),
            torch.from_numpy(peak_mask).to(self.device),
            torch.from_numpy(pre_mz).to(self.device),
            torch.from_numpy(add_id).to(self.device),
            torch.from_numpy(ce_stats).to(self.device),
            torch.from_numpy(spec_mask).to(self.device),
        )  # [1, E]

        graphs = [_get_raw_graph(s) for s in candidate_smiles]
        nx, ei, ea, bt = [t.to(self.device) for t in collate_graphs(graphs)]
        raw_descs = np.stack([_get_raw_mol_features(s)[1] for s in candidate_smiles], axis=0)
        z_cand = self.model.encode_graph_structures(
            nx, ei, ea, bt, torch.from_numpy(raw_descs).to(self.device)
        )  # [N, E]
        return (z_cand @ z_spec.squeeze(0)).float().cpu().numpy().astype(np.float32)


class EnsembleGraphMultiSpecAdapter:
    """Averages 2D GraphMultiSpecContrastiveScorer predictions across multiple folds."""

    def __init__(self, adapters: Sequence[GraphMultiSpecAdapter]) -> None:
        self.adapters = list(adapters)
        self.device = self.adapters[0].device if self.adapters else torch.device("cpu")

    @classmethod
    def from_checkpoint_dirs(cls, ckpt_dirs: Sequence[Path]) -> "EnsembleGraphMultiSpecAdapter":
        return cls([GraphMultiSpecAdapter.from_checkpoint_dir(Path(d)) for d in ckpt_dirs])

    def score_candidates(self, query: MoleculeQuery, candidate_smiles: Sequence[str]) -> np.ndarray:
        n = len(candidate_smiles)
        if not self.adapters or n == 0:
            return np.zeros(n, dtype=np.float32)
        acc = np.zeros(n, dtype=np.float64)
        for ad in self.adapters:
            acc += ad.score_candidates(query, candidate_smiles)
        return (acc / float(len(self.adapters))).astype(np.float32)
