"""Clean-Room MIT Empirical Adduct-Pattern Functional-Group Prior (APRIOR).

Predicts the ionization probability of a candidate structure across four acquisition
regimes (`pos_any`, `neg_any`, `salt_adduct`, `water_loss`) from 18 ionizable
functional-group SMARTS + 8 physicochemical descriptors, fitted strictly on non-golden
`train.parquet` molecules and serialized as compact pure-JSON weights (zero pickle).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

from src.data.candidate_pool import MoleculeQuery

_SMARTS_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("carboxylic_acid", "[CX3](=O)[OX2H1]"),
    ("sulfonic_acid", "[#16X4](=O)(=O)[OX2H1]"),
    ("phosphate", "[#15](=O)([OX2H1])"),
    ("phenol", "[OX2H1][c]"),
    ("enol_beta_dicarb", "O=C-C=C-[OX2H1]"),
    ("aliph_amine_12", "[NX3;H2,H1;!$(NC=O);!$(NS=O);!a]"),
    ("aliph_amine_3", "[NX3;H0;!$(NC=O);!$(NS=O);!a]"),
    ("arom_basic_n", "[nX2]"),
    ("quat_ammonium", "[NX4+]"),
    ("amide", "[NX3][CX3](=[OX1])"),
    ("sugar_ring", "[C;R]1([O])[O;R][C;R][C;R][C;R][C;R]1"),
    ("aliph_oh", "[OX2H1][CX4]"),
    ("ester_lactone", "[#6][CX3](=O)[OX2][#6]"),
    ("ketone_ald", "[#6][CX3](=O)[#6,#1]"),
    ("ether", "[OD2]([#6])[#6]"),
    ("nitro", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
    ("halogen", "[F,Cl,Br,I]"),
    ("thiol_thioether", "[#16X2]"),
)

_COMPILED_SMARTS: Optional[List[Chem.Mol]] = None
_APRIOR_FEAT_CACHE: Dict[str, np.ndarray] = {}
_APRIOR_CACHE_MAX = 150_000


def _get_smarts() -> List[Chem.Mol]:
    global _COMPILED_SMARTS
    if _COMPILED_SMARTS is None:
        _COMPILED_SMARTS = [Chem.MolFromSmarts(p) for _, p in _SMARTS_PATTERNS]
    return _COMPILED_SMARTS


def compute_ionization_features(smiles: str) -> np.ndarray:
    """Extract 26 ionization-predictive features (18 SMARTS log1p counts + 8 physchem) with O(1) cache."""
    cached = _APRIOR_FEAT_CACHE.get(smiles)
    if cached is not None:
        return cached
    out = np.zeros(len(_SMARTS_PATTERNS) + 8, dtype=np.float32)
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        pats = _get_smarts()
        for i, pat in enumerate(pats):
            if pat is not None:
                cnt = len(mol.GetSubstructMatches(pat))
                if cnt > 0:
                    out[i] = float(np.log1p(cnt))
        base = len(pats)
        out[base + 0] = float(Descriptors.MolWt(mol)) / 500.0
        out[base + 1] = float(np.clip(Crippen.MolLogP(mol), -5.0, 10.0)) / 5.0
        out[base + 2] = float(rdMolDescriptors.CalcTPSA(mol)) / 150.0
        out[base + 3] = float(Lipinski.NumHDonors(mol)) / 5.0
        out[base + 4] = float(Lipinski.NumHAcceptors(mol)) / 10.0
        out[base + 5] = float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7)) / 4.0
        out[base + 6] = float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 8)) / 8.0
        out[base + 7] = float(rdMolDescriptors.CalcNumAromaticRings(mol)) / 4.0
    if len(_APRIOR_FEAT_CACHE) >= _APRIOR_CACHE_MAX:
        _APRIOR_FEAT_CACHE.clear()
    _APRIOR_FEAT_CACHE[smiles] = out
    return out


class CleanRoomAdductPrior:
    """Pure-NumPy inference model for empirical adduct-pattern log-likelihood scoring."""

    TARGETS = ("pos_any", "neg_any", "salt_adduct", "water_loss")

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        weights: Dict[str, np.ndarray],
        biases: Dict[str, float],
        base_rates: Dict[str, float],
    ) -> None:
        self.mean = mean.astype(np.float32)
        self.std = np.where(std > 1e-6, std, 1.0).astype(np.float32)
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.biases = {k: float(v) for k, v in biases.items()}
        self.base_rates = {k: float(np.clip(v, 0.01, 0.99)) for k, v in base_rates.items()}

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": [nm for nm, _ in _SMARTS_PATTERNS]
            + ["mw", "logp", "tpsa", "hbd", "hba", "n_n", "n_o", "arom_rings"],
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "weights": {k: v.tolist() for k, v in self.weights.items()},
            "biases": self.biases,
            "base_rates": self.base_rates,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "CleanRoomAdductPrior":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float32),
            std=np.asarray(d["std"], dtype=np.float32),
            weights={k: np.asarray(v, dtype=np.float32) for k, v in d["weights"].items()},
            biases={k: float(v) for k, v in d["biases"].items()},
            base_rates={k: float(v) for k, v in d["base_rates"].items()},
        )

    def predict_probs(self, smiles_list: Sequence[str]) -> Dict[str, np.ndarray]:
        n = len(smiles_list)
        if n == 0:
            return {k: np.zeros(0, dtype=np.float32) for k in self.TARGETS}
        X = np.stack([compute_ionization_features(s) for s in smiles_list], axis=0)
        Xn = np.clip((X - self.mean[None, :]) / self.std[None, :], -6.0, 6.0)
        out: Dict[str, np.ndarray] = {}
        for k in self.TARGETS:
            logits = Xn @ self.weights[k] + self.biases[k]
            out[k] = (1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))).astype(np.float32)
        return out

    def score_candidates(
        self,
        query: MoleculeQuery,
        candidate_smiles: Sequence[str],
        absent_weight: float = 0.25,
    ) -> np.ndarray:
        """Compute calibrated log-likelihood ratio of observing query's adduct pattern given each candidate."""
        n = len(candidate_smiles)
        if n == 0 or not query.spectra:
            return np.zeros(n, dtype=np.float32)

        obs_pos = any(not str(sp.get("ion_mode", "")).strip().lower().startswith("neg") for sp in query.spectra)
        obs_neg = any(str(sp.get("ion_mode", "")).strip().lower().startswith("neg") for sp in query.spectra)
        adds = {str(sp.get("adduct", "")) for sp in query.spectra}
        obs_salt = any(a in adds for a in ("[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+FA-H]-", "[M+CH2O2-H]-", "[M+Cl]-"))
        obs_h2o = any("H2O" in a for a in adds)
        has_multi = len(query.spectra) >= 2

        probs = self.predict_probs(candidate_smiles)
        eps = 1e-4
        score = np.zeros(n, dtype=np.float32)

        def _llr(p: np.ndarray, p0: float, observed: bool, w_pos: float, w_abs: float) -> np.ndarray:
            pc = np.clip(p, eps, 1.0 - eps)
            if observed:
                return w_pos * np.log(pc / p0)
            return w_abs * np.log((1.0 - pc) / (1.0 - p0))

        # Polarity alignment (strongest ionization signal; gentle absent penalty only when >=2 spectra acquired)
        w_abs_pol = absent_weight if has_multi else 0.05
        score += _llr(probs["pos_any"], self.base_rates["pos_any"], obs_pos, 1.0, w_abs_pol)
        score += _llr(probs["neg_any"], self.base_rates["neg_any"], obs_neg, 1.0, w_abs_pol)
        if obs_salt:
            score += _llr(probs["salt_adduct"], self.base_rates["salt_adduct"], True, 0.35, 0.0)
        if obs_h2o:
            score += _llr(probs["water_loss"], self.base_rates["water_loss"], True, 0.35, 0.0)
        return np.clip(score, -3.0, 3.0).astype(np.float32)
