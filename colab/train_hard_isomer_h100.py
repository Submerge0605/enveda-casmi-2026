"""Clean-Room MIT Colab Pro (A100/H100) Training Script: Same-Formula Hard-Isomer Cross-Attention Verifier.

Addresses the #1 custom-model bottleneck identified in our forensic audit:
- Random-mass contrastive models learn coarse mass/formula matching (0.10-0.17 MRR inside Top-40).
- ~98% of database-route errors share the true hit's exact molecular formula.
- This script trains a true Peak-to-Atom Cross-Attention Isomer Verifier strictly over
  32 same-formula constitutional isomers per anchor (1 positive + 31 same-formula decoys)
  using Plackett-Luce / ListNet cross-entropy on 5-fold inchikey14 + Murcko-scaffold-disjoint splits.

100% Clean-Room MIT, ZERO NIST (trains strictly on competition train.parquet + optional zero-NIST
MassBank/GNPS + COCONUT/LOTUS same-formula decoy pool). Exports compact fp16 weights for Kaggle upload.

Usage on Colab Pro (H100/A100):
    python colab/train_hard_isomer_h100.py \
        --train_parquet /content/drive/MyDrive/casmi26/train.parquet \
        --splits_parquet /content/drive/MyDrive/casmi26/cv_splits.parquet \
        --out_dir /content/drive/MyDrive/casmi26/hard_isomer_v1_f0 \
        --fold 0 --epochs 25 --batch_size 24 --n_isomers 32 --bf16
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from torch.utils.data import DataLoader, Dataset

# Adduct vocabulary matching competition + clean-room canonicalizer
ADDUCT_VOCAB = {
    "[M+H]+": 0,
    "[M-H]-": 1,
    "[M+Na]+": 2,
    "[M+NH4]+": 3,
    "[M+K]+": 4,
    "[M+FA-H]-": 5,
    "[M+CH2O2-H]-": 5,
    "[M+H-H2O]+": 6,
    "[M-H2O+H]+": 6,
    "[M-H2O-H]-": 7,
    "[M+Cl]-": 8,
    "[M+Ac-H]-": 9,
    "[M+C2H4O2-H]-": 9,
}

ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53]  # C, N, O, F, P, S, Cl, Br, I
_M2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
_AP_GEN = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=512)


def featurize_mol_atoms_and_fp(smiles: str, max_atoms: int = 64) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return (atom_feats [A, 22], adj_mask [A, A], global_fp [1703]) for one molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n_a = min(mol.GetNumAtoms(), max_atoms)
    if n_a == 0:
        return None
    atom_f = np.zeros((max_atoms, 22), dtype=np.float32)
    adj = np.eye(max_atoms, dtype=np.float32)
    for i in range(n_a):
        a = mol.GetAtomWithIdx(i)
        z = a.GetAtomicNum()
        if z in ATOM_LIST:
            atom_f[i, ATOM_LIST.index(z)] = 1.0
        else:
            atom_f[i, 9] = 1.0
        atom_f[i, 10] = min(a.GetDegree(), 6) / 6.0
        atom_f[i, 11] = min(a.GetTotalNumHs(), 4) / 4.0
        atom_f[i, 12] = float(a.GetFormalCharge())
        atom_f[i, 13] = 1.0 if a.GetIsAromatic() else 0.0
        atom_f[i, 14] = 1.0 if a.IsInRing() else 0.0
        atom_f[i, 15] = 1.0 if a.IsInRingSize(5) else 0.0
        atom_f[i, 16] = 1.0 if a.IsInRingSize(6) else 0.0
        hyb = int(a.GetHybridization())
        atom_f[i, 17] = 1.0 if hyb == int(Chem.rdchem.HybridizationType.SP) else 0.0
        atom_f[i, 18] = 1.0 if hyb == int(Chem.rdchem.HybridizationType.SP2) else 0.0
        atom_f[i, 19] = 1.0 if hyb == int(Chem.rdchem.HybridizationType.SP3) else 0.0
        atom_f[i, 20] = a.GetMass() / 100.0
        atom_f[i, 21] = 1.0  # valid atom mask flag
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u < max_atoms and v < max_atoms:
            bt = float(b.GetBondTypeAsDouble())
            adj[u, v] = bt
            adj[v, u] = bt
    m2 = _M2_GEN.GetFingerprintAsNumPy(mol).astype(np.float32)
    ap = _AP_GEN.GetFingerprintAsNumPy(mol).astype(np.float32)
    mc = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
    gfp = np.concatenate([m2, ap, mc], axis=0)
    return atom_f, adj, gfp


class GraphEncoderBlock(nn.Module):
    """Lightweight residual message-passing block over dense padded atom graphs (fast on H100/A100)."""

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.lin_self = nn.Linear(d_model, d_model)
        self.lin_nbr = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        nbr = torch.bmm(adj_norm, x)
        h = self.norm(x + F.gelu(self.lin_self(x) + self.lin_nbr(nbr)))
        return self.norm2(h + self.ffn(h))


class HardIsomerCrossAttnNet(nn.Module):
    """Bidirectional MS2 Peak+NL Transformer <-> 2D Atom Graph Cross-Attention Isomer Verifier."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_spec_layers: int = 4,
        n_graph_layers: int = 4,
        n_cross_layers: int = 2,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        # Spectrum encoder: [mz/1000, nl/1000, sqrt_int, rank_norm, sin/cos Fourier features]
        self.peak_proj = nn.Sequential(
            nn.Linear(36, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.adduct_emb = nn.Embedding(16, d_model)
        self.meta_proj = nn.Linear(3, d_model)  # [prec/1000, ce/100, is_timstof]
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, dropout=dropout, activation="gelu", batch_first=True
        )
        self.spec_tf = nn.TransformerEncoder(enc_layer, num_layers=n_spec_layers)

        # Molecule 2D graph + multi-FP encoder
        self.atom_proj = nn.Sequential(nn.Linear(22, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.graph_blocks = nn.ModuleList([GraphEncoderBlock(d_model, dropout=dropout) for _ in range(n_graph_layers)])
        self.fp_proj = nn.Sequential(
            nn.Linear(1703, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

        # Peak-to-Atom Cross-Attention (asks: which molecular substructures explain each observed MS2 peak/NL?)
        self.cross_attn_layers = nn.ModuleList(
            [nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True) for _ in range(n_cross_layers)]
        )
        self.cross_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_cross_layers)])
        self.cross_ffns = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
                for _ in range(n_cross_layers)
            ]
        )
        self.cross_norms2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_cross_layers)])

        # Final isomer score head combining cross-attended peak match + global cosine + atom-pool interaction
        self.score_head = nn.Sequential(
            nn.Linear(d_model * 4 + 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    @staticmethod
    def _encode_peaks(mzs: torch.Tensor, ints: torch.Tensor, prec: torch.Tensor) -> torch.Tensor:
        # mzs, ints: (B, L), prec: (B,)
        nl = torch.clamp(prec.unsqueeze(1) - mzs, min=0.0)
        freqs = torch.tensor([0.01, 0.05, 0.2, 1.0, 4.0, 16.0, 64.0, 256.0], device=mzs.device, dtype=mzs.dtype)
        mz_ang = mzs.unsqueeze(-1) * freqs
        nl_ang = nl.unsqueeze(-1) * freqs
        feats = torch.cat(
            [
                (mzs / 1000.0).unsqueeze(-1),
                (nl / 1000.0).unsqueeze(-1),
                ints.unsqueeze(-1),
                torch.log1p(mzs).unsqueeze(-1) / 7.0,
                torch.sin(mz_ang),
                torch.cos(mz_ang),
                torch.sin(nl_ang),
                torch.cos(nl_ang),
            ],
            dim=-1,
        )
        return feats  # (B, L, 36)

    def encode_spectrum(
        self,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        peak_mask: torch.Tensor,
        prec: torch.Tensor,
        adduct_id: torch.Tensor,
        meta_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = mzs.shape
        x = self.peak_proj(self._encode_peaks(mzs, ints, prec))
        ctx = (self.adduct_emb(adduct_id.clamp(0, 15)) + self.meta_proj(meta_vec)).unsqueeze(1)
        x = x + ctx
        # key_padding_mask: True means ignored
        pad_mask = ~peak_mask
        pad_mask[:, 0] = False  # safety for empty rows
        h = self.spec_tf(x, src_key_padding_mask=pad_mask)
        w = (ints * peak_mask.float()).unsqueeze(-1)
        g_spec = (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1e-6)
        return h, g_spec

    def encode_molecules(
        self,
        atom_f: torch.Tensor,
        adj: torch.Tensor,
        gfp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # atom_f: (N, A, 22), adj: (N, A, A), gfp: (N, 1703)
        atom_mask = atom_f[:, :, 21] > 0.5
        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        adj_norm = adj / deg
        h = self.atom_proj(atom_f)
        for blk in self.graph_blocks:
            h = blk(h, adj_norm)
        w = atom_mask.float().unsqueeze(-1)
        g_atom = (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1e-6)
        g_mol = g_atom + self.fp_proj(gfp)
        return h, g_mol, atom_mask

    def score_group(
        self,
        spec_tokens: torch.Tensor,
        spec_global: torch.Tensor,
        peak_mask: torch.Tensor,
        peak_ints: torch.Tensor,
        atom_f: torch.Tensor,
        adj: torch.Tensor,
        gfp: torch.Tensor,
    ) -> torch.Tensor:
        """Score (B, K) candidate isomers against B query spectra via Peak-to-Atom Cross-Attention."""
        B, K, A, _ = atom_f.shape
        L = spec_tokens.shape[1]
        h_atom, g_mol, atom_mask = self.encode_molecules(
            atom_f.view(B * K, A, -1),
            adj.view(B * K, A, A),
            gfp.view(B * K, -1),
        )
        # Repeat spectrum tokens K times for candidate-level cross-attention
        q_tok = spec_tokens.unsqueeze(1).expand(B, K, L, -1).reshape(B * K, L, -1)
        g_sp = spec_global.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
        p_w = (peak_ints * peak_mask.float()).unsqueeze(1).expand(B, K, L).reshape(B * K, L, 1)
        k_pad = ~atom_mask
        k_pad[:, 0] = False

        h = q_tok
        for attn, n1, ffn, n2 in zip(self.cross_attn_layers, self.cross_norms, self.cross_ffns, self.cross_norms2):
            out, _ = attn(h, h_atom, h_atom, key_padding_mask=k_pad, need_weights=False)
            h = n1(h + out)
            h = n2(h + ffn(h))
        cross_pool = (h * p_w).sum(dim=1) / p_w.sum(dim=1).clamp_min(1e-6)
        cos_sim = F.cosine_similarity(g_sp, g_mol, dim=-1, eps=1e-6).unsqueeze(-1)
        pair_feat = torch.cat([cross_pool, g_sp, g_mol, g_sp * g_mol, cos_sim], dim=-1)
        logits = self.score_head(pair_feat).view(B, K)
        return logits


class SameFormulaIsomerDataset(Dataset):
    """Samples 1 positive molecule + (n_isomers - 1) strictly same-formula structural isomers per item."""

    def __init__(
        self,
        records: List[dict],
        formula_to_smiles: Dict[str, List[Tuple[str, str]]],
        mol_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        n_isomers: int = 32,
        max_peaks: int = 64,
        max_atoms: int = 64,
        is_train: bool = True,
    ) -> None:
        self.records = records
        self.formula_to_smiles = formula_to_smiles
        self.mol_cache = mol_cache
        self.n_isomers = n_isomers
        self.max_peaks = max_peaks
        self.max_atoms = max_atoms
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.records)

    def _get_mol(self, smi: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        v = self.mol_cache.get(smi)
        if v is None:
            v = featurize_mol_atoms_and_fp(smi, max_atoms=self.max_atoms)
            if v is None:
                v = (
                    np.zeros((self.max_atoms, 22), dtype=np.float32),
                    np.eye(self.max_atoms, dtype=np.float32),
                    np.zeros(1703, dtype=np.float32),
                )
            if len(self.mol_cache) < 250_000:
                self.mol_cache[smi] = v
        return v

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        sp = random.choice(rec["spectra"]) if (self.is_train and len(rec["spectra"]) > 1) else rec["spectra"][0]
        mzs = np.zeros(self.max_peaks, dtype=np.float32)
        ints = np.zeros(self.max_peaks, dtype=np.float32)
        pmask = np.zeros(self.max_peaks, dtype=bool)
        n_p = min(len(sp["mzs"]), self.max_peaks)
        mzs[:n_p] = sp["mzs"][:n_p]
        ints[:n_p] = sp["ints"][:n_p]
        pmask[:n_p] = True

        # Sample strictly same-formula hard negative isomers (different ik14!)
        form = rec["formula"]
        ik_pos = rec["ik14"]
        pool = [s for ik, s in self.formula_to_smiles.get(form, []) if ik != ik_pos]
        k_neg = self.n_isomers - 1
        if len(pool) >= k_neg:
            negs = random.sample(pool, k_neg)
        elif pool:
            negs = [random.choice(pool) for _ in range(k_neg)]
        else:
            negs = [rec["smiles"]] * k_neg  # masked out by valid_group=0

        cand_smis = [rec["smiles"]] + negs
        atom_arr = np.zeros((self.n_isomers, self.max_atoms, 22), dtype=np.float32)
        adj_arr = np.zeros((self.n_isomers, self.max_atoms, self.max_atoms), dtype=np.float32)
        gfp_arr = np.zeros((self.n_isomers, 1703), dtype=np.float32)
        for ci, s in enumerate(cand_smis):
            af, ad, gf = self._get_mol(s)
            atom_arr[ci] = af
            adj_arr[ci] = ad
            gfp_arr[ci] = gf

        return {
            "mzs": mzs,
            "ints": ints,
            "pmask": pmask,
            "prec": np.float32(sp["prec"]),
            "adduct_id": np.int64(sp["adduct_id"]),
            "meta_vec": np.array([sp["prec"] / 1000.0, sp["ce"] / 100.0, float(sp["is_tims"])], dtype=np.float32),
            "atom_f": atom_arr,
            "adj": adj_arr,
            "gfp": gfp_arr,
            "valid_group": np.float32(1.0 if len(pool) >= 3 else 0.0),
        }


def load_training_records(
    train_parquet: Path,
    splits_parquet: Path,
    fold: int,
    max_mols: Optional[int] = None,
) -> Tuple[List[dict], List[dict], Dict[str, List[Tuple[str, str]]]]:
    """Stream train.parquet into inchikey14-grouped records with strict scaffold-disjoint fold split."""
    import pandas as pd

    sp_df = pd.read_parquet(splits_parquet, columns=["metric_ik14", "fold"])
    fold_map = dict(zip(sp_df["metric_ik14"].astype(str), sp_df["fold"].astype(int)))

    pf = pq.ParquetFile(train_parquet)
    cols = [
        "inchikey14",
        "normalized_smiles",
        "molecular_formula",
        "adduct",
        "instrument_type",
        "precursor_mz",
        "collision_energy_ev",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    mol_specs: Dict[str, dict] = {}
    formula_pool: Dict[str, Dict[str, str]] = defaultdict(dict)

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        for row in df.itertuples(index=False):
            ik = str(row.inchikey14 or "")[:14]
            smi = str(row.normalized_smiles or "").strip()
            form = str(row.molecular_formula or "").strip()
            if len(ik) < 14 or not smi or not form:
                continue
            formula_pool[form][ik] = smi
            add_s = str(row.adduct or "").strip()
            if add_s not in ADDUCT_VOCAB:
                continue
            pmz = float(row.precursor_mz or 0.0)
            if not np.isfinite(pmz) or pmz <= 50.0:
                continue
            mzs = np.asarray(row.ms2_mzs, dtype=np.float64)
            its = np.asarray(row.ms2_normalized_intensities, dtype=np.float32)
            # Symmetric precursor stripping (> pmz - 1.5 Da) matching v16 inference!
            keep = (mzs > 0.0) & (its > 0.0) & (mzs <= pmz - 1.5)
            if int(keep.sum()) < 4:
                continue
            mzs = mzs[keep]
            its = np.sqrt(np.maximum(its[keep], 0.0))
            if len(mzs) > 64:
                top = np.argpartition(its, -64)[-64:]
                mzs, its = mzs[top], its[top]
                ord_i = np.argsort(mzs)
                mzs, its = mzs[ord_i], its[ord_i]
            its = its / max(float(np.linalg.norm(its)), 1e-8)
            ce_v = row.collision_energy_ev
            ce_f = float(np.nanmean(ce_v)) if (ce_v is not None and len(ce_v) > 0) else 25.0
            if not np.isfinite(ce_f):
                ce_f = 25.0
            is_tims = "tims" in str(row.instrument_type or "").lower()
            entry = mol_specs.get(ik)
            if entry is None:
                entry = {"ik14": ik, "smiles": smi, "formula": form, "spectra": []}
                mol_specs[ik] = entry
            if len(entry["spectra"]) < 8:
                entry["spectra"].append(
                    {
                        "mzs": mzs.astype(np.float32),
                        "ints": its.astype(np.float32),
                        "prec": pmz,
                        "adduct_id": ADDUCT_VOCAB[add_s],
                        "ce": ce_f,
                        "is_tims": is_tims,
                    }
                )

    formula_to_smiles = {f: list(d.items()) for f, d in formula_pool.items()}
    tr_recs, va_recs = [], []
    for ik, rec in mol_specs.items():
        if len(formula_to_smiles.get(rec["formula"], [])) < 4:
            continue
        f_id = fold_map.get(ik, -1)
        if f_id == fold:
            va_recs.append(rec)
        elif f_id >= 0:
            tr_recs.append(rec)
    if max_mols is not None:
        tr_recs = tr_recs[:max_mols]
        va_recs = va_recs[: max(200, max_mols // 5)]
    return tr_recs, va_recs, formula_to_smiles


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(42 + args.fold)
    random.seed(42 + args.fold)
    np.random.seed(42 + args.fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[HardIsomer H100] device={device}, fold={args.fold}, n_isomers={args.n_isomers}")

    tr_recs, va_recs, form_map = load_training_records(args.train_parquet, args.splits_parquet, args.fold, args.max_mols)
    print(f"[HardIsomer H100] Loaded train={len(tr_recs):,} mols, val={len(va_recs):,} mols, formulas={len(form_map):,}")

    mol_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    tr_ds = SameFormulaIsomerDataset(tr_recs, form_map, mol_cache, n_isomers=args.n_isomers, is_train=True)
    va_ds = SameFormulaIsomerDataset(va_recs, form_map, mol_cache, n_isomers=args.n_isomers, is_train=False)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = HardIsomerCrossAttnNet(d_model=args.d_model, n_heads=8, n_spec_layers=4, n_graph_layers=4, n_cross_layers=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float16

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_mrr = -1.0

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        n_b = 0
        for batch in tr_dl:
            opt.zero_grad(set_to_none=True)
            mzs = batch["mzs"].to(device, non_blocking=True)
            ints = batch["ints"].to(device, non_blocking=True)
            pmask = batch["pmask"].to(device, non_blocking=True)
            prec = batch["prec"].to(device, non_blocking=True)
            add_id = batch["adduct_id"].to(device, non_blocking=True)
            meta = batch["meta_vec"].to(device, non_blocking=True)
            atom_f = batch["atom_f"].to(device, non_blocking=True)
            adj = batch["adj"].to(device, non_blocking=True)
            gfp = batch["gfp"].to(device, non_blocking=True)
            vg = batch["valid_group"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                sp_tok, sp_g = model.encode_spectrum(mzs, ints, pmask, prec, add_id, meta)
                logits = model.score_group(sp_tok, sp_g, pmask, ints, atom_f, adj, gfp)
                targets = torch.zeros(logits.size(0), dtype=torch.long, device=device)
                loss_vec = F.cross_entropy(logits, targets, reduction="none")
                loss = (loss_vec * vg).sum() / vg.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            n_b += 1
        sched.step()

        model.eval()
        va_mrr = 0.0
        va_r1 = 0.0
        va_n = 0
        with torch.no_grad():
            for batch in va_dl:
                mzs = batch["mzs"].to(device, non_blocking=True)
                ints = batch["ints"].to(device, non_blocking=True)
                pmask = batch["pmask"].to(device, non_blocking=True)
                prec = batch["prec"].to(device, non_blocking=True)
                add_id = batch["adduct_id"].to(device, non_blocking=True)
                meta = batch["meta_vec"].to(device, non_blocking=True)
                atom_f = batch["atom_f"].to(device, non_blocking=True)
                adj = batch["adj"].to(device, non_blocking=True)
                gfp = batch["gfp"].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    sp_tok, sp_g = model.encode_spectrum(mzs, ints, pmask, prec, add_id, meta)
                    logits = model.score_group(sp_tok, sp_g, pmask, ints, atom_f, adj, gfp).float().cpu().numpy()
                for row_l in logits:
                    rank = int(np.sum(row_l[1:] >= row_l[0])) + 1
                    va_mrr += 1.0 / rank
                    if rank == 1:
                        va_r1 += 1.0
                    va_n += 1
        va_mrr /= max(va_n, 1)
        va_r1 /= max(va_n, 1)
        print(f"Ep {ep:02d}/{args.epochs} | tr_loss={tr_loss/max(n_b,1):.4f} | val_sameF_MRR={va_mrr:.4f} R@1={va_r1:.4f} | {time.time()-t0:.1f}s")
        if va_mrr > best_mrr:
            best_mrr = va_mrr
            fp16_sd = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
            torch.save(fp16_sd, out_dir / "best_weights.pt")
            with open(out_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "arch": "HardIsomerCrossAttnNet",
                        "d_model": args.d_model,
                        "fold": args.fold,
                        "n_isomers": args.n_isomers,
                        "best_val_sameF_mrr": round(best_mrr, 5),
                        "best_val_sameF_r1": round(va_r1, 5),
                    },
                    f,
                    indent=2,
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_parquet", type=Path, required=True)
    ap.add_argument("--splits_parquet", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--n_isomers", type=int, default=32)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--max_mols", type=int, default=None)
    ap.add_argument("--bf16", action="store_true")
    train(ap.parse_args())
