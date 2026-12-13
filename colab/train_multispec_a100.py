"""Colab H100/A100 (bf16, 24h background) training script for MultiSpecContrastiveScorer.

Hardened per EGM audit (P0-4, P0-8, P0-9, P1-8, P2-3):
- Canonicalizes all adducts via AdductConverter (deduplicated canonical vocab).
- Molecule-level deterministic hash downsampling of `enveda-180` (fixes per-row bias).
- Pre-cleans spectra once on main thread (zero Numba calls inside DataLoader workers).
- Bit-packs binary Morgan fingerprints (`np.packbits`, 8x RAM savings) and unpacks in `__getitem__`.
- Adds `torch.amp.GradScaler` for FP16 fallback GPUs and filters invalid SMILES cleanly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.cv.split import NP_LIBS, aggregate_splits_by_metric_ik14
from src.data.spectrum_utils import AdductConverter, clean_and_sqrt_spectrum, safe_peak_arrays
from src.features.domain_prior import compute_stereo_free_descriptors, mol_to_morgan_bits
from src.models.multispec_scorer import MultiSpecContrastiveScorer

CANONICAL_ADDUCT_VOCAB = [
    "[M+H]+",
    "[M+NH4]+",
    "[M+H-H2O]+",
    "[M+H-2H2O]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+FA-H]-",
    "[M+Cl]-",
    "[M+ACN+H]+",
    "[M+Hac-H]-",
    "[2M+H]+",
    "[2M+Na]+",
    "[2M-H]-",
]
ADDUCT_TO_ID = {a: i + 1 for i, a in enumerate(CANONICAL_ADDUCT_VOCAB)}


def parse_ce_stats(ce_list) -> np.ndarray:
    if ce_list is None or len(ce_list) == 0:
        return np.array([0.35, 0.35, 0.35, 0.0], dtype=np.float32)
    vals = [float(x) for x in ce_list if x is not None and np.isfinite(x)]
    if not vals:
        return np.array([0.35, 0.35, 0.35, 0.0], dtype=np.float32)
    return np.array(
        [
            float(np.mean(vals)) / 100.0,
            float(np.min(vals)) / 100.0,
            float(np.max(vals)) / 100.0,
            1.0 if len(vals) > 1 else 0.0,
        ],
        dtype=np.float32,
    )


def _deterministic_keep_molecule(ik14: str, keep_ratio: float) -> bool:
    h = int(hashlib.md5(ik14.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h <= keep_ratio


class MoleculeSpectrumDataset(Dataset):
    """Memory-compact molecule-grouped dataset (pre-cleaned spectra + bit-packed fingerprints)."""

    def __init__(
        self,
        mol_records: List[dict],
        mol_fps_packed: np.ndarray,  # [N, 256] uint8 (packed 2048 bits)
        mol_descs: np.ndarray,  # [N, 25] float32
        formula_to_mols: Dict[str, List[int]],
        max_peaks: int = 128,
        max_spectra: int = 6,
        n_hard_negs: int = 8,
        is_train: bool = True,
    ) -> None:
        self.mol_records = mol_records
        self.mol_fps_packed = mol_fps_packed
        self.mol_descs = mol_descs
        self.formula_to_mols = formula_to_mols
        self.max_peaks = max_peaks
        self.max_spectra = max_spectra
        self.n_hard_negs = n_hard_negs
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.mol_records)

    def _unpack_fp(self, idx: int) -> np.ndarray:
        return np.unpackbits(self.mol_fps_packed[idx]).astype(np.float32)

    def __getitem__(self, idx: int) -> dict:
        rec = self.mol_records[idx]
        specs = rec["spectra"]
        n_avail = len(specs)

        if self.is_train:
            k = min(n_avail, random.choices([1, 2, 3, 4, 5, 6], weights=[25, 25, 22, 14, 8, 6])[0])
            chosen = random.sample(specs, k)
        else:
            chosen = specs[: self.max_spectra]

        peak_mzs = np.zeros((self.max_spectra, self.max_peaks), dtype=np.float32)
        peak_ints = np.zeros((self.max_spectra, self.max_peaks), dtype=np.float32)
        peak_mask = np.zeros((self.max_spectra, self.max_peaks), dtype=bool)
        pre_mz = np.zeros((self.max_spectra,), dtype=np.float32)
        add_id = np.zeros((self.max_spectra,), dtype=np.int64)
        ce_stats = np.zeros((self.max_spectra, 4), dtype=np.float32)
        spec_mask = np.zeros((self.max_spectra,), dtype=bool)

        for s_i, sp in enumerate(chosen[: self.max_spectra]):
            mzs, ints = sp["mzs"], sp["ints"]
            npk = min(len(mzs), self.max_peaks)
            if npk > 0:
                peak_mzs[s_i, :npk] = mzs[:npk]
                peak_ints[s_i, :npk] = ints[:npk]
                peak_mask[s_i, :npk] = True
            pre_mz[s_i] = sp["precursor_mz"]
            add_id[s_i] = sp["adduct_id"]
            ce_stats[s_i] = sp["ce_stats"]
            spec_mask[s_i] = True

        h_fps = np.zeros((self.n_hard_negs, 2048), dtype=np.float32)
        h_descs = np.zeros((self.n_hard_negs, self.mol_descs.shape[1]), dtype=np.float32)
        h_mask = np.zeros((self.n_hard_negs,), dtype=bool)

        peers = self.formula_to_mols.get(rec["formula"], [])
        neg_candidates = [p for p in peers if p != idx]
        if neg_candidates:
            picked = (
                random.sample(neg_candidates, min(len(neg_candidates), self.n_hard_negs))
                if self.is_train
                else neg_candidates[: self.n_hard_negs]
            )
            for h_i, n_idx in enumerate(picked):
                h_fps[h_i] = self._unpack_fp(n_idx)
                h_descs[h_i] = self.mol_descs[n_idx]
                h_mask[h_i] = True

        return {
            "peak_mzs": peak_mzs,
            "peak_ints": peak_ints,
            "peak_mask": peak_mask,
            "precursor_mz": pre_mz,
            "adduct_id": add_id,
            "ce_stats": ce_stats,
            "spec_mask": spec_mask,
            "pos_fp": self._unpack_fp(idx),
            "pos_desc": self.mol_descs[idx],
            "hard_neg_fp": h_fps,
            "hard_neg_desc": h_descs,
            "hard_neg_mask": h_mask,
        }


def build_smoke_synthetic_test(device: torch.device) -> None:
    """Fast 2-step GPU smoke test verifying forward, Hard-Negative Isomer InfoNCE, all-False mask & backward."""
    model = MultiSpecContrastiveScorer(d_model=128, n_heads=4, n_layers=2, embed_dim=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    bsz, n_spec, n_peaks, h_neg = 8, 4, 32, 6
    peak_mzs = torch.rand(bsz, n_spec, n_peaks, device=device) * 400.0 + 50.0
    peak_ints = torch.rand(bsz, n_spec, n_peaks, device=device)
    peak_mask = torch.ones(bsz, n_spec, n_peaks, dtype=torch.bool, device=device)
    pre_mz = torch.full((bsz, n_spec), 480.2, device=device)
    add_id = torch.ones(bsz, n_spec, dtype=torch.long, device=device)
    ce_stats = torch.rand(bsz, n_spec, 4, device=device)
    spec_mask = torch.ones(bsz, n_spec, dtype=torch.bool, device=device)
    spec_mask[0, :] = False  # Explicitly test all-False spec_mask zero-NaN guard (EGM P1-8)
    pos_fp = (torch.rand(bsz, 2048, device=device) > 0.9).float()
    pos_desc = torch.randn(bsz, 25, device=device)
    h_fp = (torch.rand(bsz, h_neg, 2048, device=device) > 0.9).float()
    h_desc = torch.randn(bsz, h_neg, 25, device=device)
    h_mask = torch.ones(bsz, h_neg, dtype=torch.bool, device=device)

    for step in range(2):
        opt.zero_grad(set_to_none=True)
        z_spec, aux_fp = model.encode_molecule_spectra(
            peak_mzs, peak_ints, peak_mask, pre_mz, add_id, ce_stats, spec_mask
        )
        out = model.compute_loss(z_spec, aux_fp, pos_fp, pos_desc, h_fp, h_desc, h_mask)
        assert torch.isfinite(out["loss"]), "Non-finite loss!"
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        print(f"[MULTISPEC SMOKE step {step}] loss={out['loss'].item():.4f} contrast={out['loss_contrast'].item():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_parquet", type=str, default="data/raw/train.parquet")
    parser.add_argument("--split_parquet", type=str, default="data/processed/cv_splits.parquet")
    parser.add_argument("--val_fold", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="checkpoints/multispec_v1")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--enveda180_keep", type=float, default=0.25)
    parser.add_argument("--max_specs_per_mol", type=int, default=12)
    parser.add_argument("--num_workers", type=int, default=(0 if os.name == "nt" else 2))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")
    if args.smoke:
        build_smoke_synthetic_test(device)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conv = AdductConverter()

    splits_raw = pq.read_table(args.split_parquet).to_pandas()
    mol_df = aggregate_splits_by_metric_ik14(splits_raw)
    orig_to_metric = dict(zip(splits_raw["orig_inchikey14"], splits_raw["metric_ik14"]))
    ik_to_fold = dict(zip(mol_df["metric_ik14"], mol_df["fold"]))
    golden_set = set(mol_df.loc[mol_df["is_golden_val"], "metric_ik14"])
    ik_to_smiles = dict(zip(mol_df["metric_ik14"], mol_df["canonical_smiles"]))
    e180_only_set = set(mol_df.loc[mol_df["libs"] == "enveda-180", "metric_ik14"])

    cols = [
        "normalized_smiles",
        "inchikey14",
        "ingest_lib",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "collision_energy_ev",
    ]
    pf = pq.ParquetFile(args.train_parquet)
    train_mols: Dict[str, dict] = {}
    val_mols: Dict[str, dict] = {}
    seen_counts: Dict[str, int] = defaultdict(int)
    rng = random.Random(42)
    max_store = args.max_specs_per_mol

    for rg in tqdm(range(pf.num_row_groups), desc="Pre-cleaning & indexing spectra by molecule"):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        for row in df.itertuples(index=False):
            mik = orig_to_metric.get(row.inchikey14)
            if mik is None:
                continue
            if mik in golden_set:
                continue  # Keep Golden Val 100% untouched by training AND checkpoint selection
            is_val = ik_to_fold.get(mik, -1) == args.val_fold
            # Molecule-level downsampling of synthetic enveda-180-only molecules (fixes EGM P0-9)
            if mik in e180_only_set and not _deterministic_keep_molecule(mik, args.enveda180_keep):
                continue

            raw_mzs, raw_ints = safe_peak_arrays(row.ms2_mzs, row.ms2_normalized_intensities)
            mzs, ints = clean_and_sqrt_spectrum(raw_mzs, raw_ints, float(row.precursor_mz), max_peaks=128)
            if len(mzs) < 2:
                continue

            bucket = val_mols if is_val else train_mols
            rec = bucket.get(mik)
            if rec is None:
                rec = {
                    "metric_ik14": mik,
                    "smiles": ik_to_smiles.get(mik, row.normalized_smiles),
                    "spectra": [],
                }
                bucket[mik] = rec

            canon_add = conv.canonicalize_or_raw(row.adduct)
            sp_item = {
                "mzs": mzs.astype(np.float32),
                "ints": ints.astype(np.float32),
                "precursor_mz": float(row.precursor_mz),
                "adduct_id": ADDUCT_TO_ID.get(canon_add, 0),
                "ce_stats": parse_ce_stats(row.collision_energy_ev),
            }
            seen_counts[mik] += 1
            if len(rec["spectra"]) < max_store:
                rec["spectra"].append(sp_item)
            else:
                # Reservoir sampling across all row groups / libraries
                j = rng.randrange(seen_counts[mik])
                if j < max_store:
                    rec["spectra"][j] = sp_item

    def _featurize(mol_dict: Dict[str, dict]) -> Tuple[List[dict], np.ndarray, np.ndarray, Dict[str, List[int]]]:
        valid_recs = []
        fps_list = []
        descs_list = []
        f2m: Dict[str, List[int]] = defaultdict(list)
        for r in tqdm(mol_dict.values(), desc="Featurizing & bit-packing molecules"):
            mol = Chem.MolFromSmiles(r["smiles"])
            if mol is None or not r["spectra"]:
                continue
            r["formula"] = rdMolDescriptors.CalcMolFormula(mol)
            bits = (mol_to_morgan_bits(mol, 2048) > 0).astype(np.uint8)
            fps_list.append(np.packbits(bits))
            descs_list.append(compute_stereo_free_descriptors(mol))
            idx_new = len(valid_recs)
            valid_recs.append(r)
            f2m[r["formula"]].append(idx_new)
        return valid_recs, np.stack(fps_list, axis=0), np.stack(descs_list, axis=0), f2m

    tr_recs, tr_fps, tr_descs, tr_f2m = _featurize(train_mols)
    va_recs, va_fps, va_descs, va_f2m = _featurize(val_mols)
    print(f"Train molecules: {len(tr_recs):,} | Val molecules: {len(va_recs):,}")

    desc_mean = tr_descs.mean(axis=0, keepdims=True)
    desc_std = tr_descs.std(axis=0, keepdims=True) + 1e-6
    tr_descs = np.clip((tr_descs - desc_mean) / desc_std, -8.0, 8.0)
    va_descs = np.clip((va_descs - desc_mean) / desc_std, -8.0, 8.0)
    np.savez(out_dir / "desc_scaler.npz", mean=desc_mean, std=desc_std)

    tr_ds = MoleculeSpectrumDataset(tr_recs, tr_fps, tr_descs, tr_f2m, is_train=True)
    va_ds = MoleculeSpectrumDataset(va_recs, va_fps, va_descs, va_f2m, is_train=False)

    tr_loader = DataLoader(
        tr_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = MultiSpecContrastiveScorer(
        d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers, embed_dim=args.embed_dim
    ).to(device)
    with open(out_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "d_model": args.d_model,
                "n_heads": args.n_heads,
                "n_layers": args.n_layers,
                "embed_dim": args.embed_dim,
                "val_fold": args.val_fold,
                "enveda180_keep": args.enveda180_keep,
            },
            f,
            indent=2,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    start_epoch = 0
    best_val_loss = float("inf")
    ckpt_last = out_dir / "last.pt"
    if ckpt_last.exists():
        state = torch.load(ckpt_last, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"] + 1
        best_val_loss = state.get("best_val_loss", float("inf"))
        print(f"Resumed from epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        for batch in tqdm(tr_loader, desc=f"Epoch {epoch+1}/{args.epochs} [train]"):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                z_spec, aux_fp = model.encode_molecule_spectra(
                    batch["peak_mzs"],
                    batch["peak_ints"],
                    batch["peak_mask"],
                    batch["precursor_mz"],
                    batch["adduct_id"],
                    batch["ce_stats"],
                    batch["spec_mask"],
                )
                losses = model.compute_loss(
                    z_spec,
                    aux_fp,
                    batch["pos_fp"],
                    batch["pos_desc"],
                    batch["hard_neg_fp"],
                    batch["hard_neg_desc"],
                    batch["hard_neg_mask"],
                )
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tr_loss_sum += float(losses["loss"].item())

        scheduler.step()
        model.eval()
        va_loss_sum = 0.0
        with torch.no_grad():
            for batch in va_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    z_spec, aux_fp = model.encode_molecule_spectra(
                        batch["peak_mzs"],
                        batch["peak_ints"],
                        batch["peak_mask"],
                        batch["precursor_mz"],
                        batch["adduct_id"],
                        batch["ce_stats"],
                        batch["spec_mask"],
                    )
                    losses = model.compute_loss(
                        z_spec,
                        aux_fp,
                        batch["pos_fp"],
                        batch["pos_desc"],
                        batch["hard_neg_fp"],
                        batch["hard_neg_desc"],
                        batch["hard_neg_mask"],
                    )
                va_loss_sum += float(losses["loss"].item())

        tr_avg = tr_loss_sum / max(len(tr_loader), 1)
        va_avg = va_loss_sum / max(len(va_loader), 1)
        print(f"Epoch {epoch+1:02d} | train={tr_avg:.4f} | val={va_avg:.4f} | elapsed={time.time()-t0:.1f}s")

        payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_loss": min(best_val_loss, va_avg),
            "args": vars(args),
        }
        torch.save(payload, ckpt_last)
        if va_avg < best_val_loss:
            best_val_loss = va_avg
            torch.save(model.state_dict(), out_dir / "best_weights.pt")
            with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump({"epoch": epoch + 1, "train_loss": tr_avg, "val_loss": va_avg}, f, indent=2)


if __name__ == "__main__":
    main()
