"""Colab H100/A100 production training script for ConditionalForwardMS2Verifier.

Predicts bidirectional (m/z + reverse neutral-loss) binned MS/MS spectrum conditioned on
candidate molecule (Morgan FP + 25 stereo-free descriptors), canonical adduct, precursor m/z,
and collision energy stats. Strictly respects zero-leakage connected-component splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow.parquet as pq
import torch
from rdkit import Chem
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from colab.train_multispec_a100 import ADDUCT_TO_ID, parse_ce_stats
from src.cv.split import NP_LIBS, aggregate_splits_by_metric_ik14
from src.data.spectrum_utils import AdductConverter, clean_and_sqrt_spectrum, safe_peak_arrays
from src.features.domain_prior import compute_stereo_free_descriptors, mol_to_morgan_bits
from src.models.forward_ms2 import ConditionalForwardMS2Verifier, bin_spectrum_sqrt


def _keep_mol(ik14: str, ratio: float) -> bool:
    h = int(hashlib.md5(ik14.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h <= ratio


class ForwardMS2Dataset(Dataset):
    def __init__(
        self,
        records: List[dict],
        mol_fps_packed: np.ndarray,
        mol_descs: np.ndarray,
        mz_min: float = 30.0,
        mz_max: float = 1200.0,
        bin_width: float = 0.2,
    ) -> None:
        self.records = records
        self.mol_fps_packed = mol_fps_packed
        self.mol_descs = mol_descs
        self.mz_min = mz_min
        self.mz_max = mz_max
        self.bin_width = bin_width

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        r = self.records[idx]
        m_idx = r["mol_idx"]
        fp = np.unpackbits(self.mol_fps_packed[m_idx]).astype(np.float32)
        target = bin_spectrum_sqrt(
            r["mzs"],
            r["rel_ints"],
            mz_min=self.mz_min,
            mz_max=self.mz_max,
            bin_width=self.bin_width,
        )
        return {
            "fp": fp,
            "desc": self.mol_descs[m_idx],
            "adduct_id": r["adduct_id"],
            "precursor_mz": np.float32(r["precursor_mz"]),
            "ce_stats": r["ce_stats"],
            "target": target,
        }


def run_smoke_test(device: torch.device) -> None:
    model = ConditionalForwardMS2Verifier(hidden_dim=256, n_blocks=2, bin_width=0.5).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    bsz = 16
    fp = (torch.rand(bsz, 2048, device=device) > 0.9).float()
    desc = torch.randn(bsz, 25, device=device)
    add_id = torch.ones(bsz, dtype=torch.long, device=device)
    pre_mz = torch.rand(bsz, device=device) * 400.0 + 180.0
    ce_stats = torch.rand(bsz, 4, device=device)
    target = torch.nn.functional.normalize(torch.relu(torch.randn(bsz, model.n_bins, device=device)), dim=-1)

    for step in range(2):
        opt.zero_grad(set_to_none=True)
        pred = model(fp, desc, add_id, pre_mz, ce_stats)
        out = model.compute_loss(pred, target)
        assert torch.isfinite(out["loss"]), "Non-finite forward loss!"
        out["loss"].backward()
        opt.step()
        print(f"[FORWARD SMOKE step {step}] loss={out['loss'].item():.4f} cos={out['mean_cosine'].item():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_parquet", type=str, default="data/raw/train.parquet")
    parser.add_argument("--split_parquet", type=str, default="data/processed/cv_splits.parquet")
    parser.add_argument("--val_fold", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="checkpoints/forward_ms2_v1")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--n_blocks", type=int, default=6)
    parser.add_argument("--bin_width", type=float, default=0.2)
    parser.add_argument("--enveda180_keep", type=float, default=0.25)
    parser.add_argument("--max_specs_per_mol", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=(0 if os.name == "nt" else 2))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Forward MS2 Verifier device: {device}")
    if args.smoke:
        run_smoke_test(device)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conv = AdductConverter()

    splits_raw = pq.read_table(args.split_parquet).to_pandas()
    mol_df = aggregate_splits_by_metric_ik14(splits_raw)
    orig_to_metric = dict(zip(splits_raw["orig_inchikey14"], splits_raw["metric_ik14"]))
    ik_to_fold = dict(zip(mol_df["metric_ik14"], mol_df["fold"]))
    golden_set = set(mol_df.loc[mol_df["is_golden_val"], "metric_ik14"])
    e180_only_set = set(mol_df.loc[mol_df["libs"] == "enveda-180", "metric_ik14"])

    # Pre-featurize unique molecules once (bit-packed FPs + 25 descriptors)
    ik_to_midx: Dict[str, int] = {}
    fps_list = []
    descs_list = []
    for row in tqdm(mol_df.itertuples(index=False), total=len(mol_df), desc="Featurizing unique molecules"):
        mik = row.metric_ik14
        if mik in golden_set:
            continue  # Keep Golden Val 100% untouched by training AND checkpoint selection
        if mik in e180_only_set and not _keep_mol(mik, args.enveda180_keep):
            continue
        mol = Chem.MolFromSmiles(row.canonical_smiles)
        if mol is None:
            continue
        ik_to_midx[mik] = len(fps_list)
        fps_list.append(np.packbits((mol_to_morgan_bits(mol, 2048) > 0).astype(np.uint8)))
        descs_list.append(compute_stereo_free_descriptors(mol))

    mol_fps_packed = np.stack(fps_list, axis=0)
    mol_descs = np.stack(descs_list, axis=0)

    # Fit descriptor scaler strictly on non-val molecules
    train_midxs = [idx for ik, idx in ik_to_midx.items() if (ik not in golden_set and ik_to_fold.get(ik, -1) != args.val_fold)]
    d_mean = mol_descs[train_midxs].mean(axis=0, keepdims=True)
    d_std = mol_descs[train_midxs].std(axis=0, keepdims=True) + 1e-6
    mol_descs = np.clip((mol_descs - d_mean) / d_std, -8.0, 8.0)
    np.savez(out_dir / "desc_scaler.npz", mean=d_mean, std=d_std)

    cols = [
        "inchikey14",
        "ingest_lib",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "collision_energy_ev",
    ]
    pf = pq.ParquetFile(args.train_parquet)
    tr_recs: List[dict] = []
    va_recs: List[dict] = []
    per_mol_cnt: Dict[str, int] = {}

    for rg in tqdm(range(pf.num_row_groups), desc="Building forward MS2 spectrum dataset"):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        for row in df.itertuples(index=False):
            mik = orig_to_metric.get(row.inchikey14)
            if mik is None or mik not in ik_to_midx:
                continue
            cnt = per_mol_cnt.get(mik, 0)
            if cnt >= args.max_specs_per_mol:
                continue
            raw_mzs, raw_ints = safe_peak_arrays(row.ms2_mzs, row.ms2_normalized_intensities)
            if len(raw_mzs) < 3:
                continue
            mx = float(np.max(raw_ints))
            if not np.isfinite(mx) or mx <= 0.0:
                continue
            rel = raw_ints / mx
            mask = (
                np.isfinite(raw_mzs)
                & np.isfinite(rel)
                & (raw_mzs >= 30.0)
                & (raw_mzs <= float(row.precursor_mz) + 2.0)
                & (rel >= 0.005)
            )
            c_mzs = raw_mzs[mask].astype(np.float32)
            c_rel = rel[mask].astype(np.float32)
            if len(c_mzs) < 3:
                continue
            if len(c_mzs) > 64:
                top_idx = np.argpartition(c_rel, -64)[-64:]
                c_mzs = c_mzs[top_idx]
                c_rel = c_rel[top_idx]

            per_mol_cnt[mik] = cnt + 1
            canon_add = conv.canonicalize_or_raw(row.adduct)
            rec = {
                "mol_idx": ik_to_midx[mik],
                "mzs": c_mzs,
                "rel_ints": c_rel,
                "precursor_mz": float(row.precursor_mz),
                "adduct_id": ADDUCT_TO_ID.get(canon_add, 0),
                "ce_stats": parse_ce_stats(row.collision_energy_ev),
            }
            is_val = (mik in golden_set) or (ik_to_fold.get(mik, -1) == args.val_fold)
            if is_val:
                va_recs.append(rec)
            else:
                tr_recs.append(rec)

    print(f"Forward MS2 train spectra: {len(tr_recs):,} | val spectra: {len(va_recs):,}")
    tr_ds = ForwardMS2Dataset(tr_recs, mol_fps_packed, mol_descs, bin_width=args.bin_width)
    va_ds = ForwardMS2Dataset(va_recs, mol_fps_packed, mol_descs, bin_width=args.bin_width)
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

    model = ConditionalForwardMS2Verifier(
        hidden_dim=args.hidden_dim, n_blocks=args.n_blocks, bin_width=args.bin_width
    ).to(device)
    with open(out_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "hidden_dim": args.hidden_dim,
                "n_blocks": args.n_blocks,
                "bin_width": args.bin_width,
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

    best_cos = -1.0
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        tr_cos = 0.0
        for batch in tqdm(tr_loader, desc=f"Fwd Epoch {epoch+1}/{args.epochs} [train]"):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred = model(batch["fp"], batch["desc"], batch["adduct_id"], batch["precursor_mz"], batch["ce_stats"])
                out = model.compute_loss(pred, batch["target"])
            scaler.scale(out["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tr_cos += float(out["mean_cosine"].item())
        scheduler.step()

        model.eval()
        va_cos = 0.0
        with torch.no_grad():
            for batch in va_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    pred = model(batch["fp"], batch["desc"], batch["adduct_id"], batch["precursor_mz"], batch["ce_stats"])
                    out = model.compute_loss(pred, batch["target"])
                va_cos += float(out["mean_cosine"].item())

        tr_c = tr_cos / max(len(tr_loader), 1)
        va_c = va_cos / max(len(va_loader), 1)
        print(f"Fwd Epoch {epoch+1:02d} | train_cos={tr_c:.4f} | val_cos={va_c:.4f} | {time.time()-t0:.1f}s")
        torch.save({"epoch": epoch, "model": model.state_dict(), "val_cos": va_c, "args": vars(args)}, out_dir / "last.pt")
        if va_c > best_cos:
            best_cos = va_c
            torch.save(model.state_dict(), out_dir / "best_weights.pt")
            with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump({"epoch": epoch + 1, "train_cos": tr_c, "val_cos": va_c}, f, indent=2)


if __name__ == "__main__":
    main()
