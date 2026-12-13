"""Clean-Room training script for 2D Molecular Graph Multi-Spectrum Contrastive Scorer.

Reuses cached 2D CSR molecular graphs (`data/processed/mol_graph_csr_cache.npz`, 0.0s load)
and trains Multi-Spectrum Peak-Attention Transformer <-> 2D Graph GINE-MPNN with
symmetric InfoNCE + same-formula constitutional-isomer hard negative mining.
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
from typing import Dict, List

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from colab.train_graph_forward import CSRGraphBank
from colab.train_multispec_a100 import ADDUCT_TO_ID, parse_ce_stats
from src.cv.split import aggregate_splits_by_metric_ik14
from src.data.spectrum_utils import AdductConverter, clean_and_sqrt_spectrum, safe_peak_arrays
from src.models.graph_forward_ms2 import EDGE_FEAT_DIM
from src.models.graph_multispec import GraphMultiSpecContrastiveScorer


def _keep_mol(ik14: str, ratio: float) -> bool:
    h = int(hashlib.md5(ik14.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h <= ratio


class GraphMultiSpecDataset(Dataset):
    """Molecule-grouped multi-spectrum dataset paired with CSR graph indices & same-formula hard negatives."""

    def __init__(
        self,
        mol_records: List[dict],
        formula_to_mids: Dict[str, List[int]],
        max_peaks: int = 96,
        max_spectra: int = 6,
        n_hard_negs: int = 4,
        is_train: bool = True,
    ) -> None:
        self.mol_records = mol_records
        self.formula_to_mids = formula_to_mids
        self.max_peaks = max_peaks
        self.max_spectra = max_spectra
        self.n_hard_negs = n_hard_negs
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.mol_records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.mol_records[idx]
        specs = rec["spectra"]
        n_avail = len(specs)
        if self.is_train:
            k = min(n_avail, random.choices([1, 2, 3, 4, 5, 6], weights=[24, 24, 22, 14, 9, 7])[0])
            chosen = random.sample(specs, k)
        else:
            chosen = specs[: self.max_spectra]

        peak_mzs = np.zeros((self.max_spectra, self.max_peaks), dtype=np.float32)
        peak_ints = np.zeros((self.max_spectra, self.max_peaks), dtype=np.float32)
        peak_mask = np.zeros((self.max_spectra, self.max_peaks), dtype=bool)
        precursor_mz = np.zeros(self.max_spectra, dtype=np.float32)
        adduct_id = np.zeros(self.max_spectra, dtype=np.int64)
        ce_stats = np.zeros((self.max_spectra, 4), dtype=np.float32)
        spec_mask = np.zeros(self.max_spectra, dtype=bool)

        for i, sp in enumerate(chosen):
            n_p = min(len(sp["mzs"]), self.max_peaks)
            peak_mzs[i, :n_p] = sp["mzs"][:n_p]
            peak_ints[i, :n_p] = sp["ints"][:n_p]
            peak_mask[i, :n_p] = True
            precursor_mz[i] = sp["precursor_mz"]
            adduct_id[i] = sp["adduct_id"]
            ce_stats[i] = sp["ce_stats"]
            spec_mask[i] = True

        m_idx = rec["mol_idx"]
        hard_mids: List[int] = []
        if self.is_train and self.n_hard_negs > 0:
            iso_pool = self.formula_to_mids.get(rec["formula"], [])
            if len(iso_pool) > 1:
                cands = [m for m in iso_pool if m != m_idx]
                if cands:
                    hard_mids = random.sample(cands, min(len(cands), self.n_hard_negs))

        return {
            "mol_idx": m_idx,
            "hard_mids": hard_mids,
            "peak_mzs": peak_mzs,
            "peak_ints": peak_ints,
            "peak_mask": peak_mask,
            "precursor_mz": precursor_mz,
            "adduct_id": adduct_id,
            "ce_stats": ce_stats,
            "spec_mask": spec_mask,
        }


class GraphMultiSpecCollate:
    """Picklable top-level collate packing unique positive + hard-negative graphs once per batch."""

    def __init__(self, bank: CSRGraphBank, n_hard_negs: int = 4) -> None:
        self.bank = bank
        self.n_hard_negs = n_hard_negs

    def __call__(self, samples: List[dict]) -> dict:
        bank = self.bank
        bsz = len(samples)

        # Deduplicate all graphs needed in this batch (positives + hard negatives) for speed
        uniq_mids: List[int] = []
        mid_to_local: Dict[int, int] = {}

        def _reg(m: int) -> int:
            li = mid_to_local.get(m)
            if li is None:
                li = len(uniq_mids)
                mid_to_local[m] = li
                uniq_mids.append(m)
            return li

        pos_local = np.zeros(bsz, dtype=np.int64)
        hard_local = np.zeros((bsz, self.n_hard_negs), dtype=np.int64)
        hard_mask = np.zeros((bsz, self.n_hard_negs), dtype=bool)
        for i, s in enumerate(samples):
            pos_local[i] = _reg(s["mol_idx"])
            for j, hm in enumerate(s["hard_mids"][: self.n_hard_negs]):
                hard_local[i, j] = _reg(hm)
                hard_mask[i, j] = True

        xs, srcs, dsts, eas, batch_idx, descs = [], [], [], [], [], []
        offset = 0
        for g_i, m in enumerate(uniq_mids):
            n0, n1 = int(bank.node_off[m]), int(bank.node_off[m + 1])
            e0, e1 = int(bank.edge_off[m]), int(bank.edge_off[m + 1])
            n_len = n1 - n0
            xs.append(bank.node_x[n0:n1])
            batch_idx.append(np.full(n_len, g_i, dtype=np.int64))
            if e1 > e0:
                srcs.append(bank.edge_src[e0:e1].astype(np.int64) + offset)
                dsts.append(bank.edge_dst[e0:e1].astype(np.int64) + offset)
                eas.append(bank.edge_attr[e0:e1])
            offset += n_len
            descs.append(bank.mol_descs[m])

        node_x = torch.from_numpy(np.concatenate(xs, axis=0)).float()
        g_batch = torch.from_numpy(np.concatenate(batch_idx, axis=0))
        if srcs:
            edge_index = torch.from_numpy(np.stack([np.concatenate(srcs), np.concatenate(dsts)], axis=0))
            edge_attr = torch.from_numpy(np.concatenate(eas, axis=0)).float()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, EDGE_FEAT_DIM), dtype=torch.float32)

        return {
            "peak_mzs": torch.from_numpy(np.stack([s["peak_mzs"] for s in samples])),
            "peak_ints": torch.from_numpy(np.stack([s["peak_ints"] for s in samples])),
            "peak_mask": torch.from_numpy(np.stack([s["peak_mask"] for s in samples])),
            "precursor_mz": torch.from_numpy(np.stack([s["precursor_mz"] for s in samples])),
            "adduct_id": torch.from_numpy(np.stack([s["adduct_id"] for s in samples])),
            "ce_stats": torch.from_numpy(np.stack([s["ce_stats"] for s in samples])),
            "spec_mask": torch.from_numpy(np.stack([s["spec_mask"] for s in samples])),
            "node_x": node_x,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "g_batch": g_batch,
            "desc": torch.from_numpy(np.stack(descs, axis=0)),
            "pos_local": torch.from_numpy(pos_local),
            "hard_local": torch.from_numpy(hard_local),
            "hard_mask": torch.from_numpy(hard_mask),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_parquet", type=str, default="data/raw/train.parquet")
    parser.add_argument("--split_parquet", type=str, default="data/processed/cv_splits.parquet")
    parser.add_argument("--graph_cache", type=str, default="data/processed/mol_graph_csr_cache.npz")
    parser.add_argument("--val_fold", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="checkpoints/graph_multispec_v1_f0")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--d_model", type=int, default=384)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--gnn_dim", type=int, default=320)
    parser.add_argument("--n_gnn_layers", type=int, default=6)
    parser.add_argument("--embed_dim", type=int, default=512)
    parser.add_argument("--enveda180_keep", type=float, default=0.35)
    parser.add_argument("--max_specs_per_mol", type=int, default=8)
    parser.add_argument("--n_hard_negs", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=(0 if os.name == "nt" else 4))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"GraphMultiSpecContrastive device: {device}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conv = AdductConverter()

    splits_raw = pq.read_table(args.split_parquet).to_pandas()
    mol_df = aggregate_splits_by_metric_ik14(splits_raw)
    orig_to_metric = dict(zip(splits_raw["orig_inchikey14"], splits_raw["metric_ik14"]))
    ik_to_fold = dict(zip(mol_df["metric_ik14"], mol_df["fold"]))
    ik_to_form = dict(zip(mol_df["metric_ik14"], mol_df["molecular_formula"].astype(str)))
    golden_set = set(mol_df.loc[mol_df["is_golden_val"], "metric_ik14"])
    e180_only_set = set(mol_df.loc[mol_df["libs"] == "enveda-180", "metric_ik14"])

    bank, ik_to_midx = CSRGraphBank.build_or_load(mol_df, Path(args.graph_cache))

    pf = pq.ParquetFile(args.train_parquet)
    cols = ["inchikey14", "adduct", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    mol_specs: Dict[str, List[dict]] = defaultdict(list)

    for rg in tqdm(range(pf.num_row_groups), desc="Streaming train spectra"):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        for row in df.itertuples(index=False):
            mik = orig_to_metric.get(str(row.inchikey14))
            if mik is None or mik not in ik_to_midx:
                continue
            is_val = (ik_to_fold.get(mik, -1) == args.val_fold) or (mik in golden_set)
            if (not is_val) and (mik in e180_only_set) and not _keep_mol(mik, args.enveda180_keep):
                continue
            if len(mol_specs[mik]) >= args.max_specs_per_mol:
                continue
            pmz = float(row.precursor_mz)
            if not np.isfinite(pmz) or pmz < 40.0 or pmz > 1200.0:
                continue
            raw_mzs, raw_ints = safe_peak_arrays(row.ms2_mzs, row.ms2_normalized_intensities)
            mzs, sqrt_ints = clean_and_sqrt_spectrum(raw_mzs, raw_ints, pmz, max_peaks=96)
            if len(mzs) < 3:
                continue
            canon_add = conv.canonicalize_or_raw(str(row.adduct))
            mol_specs[mik].append(
                {
                    "mzs": mzs,
                    "ints": sqrt_ints,
                    "precursor_mz": np.float32(pmz),
                    "adduct_id": ADDUCT_TO_ID.get(canon_add, 0),
                    "ce_stats": parse_ce_stats(row.collision_energy_ev),
                }
            )

    train_recs: List[dict] = []
    val_recs: List[dict] = []
    train_form_to_mids: Dict[str, List[int]] = defaultdict(list)
    for mik, sp_list in mol_specs.items():
        m_idx = ik_to_midx[mik]
        form = ik_to_form.get(mik, "")
        is_val = (ik_to_fold.get(mik, -1) == args.val_fold) or (mik in golden_set)
        rec = {"mol_idx": m_idx, "formula": form, "spectra": sp_list}
        if is_val:
            val_recs.append(rec)
        else:
            train_recs.append(rec)
            if form:
                train_form_to_mids[form].append(m_idx)

    print(f"Loaded GraphMultiSpec molecules: train={len(train_recs):,}, val={len(val_recs):,}")
    random.Random(42).shuffle(train_recs)

    collate_tr = GraphMultiSpecCollate(bank, n_hard_negs=args.n_hard_negs)
    collate_va = GraphMultiSpecCollate(bank, n_hard_negs=0)
    train_ds = GraphMultiSpecDataset(train_recs, train_form_to_mids, n_hard_negs=args.n_hard_negs, is_train=True)
    val_ds = GraphMultiSpecDataset(val_recs[:15_000], {}, n_hard_negs=0, is_train=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        collate_fn=collate_tr,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        collate_fn=collate_va,
    )

    model = GraphMultiSpecContrastiveScorer(
        d_model=args.d_model,
        n_heads=8,
        n_layers=args.n_layers,
        gnn_dim=args.gnn_dim,
        n_gnn_layers=args.n_gnn_layers,
        embed_dim=args.embed_dim,
    ).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = min(len(train_loader), max(1, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.02, 0.5 * (1.0 + float(np.cos(np.pi * prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_val_loss = 1e9
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, tr_top1, n_tr = 0.0, 0.0, 0
        for b in tqdm(train_loader, desc=f"GraphMS Ep {ep}/{args.epochs} [train]", leave=False):
            pm = b["peak_mzs"].to(device, non_blocking=True)
            pi = b["peak_ints"].to(device, non_blocking=True)
            pmk = b["peak_mask"].to(device, non_blocking=True)
            pmz = b["precursor_mz"].to(device, non_blocking=True)
            aid = b["adduct_id"].to(device, non_blocking=True)
            ce = b["ce_stats"].to(device, non_blocking=True)
            smk = b["spec_mask"].to(device, non_blocking=True)
            nx = b["node_x"].to(device, non_blocking=True)
            ei = b["edge_index"].to(device, non_blocking=True)
            ea = b["edge_attr"].to(device, non_blocking=True)
            gb = b["g_batch"].to(device, non_blocking=True)
            ds = b["desc"].to(device, non_blocking=True)
            pl = b["pos_local"].to(device, non_blocking=True)
            hl = b["hard_local"].to(device, non_blocking=True)
            hmk = b["hard_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                z_spec = model.encode_molecule_spectra(pm, pi, pmk, pmz, aid, ce, smk)
                z_all = model.encode_graph_structures(nx, ei, ea, gb, ds)
                z_pos = z_all[pl]
                z_hard = z_all[hl] if hmk.any() else None
                out = model.compute_loss(z_spec, z_pos, z_hard=z_hard, hard_mask=hmk)
            if scaler.is_enabled():
                scaler.scale(out["loss"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            scheduler.step()
            tr_loss += float(out["loss"].item())
            tr_top1 += float(out["in_batch_top1"].item())
            n_tr += 1

        model.eval()
        va_loss, va_top1, n_va = 0.0, 0.0, 0
        with torch.no_grad():
            for b in val_loader:
                pm = b["peak_mzs"].to(device, non_blocking=True)
                pi = b["peak_ints"].to(device, non_blocking=True)
                pmk = b["peak_mask"].to(device, non_blocking=True)
                pmz = b["precursor_mz"].to(device, non_blocking=True)
                aid = b["adduct_id"].to(device, non_blocking=True)
                ce = b["ce_stats"].to(device, non_blocking=True)
                smk = b["spec_mask"].to(device, non_blocking=True)
                nx = b["node_x"].to(device, non_blocking=True)
                ei = b["edge_index"].to(device, non_blocking=True)
                ea = b["edge_attr"].to(device, non_blocking=True)
                gb = b["g_batch"].to(device, non_blocking=True)
                ds = b["desc"].to(device, non_blocking=True)
                pl = b["pos_local"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    z_spec = model.encode_molecule_spectra(pm, pi, pmk, pmz, aid, ce, smk)
                    z_all = model.encode_graph_structures(nx, ei, ea, gb, ds)
                    out = model.compute_loss(z_spec, z_all[pl])
                va_loss += float(out["loss"].item())
                va_top1 += float(out["in_batch_top1"].item())
                n_va += 1

        tr_l, va_l = tr_loss / max(n_tr, 1), va_loss / max(n_va, 1)
        tr_t, va_t = tr_top1 / max(n_tr, 1), va_top1 / max(n_va, 1)
        print(f"GraphMS Epoch {ep:02d} | tr_loss={tr_l:.4f} (top1={tr_t:.3f}) | va_loss={va_l:.4f} (top1={va_t:.3f}) | {time.time()-t0:.1f}s")
        if va_l < best_val_loss:
            best_val_loss = va_l
            torch.save(
                {"model_state": model.state_dict(), "args": vars(args), "val_loss": best_val_loss, "val_top1": va_t},
                out_dir / "best_graph_multispec.pt",
            )
            with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump({"best_val_loss": best_val_loss, "val_top1": va_t, "epoch": ep, "val_fold": args.val_fold}, f, indent=2)


if __name__ == "__main__":
    main()
