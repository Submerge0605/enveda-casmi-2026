"""Production training script for 2D Molecular Graph GINE-MPNN Forward MS/MS Verifier.

Works seamlessly on both local RTX 5060 and Colab G4 Blackwell / H100 / A100.
Stores all 274k unique molecular graphs in compact CSR uint8/uint16 arrays (~560 MB RAM)
and caches them on disk so multi-fold training skips RDKit graph construction after Fold 0.
Strictly respects zero-leakage connected-component splits (cv_splits.parquet).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from rdkit import Chem
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from colab.train_multispec_a100 import ADDUCT_TO_ID, parse_ce_stats
from src.cv.split import NP_LIBS, aggregate_splits_by_metric_ik14
from src.data.spectrum_utils import AdductConverter, clean_and_sqrt_spectrum, safe_peak_arrays
from src.features.domain_prior import compute_stereo_free_descriptors
from src.models.forward_ms2 import bin_spectrum_sqrt
from src.models.graph_forward_ms2 import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    GraphForwardMS2Verifier,
    mol_to_graph_arrays,
)


def _keep_mol(ik14: str, ratio: float) -> bool:
    h = int(hashlib.md5(ik14.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h <= ratio


class CSRGraphBank:
    """Memory-compact CSR storage for all unique molecular 2D graphs + 25 descriptors."""

    def __init__(
        self,
        node_off: np.ndarray,
        node_x: np.ndarray,
        edge_off: np.ndarray,
        edge_src: np.ndarray,
        edge_dst: np.ndarray,
        edge_attr: np.ndarray,
        mol_descs: np.ndarray,
    ) -> None:
        self.node_off = node_off
        self.node_x = node_x
        self.edge_off = edge_off
        self.edge_src = edge_src
        self.edge_dst = edge_dst
        self.edge_attr = edge_attr
        self.mol_descs = mol_descs

    @classmethod
    def build_or_load(cls, mol_df, cache_path: Path) -> Tuple["CSRGraphBank", Dict[str, int]]:
        iks = mol_df["metric_ik14"].astype(str).tolist()
        ik_to_midx = {ik: i for i, ik in enumerate(iks)}
        if cache_path.exists():
            t0 = time.time()
            z = np.load(cache_path)
            if int(len(z["node_off"]) - 1) == len(iks):
                print(f"[GraphBank] Loaded cached 2D CSR graphs ({len(iks):,} mols) in {time.time()-t0:.1f}s")
                return (
                    cls(
                        z["node_off"],
                        z["node_x"],
                        z["edge_off"],
                        z["edge_src"],
                        z["edge_dst"],
                        z["edge_attr"],
                        z["mol_descs"],
                    ),
                    ik_to_midx,
                )

        node_xs: List[np.ndarray] = []
        edge_srcs: List[np.ndarray] = []
        edge_dsts: List[np.ndarray] = []
        edge_attrs: List[np.ndarray] = []
        descs: List[np.ndarray] = []
        node_off = np.zeros(len(iks) + 1, dtype=np.int64)
        edge_off = np.zeros(len(iks) + 1, dtype=np.int64)
        n_cur = 0
        e_cur = 0

        for i, row in enumerate(tqdm(mol_df.itertuples(index=False), total=len(mol_df), desc="Building 2D CSR graphs")):
            mol = Chem.MolFromSmiles(str(row.canonical_smiles))
            x, ei, ea = mol_to_graph_arrays(mol)
            # Cap extremely giant polymers safely at 256 atoms for uint16 edge indices
            if x.shape[0] > 256:
                x = x[:256]
                keep_e = (ei[0] < 256) & (ei[1] < 256)
                ei = ei[:, keep_e]
                ea = ea[keep_e]
            node_xs.append(x.astype(np.uint8))
            if ei.shape[1] > 0:
                edge_srcs.append(ei[0].astype(np.uint16))
                edge_dsts.append(ei[1].astype(np.uint16))
                edge_attrs.append(ea.astype(np.uint8))
            n_cur += x.shape[0]
            e_cur += ei.shape[1]
            node_off[i + 1] = n_cur
            edge_off[i + 1] = e_cur
            descs.append(compute_stereo_free_descriptors(mol))

        all_nx = np.concatenate(node_xs, axis=0)
        all_es = np.concatenate(edge_srcs, axis=0) if edge_srcs else np.zeros(0, dtype=np.uint16)
        all_ed = np.concatenate(edge_dsts, axis=0) if edge_dsts else np.zeros(0, dtype=np.uint16)
        all_ea = np.concatenate(edge_attrs, axis=0) if edge_attrs else np.zeros((0, EDGE_FEAT_DIM), dtype=np.uint8)
        all_descs = np.stack(descs, axis=0).astype(np.float32)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            node_off=node_off,
            node_x=all_nx,
            edge_off=edge_off,
            edge_src=all_es,
            edge_dst=all_ed,
            edge_attr=all_ea,
            mol_descs=all_descs,
        )
        print(
            f"[GraphBank] Saved CSR cache to {cache_path} "
            f"(nodes={len(all_nx):,}, dir_edges={len(all_es):,})"
        )
        return cls(node_off, all_nx, edge_off, all_es, all_ed, all_ea, all_descs), ik_to_midx


class GraphForwardDataset(Dataset):
    def __init__(
        self,
        records: List[dict],
        bank: CSRGraphBank,
        mz_min: float = 30.0,
        mz_max: float = 1200.0,
        bin_width: float = 0.10,
    ) -> None:
        self.records = records
        self.bank = bank
        self.mz_min = mz_min
        self.mz_max = mz_max
        self.bin_width = bin_width

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        r = self.records[idx]
        m_idx = r["mol_idx"]
        target = bin_spectrum_sqrt(
            r["mzs"],
            r["rel_ints"],
            mz_min=self.mz_min,
            mz_max=self.mz_max,
            bin_width=self.bin_width,
        )
        return {
            "mol_idx": m_idx,
            "adduct_id": r["adduct_id"],
            "precursor_mz": np.float32(r["precursor_mz"]),
            "ce_stats": r["ce_stats"],
            "target": target,
        }


class GraphCollate:
    """Picklable top-level collate callable for multi-worker Linux/Windows DataLoaders."""

    def __init__(self, bank: CSRGraphBank) -> None:
        self.bank = bank

    def __call__(self, samples: List[dict]) -> dict:
        bank = self.bank
        xs, srcs, dsts, eas, batch_idx, descs = [], [], [], [], [], []
        add_ids, pmzs, ces, tgts = [], [], [], []
        offset = 0
        for b_i, s in enumerate(samples):
            m = s["mol_idx"]
            n0, n1 = int(bank.node_off[m]), int(bank.node_off[m + 1])
            e0, e1 = int(bank.edge_off[m]), int(bank.edge_off[m + 1])
            n_len = n1 - n0
            xs.append(bank.node_x[n0:n1])
            batch_idx.append(np.full(n_len, b_i, dtype=np.int64))
            if e1 > e0:
                srcs.append(bank.edge_src[e0:e1].astype(np.int64) + offset)
                dsts.append(bank.edge_dst[e0:e1].astype(np.int64) + offset)
                eas.append(bank.edge_attr[e0:e1])
            offset += n_len
            descs.append(bank.mol_descs[m])
            add_ids.append(s["adduct_id"])
            pmzs.append(s["precursor_mz"])
            ces.append(s["ce_stats"])
            tgts.append(s["target"])

        node_x = torch.from_numpy(np.concatenate(xs, axis=0)).float()
        batch = torch.from_numpy(np.concatenate(batch_idx, axis=0))
        if srcs:
            edge_index = torch.from_numpy(np.stack([np.concatenate(srcs), np.concatenate(dsts)], axis=0))
            edge_attr = torch.from_numpy(np.concatenate(eas, axis=0)).float()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, EDGE_FEAT_DIM), dtype=torch.float32)

        return {
            "node_x": node_x,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "batch": batch,
            "desc": torch.from_numpy(np.stack(descs, axis=0)),
            "adduct_id": torch.tensor(add_ids, dtype=torch.long),
            "precursor_mz": torch.tensor(pmzs, dtype=torch.float32),
            "ce_stats": torch.from_numpy(np.stack(ces, axis=0)),
            "target": torch.from_numpy(np.stack(tgts, axis=0)),
        }


def make_graph_collate(bank: CSRGraphBank):
    return GraphCollate(bank)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_parquet", type=str, default="data/raw/train.parquet")
    parser.add_argument("--split_parquet", type=str, default="data/processed/cv_splits.parquet")
    parser.add_argument("--graph_cache", type=str, default="data/processed/mol_graph_csr_cache.npz")
    parser.add_argument("--val_fold", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="checkpoints/graph_forward_v1_010da_f0")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--gnn_dim", type=int, default=256)
    parser.add_argument("--n_gnn_layers", type=int, default=5)
    parser.add_argument("--head_dim", type=int, default=512)
    parser.add_argument("--bin_width", type=float, default=0.10)
    parser.add_argument("--enveda180_keep", type=float, default=0.25)
    parser.add_argument("--max_specs_per_mol", type=int, default=6)
    parser.add_argument("--use_desc_norm", action="store_true")
    parser.add_argument("--num_workers", type=int, default=(0 if os.name == "nt" else 2))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"GraphForwardMS2 Verifier device: {device}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conv = AdductConverter()

    splits_raw = pq.read_table(args.split_parquet).to_pandas()
    mol_df = aggregate_splits_by_metric_ik14(splits_raw)
    orig_to_metric = dict(zip(splits_raw["orig_inchikey14"], splits_raw["metric_ik14"]))
    ik_to_fold = dict(zip(mol_df["metric_ik14"], mol_df["fold"]))
    golden_set = set(mol_df.loc[mol_df["is_golden_val"], "metric_ik14"])
    e180_only_set = set(mol_df.loc[mol_df["libs"] == "enveda-180", "metric_ik14"])

    bank, ik_to_midx = CSRGraphBank.build_or_load(mol_df, Path(args.graph_cache))

    pf = pq.ParquetFile(args.train_parquet)
    cols = ["inchikey14", "ingest_lib", "adduct", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    mol_counts: Dict[str, int] = {}
    train_recs: List[dict] = []
    val_recs: List[dict] = []

    for rg in tqdm(range(pf.num_row_groups), desc="Streaming train spectra"):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        for row in df.itertuples(index=False):
            mik = orig_to_metric.get(str(row.inchikey14))
            if mik is None:
                continue
            m_idx = ik_to_midx.get(mik)
            if m_idx is None:
                continue
            is_val = (ik_to_fold.get(mik, -1) == args.val_fold) or (mik in golden_set)
            if (not is_val) and (mik in e180_only_set) and not _keep_mol(mik, args.enveda180_keep):
                continue
            cnt = mol_counts.get(mik, 0)
            if cnt >= args.max_specs_per_mol:
                continue
            pmz = float(row.precursor_mz)
            if not np.isfinite(pmz) or pmz < 40.0 or pmz > 1200.0:
                continue
            raw_mzs, raw_ints = safe_peak_arrays(row.ms2_mzs, row.ms2_normalized_intensities)
            mzs, sqrt_ints = clean_and_sqrt_spectrum(raw_mzs, raw_ints, pmz, max_peaks=64)
            if len(mzs) < 3:
                continue
            canon_add = conv.canonicalize_or_raw(str(row.adduct))
            rec = {
                "mol_idx": m_idx,
                "adduct_id": ADDUCT_TO_ID.get(canon_add, 0),
                "precursor_mz": pmz,
                "ce_stats": parse_ce_stats(row.collision_energy_ev),
                "mzs": mzs,
                "rel_ints": (sqrt_ints**2).astype(np.float32),
            }
            mol_counts[mik] = cnt + 1
            if is_val:
                val_recs.append(rec)
            else:
                train_recs.append(rec)

    print(f"Loaded GraphForward spectra: train={len(train_recs):,}, val={len(val_recs):,}")
    random.Random(42).shuffle(train_recs)

    collate_fn = make_graph_collate(bank)
    train_ds = GraphForwardDataset(train_recs, bank, bin_width=args.bin_width)
    val_ds = GraphForwardDataset(val_recs[:40_000], bank, bin_width=args.bin_width)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        collate_fn=collate_fn,
    )

    model = GraphForwardMS2Verifier(
        gnn_dim=args.gnn_dim,
        n_gnn_layers=args.n_gnn_layers,
        head_dim=args.head_dim,
        bin_width=args.bin_width,
        use_desc_norm=args.use_desc_norm,
    ).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M (n_bins={model.n_bins})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_val_cos = -1.0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_cos, n_tr = 0.0, 0
        for batch in tqdm(train_loader, desc=f"GraphFwd Ep {ep}/{args.epochs} [train]", leave=False):
            nx = batch["node_x"].to(device, non_blocking=True)
            ei = batch["edge_index"].to(device, non_blocking=True)
            ea = batch["edge_attr"].to(device, non_blocking=True)
            bt = batch["batch"].to(device, non_blocking=True)
            desc = batch["desc"].to(device, non_blocking=True)
            add_id = batch["adduct_id"].to(device, non_blocking=True)
            pmz = batch["precursor_mz"].to(device, non_blocking=True)
            ce = batch["ce_stats"].to(device, non_blocking=True)
            tgt = batch["target"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred = model(nx, ei, ea, bt, desc, add_id, pmz, ce)
                out = model.compute_loss(pred, tgt)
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
            tr_cos += float(out["mean_cosine"].item())
            n_tr += 1
        scheduler.step()

        model.eval()
        va_cos, n_va = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                nx = batch["node_x"].to(device, non_blocking=True)
                ei = batch["edge_index"].to(device, non_blocking=True)
                ea = batch["edge_attr"].to(device, non_blocking=True)
                bt = batch["batch"].to(device, non_blocking=True)
                desc = batch["desc"].to(device, non_blocking=True)
                add_id = batch["adduct_id"].to(device, non_blocking=True)
                pmz = batch["precursor_mz"].to(device, non_blocking=True)
                ce = batch["ce_stats"].to(device, non_blocking=True)
                tgt = batch["target"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    pred = model(nx, ei, ea, bt, desc, add_id, pmz, ce)
                    out = model.compute_loss(pred, tgt)
                va_cos += float(out["mean_cosine"].item())
                n_va += 1

        tr_m = tr_cos / max(n_tr, 1)
        va_m = va_cos / max(n_va, 1)
        print(f"GraphFwd Epoch {ep:02d} | train_cos={tr_m:.4f} | val_cos={va_m:.4f} | {time.time()-t0:.1f}s")
        if va_m > best_val_cos:
            best_val_cos = va_m
            torch.save(
                {"model_state": model.state_dict(), "args": vars(args), "val_cos": best_val_cos},
                out_dir / "best_graph_forward.pt",
            )
            with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump({"best_val_cos": best_val_cos, "epoch": ep, "val_fold": args.val_fold}, f, indent=2)


if __name__ == "__main__":
    main()
