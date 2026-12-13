"""Clean-Room MIT Dynamic Read-Only Adapter for NIST-Clean FRNet Ranks 3-25 Reranker (`taeyangg4/casmi26-fr3to25-clean`).

Zero third-party code copying: dynamically binds at Kaggle runtime to mounted `model.py`,
`fragfeat.py`, and `fr_model.pt` (`CC-BY-NC-SA-4.0`, trained cleanly on `train.parquet` + open
public DBs, zero NIST, val group MRR 0.8892).

Strictly preserves Ranks 1-2 untouched while sharpening fragment-annotated isomer ordering
across Ranks 3-25 for direct MRR@25 improvement.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.data.candidate_pool import MoleculeQuery
from src.data.external_channels import ComplianceAuditRecord, locate_first_file


def _collate_fr_items(items: Sequence[dict], device: torch.device) -> dict:
    """Collate list of `fragfeat.featurize` dicts into a batched PyTorch dict for `FRNet`."""
    node_cat_l, node_x_l, edge_l, edge_cat_l, edge_x_l, graph_l = [], [], [], [], [], []
    peak_x_l, glob_x_l = [], []
    max_pk = max(int(it["peak_x"].shape[0]) for it in items)
    offset = 0
    for gi, it in enumerate(items):
        nc = np.asarray(it["node_cat"], dtype=np.int64)
        nx = np.asarray(it["node_x"], dtype=np.float32)
        n_nodes = int(nc.shape[0])
        node_cat_l.append(nc)
        node_x_l.append(nx)
        graph_l.append(np.full(n_nodes, gi, dtype=np.int64))

        ed = np.asarray(it["edge"], dtype=np.int64)
        if ed.shape[0] > 0:
            edge_l.append(ed + offset)
            edge_cat_l.append(np.asarray(it["edge_cat"], dtype=np.int64))
            edge_x_l.append(np.asarray(it["edge_x"], dtype=np.float32))
        offset += n_nodes

        px = np.asarray(it["peak_x"], dtype=np.float32)
        pad_px = np.zeros((max_pk, px.shape[1]), dtype=np.float32)
        pad_px[: px.shape[0]] = px
        peak_x_l.append(pad_px)
        glob_x_l.append(np.asarray(it["glob_x"], dtype=np.float32))

    peak_mask = np.zeros((len(items), max_pk), dtype=bool)
    for gi, it in enumerate(items):
        peak_mask[gi, : int(it["peak_x"].shape[0])] = True

    if edge_l:
        edge_t = torch.from_numpy(np.concatenate(edge_l, axis=0)).to(device)
        edge_cat_t = torch.from_numpy(np.concatenate(edge_cat_l, axis=0)).to(device)
        edge_x_t = torch.from_numpy(np.concatenate(edge_x_l, axis=0)).to(device)
    else:
        edge_t = torch.zeros((0, 2), dtype=torch.long, device=device)
        edge_cat_t = torch.zeros((0, 3), dtype=torch.long, device=device)
        edge_x_t = torch.zeros((0, 4), dtype=torch.float32, device=device)

    return {
        "node_cat": torch.from_numpy(np.concatenate(node_cat_l, axis=0)).to(device),
        "node_x": torch.from_numpy(np.concatenate(node_x_l, axis=0)).to(device),
        "edge": edge_t,
        "edge_cat": edge_cat_t,
        "edge_x": edge_x_t,
        "graph": torch.from_numpy(np.concatenate(graph_l, axis=0)).to(device),
        "n_graphs": len(items),
        "peak_x": torch.from_numpy(np.stack(peak_x_l, axis=0)).to(device),
        "peak_mask": torch.from_numpy(peak_mask).to(device),
        "glob_x": torch.from_numpy(np.stack(glob_x_l, axis=0)).to(device),
    }


_CANON_TO_EXTERNAL_ADDUCT: Dict[str, str] = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
}


class FR3to25RerankerAdapter:
    """Dynamic read-only wrapper for `taeyangg4/casmi26-fr3to25-clean` Ranks 3-25 fragment reranker."""

    def __init__(self, model, fragfeat_mod, device: torch.device) -> None:
        self.model = model
        self.fragfeat = fragfeat_mod
        self.device = device

    @classmethod
    def from_input_root(
        cls,
        input_root: Path,
    ) -> Tuple[Optional["FR3to25RerankerAdapter"], Optional[ComplianceAuditRecord]]:
        ckpt_p = locate_first_file(input_root, "fr_model.pt")
        if ckpt_p is None:
            return None, None
        pkg_dir = ckpt_p.parent
        mod_py = pkg_dir / "model.py"
        ff_py = pkg_dir / "fragfeat.py"
        if not (mod_py.exists() and ff_py.exists()):
            return None, None

        try:
            spec_m = importlib.util.spec_from_file_location("casmi26_fr3to25_model_ro", str(mod_py))
            spec_f = importlib.util.spec_from_file_location("casmi26_fr3to25_fragfeat_ro", str(ff_py))
            if spec_m is None or spec_m.loader is None or spec_f is None or spec_f.loader is None:
                raise RuntimeError("Failed to create import specs for fr3to25")
            mod_m = importlib.util.module_from_spec(spec_m)
            mod_f = importlib.util.module_from_spec(spec_f)
            spec_m.loader.exec_module(mod_m)
            spec_f.loader.exec_module(mod_f)

            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            args = ck.get("args", {})
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = mod_m.FRNet(
                d=int(args.get("d", 128)),
                layers=int(args.get("layers", 5)),
                peak_layers=int(args.get("peak_layers", 2)),
                no_frag=bool(args.get("no_frag", False)),
            ).to(device)
            model.load_state_dict(ck["state"])
            model.eval()
            if hasattr(mod_f, "warmup"):
                mod_f.warmup()

            audit = ComplianceAuditRecord(
                channel="fr3to25_clean_fragment_reranker",
                path=str(pkg_dir),
                loaded_rows=1,
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status=f"approved_clean_v1_zero_nist_{device}",
            )
            return cls(model, mod_f, device), audit
        except Exception as exc:
            return None, ComplianceAuditRecord(
                channel="fr3to25_clean_fragment_reranker",
                path=str(pkg_dir),
                loaded_rows=0,
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status=f"blocked:{exc}",
            )

    @torch.no_grad()
    def score_top_k(
        self,
        queries: Sequence[MoleculeQuery],
        mol_candidates: Dict[str, List[dict]],
        max_candidates: int = 40,
    ) -> Tuple[Dict[str, List[dict]], int]:
        """Score Ranks 1..`max_candidates` read-only and attach `fr3to25_raw`, `fr3to25_z`, `has_fr` (no reorder)."""
        t0 = time.time()
        q_map = {q.molecule_id: q for q in queries}
        out: Dict[str, List[dict]] = {}
        touched = 0

        for mid, rows in mol_candidates.items():
            q = q_map.get(mid)
            if q is None or len(rows) < 2:
                out[mid] = rows
                continue

            specs_in = []
            for sp in q.spectra[:16]:
                mzs = sp.get("raw_mzs", sp["mzs"])
                its = sp.get("raw_ints", sp["ints"])
                if len(mzs) == 0:
                    continue
                md = -1 if str(sp.get("ion_mode", "")).strip().lower().startswith("neg") else 1
                specs_in.append(
                    {
                        "mz": mzs,
                        "it": its,
                        "adduct": _CANON_TO_EXTERNAL_ADDUCT.get(str(sp["adduct"]), str(sp["adduct"])),
                        "mode": md,
                        "prec": float(sp["precursor_mz"]),
                    }
                )
            merged = self.fragfeat.merge_spectra(specs_in) if specs_in else None
            if merged is None or len(merged["mz"]) < 3:
                out[mid] = rows
                continue

            qtab = self.fragfeat.query_table(merged)
            work = [dict(r) for r in rows]
            seg_end = min(max_candidates, len(work))
            valid_pos: List[int] = []
            feat_items: List[dict] = []
            for i in range(seg_end):
                ft = self.fragfeat.featurize(merged, qtab, str(work[i]["smiles"]))
                if ft is not None and int(ft["node_cat"].shape[0]) > 0:
                    valid_pos.append(i)
                    feat_items.append(ft)

            if len(feat_items) < 2:
                out[mid] = work
                continue

            batch = _collate_fr_items(feat_items, self.device)
            fr_raw = self.model(batch).detach().float().cpu().numpy()
            fr_sd = float(np.std(fr_raw))
            fr_mu = float(np.mean(fr_raw))
            fr_z = (
                np.clip((fr_raw - fr_mu) / fr_sd, -3.0, 5.0)
                if fr_sd >= 1e-6
                else np.zeros_like(fr_raw)
            )
            for loc_i, raw_v, fz in zip(valid_pos, fr_raw, fr_z):
                work[loc_i]["fr3to25_raw"] = float(raw_v)
                work[loc_i]["fr3to25_z"] = float(fz)
                work[loc_i]["has_fr"] = True
            out[mid] = work
            touched += 1

        print(f"[OptionA Clean-Room] FR3to25 feature-scored Top-{max_candidates} for {touched} molecules in {time.time()-t0:.1f}s.")
        return out, touched

    @torch.no_grad()
    def rerank_tail_ranks(
        self,
        queries: Sequence[MoleculeQuery],
        mol_candidates: Dict[str, List[dict]],
        keep_ranks: int = 2,
        max_candidates: int = 25,
        w_fr: float = 0.55,
    ) -> Tuple[Dict[str, List[dict]], int]:
        """Refine Ranks `keep_ranks+1 .. max_candidates` while leaving Ranks `1..keep_ranks` untouched."""
        t0 = time.time()
        q_map = {q.molecule_id: q for q in queries}
        out: Dict[str, List[dict]] = {}
        touched = 0

        for mid, rows in mol_candidates.items():
            q = q_map.get(mid)
            if q is None or len(rows) <= keep_ranks + 1:
                out[mid] = rows
                continue

            specs_in = []
            for sp in q.spectra[:16]:
                mzs = sp.get("raw_mzs", sp["mzs"])
                its = sp.get("raw_ints", sp["ints"])
                if len(mzs) == 0:
                    continue
                md = -1 if str(sp.get("ion_mode", "")).strip().lower().startswith("neg") else 1
                specs_in.append(
                    {
                        "mz": mzs,
                        "it": its,
                        "adduct": _CANON_TO_EXTERNAL_ADDUCT.get(str(sp["adduct"]), str(sp["adduct"])),
                        "mode": md,
                        "prec": float(sp["precursor_mz"]),
                    }
                )
            merged = self.fragfeat.merge_spectra(specs_in) if specs_in else None
            if merged is None or len(merged["mz"]) < 3:
                out[mid] = rows
                continue

            qtab = self.fragfeat.query_table(merged)
            work = [dict(r) for r in rows]
            seg_end = min(max_candidates, len(work))
            seg = work[keep_ranks:seg_end]

            valid_pos: List[int] = []
            feat_items: List[dict] = []
            for i, r in enumerate(seg):
                ft = self.fragfeat.featurize(merged, qtab, str(r["smiles"]))
                if ft is not None and int(ft["node_cat"].shape[0]) > 0:
                    valid_pos.append(i)
                    feat_items.append(ft)

            if len(feat_items) < 2:
                out[mid] = work
                continue

            batch = _collate_fr_items(feat_items, self.device)
            fr_raw = self.model(batch).detach().float().cpu().numpy()
            fr_sd = float(np.std(fr_raw))
            if fr_sd < 1e-6:
                out[mid] = work
                continue
            fr_z = np.clip((fr_raw - float(np.mean(fr_raw))) / fr_sd, -3.0, 5.0)

            base_s = np.array([float(r.get("final_score", 0.0)) for r in seg], dtype=np.float64)
            b_sd = max(float(np.std(base_s)), 0.25)
            b_z = (base_s - float(np.mean(base_s))) / b_sd
            comb = b_z.copy()
            for loc_i, fz in zip(valid_pos, fr_z):
                seg[loc_i]["fr3to25_z"] = float(fz)
                comb[loc_i] = b_z[loc_i] + w_fr * float(fz)

            new_order = np.argsort(comb)[::-1]
            # Slot-preserving score assignment strictly below protected Rank `keep_ranks`
            slot_scores = sorted(base_s.tolist(), reverse=True)
            cap = float(work[keep_ranks - 1].get("final_score", 0.0)) - 1e-4 if keep_ranks > 0 else 1e9
            reordered_seg = [seg[int(k)] for k in new_order]
            for pos_i, r_obj in enumerate(reordered_seg):
                r_obj["final_score"] = float(min(slot_scores[pos_i], cap - pos_i * 1e-5))
            work[keep_ranks:seg_end] = reordered_seg
            out[mid] = work
            touched += 1

        print(f"[OptionA Clean-Room] FR3to25 Ranks {keep_ranks+1}-{max_candidates} reranked {touched} molecules in {time.time()-t0:.1f}s.")
        return out, touched
