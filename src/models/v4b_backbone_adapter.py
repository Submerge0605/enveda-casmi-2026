"""Clean-Room MIT Read-Only Runtime Adapter for Mounted `ahmedberatozer/casmi26-v4b-models` (Zero-NIST).

Zero third-party source code copied: dynamically discovers and invokes the mounted MIT-licensed
`casmi` + `fe_v4` packages (`ahmedberatozer/casmi26-v4b-models`) alongside the read-only
`v2_pool` candidate indices (`casmi26-attributed-v4g-reproduction-assets` or standalone `casmi26-v2-pool`),
building the cleaned `train.parquet` spectrum cache into a temporary working directory at runtime.

Unlocks:
- 5 specialized structural/spectral feature families (`derivation`, `frag2`, `analog_struct`,
  `model_views`, `fragnet`) + 94 backbone features (`lib`, `ap`, `fp_ll`, `frag`, `subformula`)
- 160-feature 4-booster LightGBM `ranker_v4b.pkl`
- Built-in 2-step biosynthetic derivative generation (`generate=True`) for novel Class-3 NPs!
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.class3.class3_agreement import is_chemically_unstable_class3
from src.cv.canonicalize import canonicalize_smiles_to_ik14
from src.data.candidate_pool import MoleculeQuery
from src.data.external_channels import ComplianceAuditRecord, locate_first_file

_CANON_TO_V4B_ADDUCT = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
    "[M+Hac-H]-": "[M+C2H4O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
}


def _find_dir_containing(root: Path, filename: str, name_hint: str = "") -> Optional[Path]:
    if not root.exists():
        return None
    hits = sorted(root.rglob(filename), key=lambda p: (len(str(p)), str(p)))
    if name_hint:
        hinted = [p for p in hits if name_hint.lower() in str(p).lower()]
        if hinted:
            return hinted[0].parent
    return hits[0].parent if hits else None


class V4BBackboneAdapter:
    """Read-only runtime adapter over mounted MIT `casmi26-v4b-models` (`V1FE` + `ranker_v4b.pkl`)."""

    def __init__(
        self,
        v1fe,
        ranker,
        v1_features: List[str],
        device: str,
        workdir: Path,
    ) -> None:
        self.v1fe = v1fe
        self.ranker = ranker
        self.v1_features = list(v1_features)
        self.device = device
        self.workdir = workdir

    @classmethod
    def from_input_root(
        cls,
        input_root: Path,
        train_parquet: Optional[Path],
        enable_generate: bool = True,
        workdir_root: Optional[Path] = None,
    ) -> Tuple[Optional["V4BBackboneAdapter"], Optional[ComplianceAuditRecord]]:
        if train_parquet is None or not Path(train_parquet).exists():
            return None, None

        ranker_p = locate_first_file(input_root, "ranker_v4b.pkl")
        pool_dir = _find_dir_containing(input_root, "pool_frag_mass.npy", name_hint="v2_pool")
        if pool_dir is None:
            pool_dir = _find_dir_containing(input_root, "pool_frag_mass.npy")
        if ranker_p is None or pool_dir is None:
            return None, None

        v4b_dir = ranker_p.parent
        code_dir = v4b_dir / "code"
        if not (code_dir / "casmi" / "engine.py").exists() or not (code_dir / "fe_v4" / "v1engine.py").exists():
            return None, ComplianceAuditRecord(
                channel="v4b_mit_backbone_160f",
                path=str(v4b_dir),
                loaded_rows=0,
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status="skipped:missing_code_tree",
            )

        fe_a = v4b_dir / "fe_A.pt"
        fe_b = v4b_dir / "fe_B.pt"
        fe_d = v4b_dir / "fe_D.pt"
        if not (fe_a.exists() and fe_b.exists() and fe_d.exists()):
            return None, ComplianceAuditRecord(
                channel="v4b_mit_backbone_160f",
                path=str(v4b_dir),
                loaded_rows=0,
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status="skipped:missing_fe_models",
            )

        req_pool_files = (
            "pool_meta.parquet",
            "pool_fp.npy",
            "fp_bits.npy",
            "pool_frag_off.npy",
            "pool_frag_mass.npy",
            "train_structs.parquet",
            "train_fp_sel.npy",
        )
        if not all((pool_dir / fn).exists() for fn in req_pool_files):
            return None, ComplianceAuditRecord(
                channel="v4b_mit_backbone_160f",
                path=str(pool_dir),
                loaded_rows=0,
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status="skipped:incomplete_v2_pool",
            )

        t0 = time.time()
        try:
            work_dir = Path(workdir_root) if workdir_root is not None else (Path(tempfile.gettempdir()) / "cleanroom_v4b_work")
            work_dir.mkdir(parents=True, exist_ok=True)
            for fn in req_pool_files:
                dst = work_dir / fn
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                try:
                    os.symlink(pool_dir / fn, dst)
                except OSError:
                    import shutil

                    shutil.copyfile(pool_dir / fn, dst)

            # Import mounted MIT `casmi` + `fe_v4` cleanly without copying any source files
            for p_add in (str(code_dir), str(code_dir / "fe_v4")):
                if p_add not in sys.path:
                    sys.path.insert(0, p_add)

            from casmi import build as casmi_build
            from casmi import fpnet as casmi_fpnet
            from casmi.engine import FEATURES as V1_FEATURES
            from casmi.engine import Engine, EngineCfg
            from casmi.library import Library
            from casmi.pool import Pool
            from casmi.ranker import RankerBag
            import v1engine as fe_v1engine

            if not (work_dir / "spec_meta.parquet").exists() or not (work_dir / "spec_mz.npy").exists():
                casmi_build.build_spec_cache(
                    train_parquet=str(train_parquet),
                    workdir=str(work_dir),
                    structs_parquet=str(work_dir / "train_structs.parquet"),
                )

            device = "cuda" if torch.cuda.is_available() else "cpu"
            pool = Pool(str(work_dir), load_frag=True, verbose=False)
            lib = Library(str(work_dir), verbose=False)
            train_fp = np.load(work_dir / "train_fp_sel.npy")

            # CRITICAL v18 FIX: Engine MUST use `fpnet_0.pt` (identical to fe_A.pt) so `fz` tree splits match ranker_v4b.pkl 1:1!
            fp0_p = v4b_dir / "fpnet_0.pt"
            main_ckpt = str(fp0_p) if fp0_p.exists() else str(fe_a)
            bank_main = casmi_fpnet.ModelBank([main_ckpt], device=device)

            cfg = EngineCfg(
                ppm_win=10.0,
                ppm_fallback=30.0,
                use_frag=True,
                use_subformula=True,
                generate=bool(enable_generate),
            )
            eng = Engine(lib, pool, train_fp, cfg, bank=bank_main, verbose=False)
            fams = ["derivation", "frag2", "analog_struct", "model_views", "fragnet"]
            v1fe = fe_v1engine.V1FE(eng, [str(fe_a), str(fe_b), str(fe_d)], fams, device=device)
            deriv_bad = -1
            if "derivation" in v1fe.mods and hasattr(v1fe.mods["derivation"], "self_test"):
                try:
                    deriv_bad = int(v1fe.mods["derivation"].self_test())
                except Exception:
                    deriv_bad = -2
            ranker = RankerBag.load(str(ranker_p))

            audit = ComplianceAuditRecord(
                channel="v4b_mit_backbone_160f",
                path=str(v4b_dir),
                loaded_rows=int(len(pool.mass)),
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status=f"approved_mit_v4b_fpnet0_gen{int(enable_generate)}_derivBad{deriv_bad}_{device}_{time.time()-t0:.1f}s",
            )
            return cls(v1fe, ranker, list(V1_FEATURES), device, work_dir), audit
        except Exception as exc:
            return None, ComplianceAuditRecord(
                channel="v4b_mit_backbone_160f",
                path=str(v4b_dir),
                loaded_rows=0,
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status=f"skipped:{exc}",
            )

    @staticmethod
    def _query_to_v4b_spectra(query: MoleculeQuery) -> List[dict]:
        specs: List[dict] = []
        for sp in query.spectra[:16]:
            raw_mzs = np.asarray(sp.get("raw_mzs", sp["mzs"]), dtype=np.float64)
            raw_ints = np.asarray(sp.get("raw_ints", sp["ints"]), dtype=np.float64)
            prec = float(sp["precursor_mz"])
            if len(raw_mzs) == 0:
                continue
            # v18 FIX: mirror casmi.build clean_peaks (drop > prec+2 Da, rel floor 0.1%, top-512, base-peak norm)
            valid = np.isfinite(raw_mzs) & np.isfinite(raw_ints) & (raw_mzs > 0.0) & (raw_ints > 0.0) & (raw_mzs <= prec + 2.0)
            if not np.any(valid):
                continue
            raw_mzs = raw_mzs[valid]
            raw_ints = raw_ints[valid]
            mx = float(np.max(raw_ints))
            if mx <= 1e-12:
                continue
            raw_ints = raw_ints / mx
            keep = raw_ints >= 0.001
            if np.any(keep):
                raw_mzs = raw_mzs[keep]
                raw_ints = raw_ints[keep]
            if len(raw_mzs) > 512:
                top_i = np.argpartition(raw_ints, -512)[-512:]
                raw_mzs = raw_mzs[top_i]
                raw_ints = raw_ints[top_i]
            ord_m = np.argsort(raw_mzs)
            raw_mzs = raw_mzs[ord_m]
            raw_ints = raw_ints[ord_m]
            mode_val = -1 if str(sp.get("ion_mode", "")).strip().lower().startswith("neg") else 1
            raw_add = str(sp.get("adduct", "[M+H]+" if mode_val > 0 else "[M-H]-"))
            add_v4b = _CANON_TO_V4B_ADDUCT.get(raw_add, raw_add)
            ce_raw = sp.get("ce_ev")
            if isinstance(ce_raw, (list, tuple, np.ndarray)) and len(ce_raw) > 0:
                ce_vals = [float(x) for x in ce_raw if np.isfinite(float(x))]
                ce_mean = float(np.mean(ce_vals)) if ce_vals else float("nan")
                ce_n = len(ce_vals)
            elif ce_raw is not None and np.isfinite(float(ce_raw)):
                ce_mean = float(ce_raw)
                ce_n = 1
            else:
                ce_mean = float("nan")
                ce_n = 0
            specs.append(
                {
                    "mz": raw_mzs,
                    "it": raw_ints,
                    "mode": mode_val,
                    "adduct": add_v4b,
                    "prec": float(sp["precursor_mz"]),
                    "ce": ce_mean,
                    "ce_n": max(1, ce_n),
                }
            )
        return specs

    def score_queries(
        self,
        queries: Sequence[MoleculeQuery],
        top_k: int = 80,
        time_budget_s: float = 3600.0,
    ) -> Tuple[Dict[str, List[dict]], Dict[str, int]]:
        """Run V1FE + ranker_v4b.pkl over queries and return standardized Top-K candidates per molecule."""
        t0 = time.time()
        out: Dict[str, List[dict]] = {}
        stats = {"mols_scored": 0, "mols_failed": 0, "total_cands": 0, "gen_cands": 0, "gen_unstable_filtered": 0}
        rb_feats = list(self.ranker.features)
        logged_feat_check = False

        for qi, q in enumerate(queries):
            if (time.time() - t0) >= time_budget_s:
                break
            specs = self._query_to_v4b_spectra(q)
            target = float(q.consensus_neutral_mass)
            if not specs or not np.isfinite(target) or target <= 30.0:
                continue
            try:
                C, X, F, f_names, info = self.v1fe.run(specs, target)
                n_c = int(len(C.pid))
                if n_c == 0:
                    continue
                col_map: Dict[str, np.ndarray] = {}
                for i, fn in enumerate(self.v1_features):
                    col_map[fn] = X[:, i]
                for i, fn in enumerate(f_names):
                    col_map[fn] = F[:, i]
                if not logged_feat_check:
                    missing_f = [fn for fn in rb_feats if fn not in col_map]
                    print(
                        f"[V4B Adapter] Verified feature alignment: {len(rb_feats) - len(missing_f)}/{len(rb_feats)} "
                        f"present, missing={missing_f[:10]}"
                    )
                    logged_feat_check = True
                zeros = np.zeros(n_c, dtype=np.float32)
                X_pred = np.column_stack([col_map.get(fn, zeros) for fn in rb_feats]).astype(np.float32)
                preds = np.asarray(self.ranker.predict(X_pred), dtype=np.float64)
                sd = float(np.std(preds))
                mu = float(np.mean(preds))
                z_arr = np.clip((preds - mu) / sd, -4.0, 6.0) if sd > 1e-6 else np.zeros(n_c, dtype=np.float64)

                order = np.argsort(-preds, kind="mergesort")
                rows: List[dict] = []
                seen_ik = set()
                fp_ll_col = col_map.get("fp_ll", zeros)
                fr_int_col = col_map.get("fr_int", zeros)
                sf_int_col = col_map.get("sf_int", zeros)
                fz_ent_col = col_map.get("fz_grp_ent", zeros)
                v4b_lib_max = float(info.get("lib_max", 0.0)) if isinstance(info, dict) else 0.0

                for idx in order:
                    smi = str(C.smiles[int(idx)] or "").strip()
                    if not smi:
                        continue
                    ik = canonicalize_smiles_to_ik14(smi)
                    raw_k = str(C.key[int(idx)] or "")[:14]
                    if not ik or ik in seen_ik:
                        continue
                    seen_ik.add(ik)
                    c_mass = float(C.mass[int(idx)])
                    ppm_err = (target - c_mass) / max(c_mass, 1.0) * 1e6
                    is_gen = bool(float(C.is_gen[int(idx)]) > 0.5)
                    if is_gen:
                        if is_chemically_unstable_class3(smi):
                            stats["gen_unstable_filtered"] += 1
                            continue
                        stats["gen_cands"] += 1
                    rows.append(
                        {
                            "molecule_id": q.molecule_id,
                            "metric_ik14": ik,
                            "raw_ik14": raw_k,
                            "smiles": smi,
                            "formula": str(C.formula[int(idx)] or ""),
                            "exact_mass": c_mass,
                            "ppm_err": float(ppm_err),
                            "v4b_raw": float(preds[int(idx)]),
                            "v4b_z": float(z_arr[int(idx)]),
                            "v4b_rank": len(rows) + 1,
                            "v4b_lib_max": v4b_lib_max,
                            "is_v4b_gen": is_gen,
                            "v4b_fp_ll": float(fp_ll_col[int(idx)]),
                            "v4b_fr_int": float(fr_int_col[int(idx)]),
                            "v4b_sf_int": float(sf_int_col[int(idx)]),
                            "v4b_fz_grp_ent": float(fz_ent_col[int(idx)]),
                            "source": "v4b_gen_class3" if is_gen else "v4b_pool",
                        }
                    )
                    if len(rows) >= top_k:
                        break
                if rows:
                    out[q.molecule_id] = rows
                    stats["mols_scored"] += 1
                    stats["total_cands"] += len(rows)
            except Exception as exc_q:
                stats["mols_failed"] += 1
                if stats["mols_failed"] <= 5:
                    print(f"[V4B Adapter] query {q.molecule_id} warning: {exc_q}")
            if (qi + 1) % 100 == 0 or (qi + 1) == len(queries):
                print(
                    f"[OptionA Clean-Room] V4B MIT Backbone scored {stats['mols_scored']}/{qi+1} queries "
                    f"(cands={stats['total_cands']:,}, class3_gen={stats['gen_cands']:,}, {time.time()-t0:.1f}s)"
                )
        return out, stats
