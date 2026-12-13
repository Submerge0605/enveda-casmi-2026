"""Clean-Room MIT Subprocess Orchestrator for MassSpecGym ICEBERG 2.1 & GLACIER Isomer Reranking.

Dynamically binds at Kaggle runtime to read-only mounted open datasets (zero code copying,
strictly MIT-licensed MassSpecGym open-source checkpoints, ZERO NIST data):
- `ahmedberatozer/casmi26-iceberg` (ICEBERG 2.1 `msg_all`, Coley Group ms-pred MIT)
- `ahmedberatozer/casmi26-glacier` (GLACIER `glacier.JointModel`, Coley Group ms-pred MIT)

Runs both forward fragmentation DAG verifiers in isolated subprocesses (preserving main-process
RDKit 2026.03.3) and applies clean-room slot-preserving same-formula isomer z-fusion with
hard exact-match leader protection.
"""

from __future__ import annotations

import gc
import importlib.util
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.data.external_channels import ComplianceAuditRecord, locate_first_file
from src.models.formula_overlay import is_exact_rank1_locked


def _ensure_formula(row: dict) -> str:
    f = str(row.get("formula", "") or "").strip()
    if f:
        return f
    smi = str(row.get("smiles", "") or "").strip()
    if not smi:
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    f = rdMolDescriptors.CalcMolFormula(mol)
    row["formula"] = f
    return f


def _z_std_group(vals: np.ndarray, valid_mask: np.ndarray, lo: float = -3.0, hi: float = 6.0) -> np.ndarray:
    out = np.zeros(len(vals), dtype=np.float64)
    if int(valid_mask.sum()) < 2:
        return out
    sub = vals[valid_mask]
    sd = float(np.std(sub))
    if sd < 1e-8:
        return out
    mu = float(np.mean(sub))
    out[valid_mask] = np.clip((sub - mu) / sd, lo, hi)
    return out


def rerank_same_formula_isomers_cleanroom(
    mol_candidates: Dict[str, List[dict]],
    ice_scores: Dict[str, Dict[str, Optional[float]]],
    gl_scores: Dict[str, Dict[str, Optional[float]]],
    lam_ice: float = 0.55,
    lam_gl: float = 0.55,
    top_n: int = 40,
    exact_lock_cos: float = 0.85,
    exact_lock_peaks: int = 8,
) -> Tuple[Dict[str, List[dict]], Dict[str, int]]:
    """Apply clean-room slot-preserving same-formula z-fusion with exact-match leader protection."""
    out: Dict[str, List[dict]] = {}
    stats = {"molecules_touched": 0, "rank1_changed": 0, "groups_reranked": 0, "exact_locked": 0}

    for mid, rows in mol_candidates.items():
        if not rows:
            out[mid] = []
            continue
        ice_m = ice_scores.get(mid) or {}
        gl_m = gl_scores.get(mid) or {}
        if not ice_m and not gl_m:
            out[mid] = rows
            continue

        work = [dict(r) for r in rows]
        cut = min(top_n, len(work))
        r1_before = work[0].get("metric_ik14", work[0].get("smiles", ""))

        # Gap-guarded high-precision exact lock + Guard-the-Leader (Keep-1) protection
        lock_r1 = bool(work[0].get("leader_locked", False)) or is_exact_rank1_locked(
            work, lock_cos=exact_lock_cos, lock_peaks=exact_lock_peaks, min_gap=0.08
        )
        if lock_r1:
            stats["exact_locked"] += 1

        # Group indices inside Top-N by molecular formula
        by_form: Dict[str, List[int]] = defaultdict(list)
        for i in range(cut):
            smi = str(work[i].get("smiles", ""))
            iv = ice_m.get(smi)
            gv = gl_m.get(smi)
            if iv is not None and np.isfinite(iv):
                work[i]["ice_score"] = float(iv)
                work[i]["has_ice"] = True
            if gv is not None and np.isfinite(gv):
                work[i]["gl_score"] = float(gv)
                work[i]["has_gl"] = True
            if lock_r1 and i == 0:
                continue
            form = _ensure_formula(work[i])
            if form:
                by_form[form].append(i)

        mol_touched = False
        for form, idxs in by_form.items():
            if len(idxs) < 2:
                continue
            base_s = np.array([float(work[i].get("final_score", 0.0)) for i in idxs], dtype=np.float64)
            ice_arr = np.array(
                [float(work[i]["ice_score"]) if work[i].get("has_ice", False) else np.nan for i in idxs],
                dtype=np.float64,
            )
            gl_arr = np.array(
                [float(work[i]["gl_score"]) if work[i].get("has_gl", False) else np.nan for i in idxs],
                dtype=np.float64,
            )
            ice_ok = np.isfinite(ice_arr)
            gl_ok = np.isfinite(gl_arr)
            if int(ice_ok.sum()) < 2 and int(gl_ok.sum()) < 2:
                continue

            z_base = _z_std_group(base_s, np.ones(len(idxs), dtype=bool), lo=-3.0, hi=6.0)
            z_ice = _z_std_group(ice_arr, ice_ok, lo=-3.0, hi=6.0)
            z_gl = _z_std_group(gl_arr, gl_ok, lo=-3.0, hi=6.0)

            comb = z_base + (lam_ice * z_ice if int(ice_ok.sum()) >= 2 else 0.0) + (
                lam_gl * z_gl if int(gl_ok.sum()) >= 2 else 0.0
            )
            new_local_order = np.argsort(comb)[::-1]

            # Slot-preserving placement: keep the exact score slots of this formula group
            # so cross-formula global ordering and margins stay cleanly calibrated!
            slot_scores = sorted(base_s.tolist(), reverse=True)
            reordered_rows = [work[idxs[int(k)]] for k in new_local_order]
            for pos_in_grp, (slot_idx, r_obj) in enumerate(zip(idxs, reordered_rows)):
                r_obj["final_score"] = float(slot_scores[pos_in_grp])
                work[slot_idx] = r_obj
            stats["groups_reranked"] += 1
            mol_touched = True

        if mol_touched:
            stats["molecules_touched"] += 1
            r1_after = work[0].get("metric_ik14", work[0].get("smiles", ""))
            if r1_after != r1_before:
                stats["rank1_changed"] += 1
        out[mid] = work

    return out, stats


def _prepare_py313_compat_site(ice_pkg: Path, site_dir: Path) -> Tuple[str, ...]:
    """On Python >= 3.13, install only pure-Python wheels and pass `--any-rdkit` so cp312 rdkit wheel does not abort."""
    if sys.version_info < (3, 13):
        return ()
    wheels_dir = ice_pkg / "wheels"
    if not wheels_dir.exists():
        return ("--any-rdkit",)
    all_src = sorted(list(wheels_dir.glob("*.whl.ice")) + list(wheels_dir.glob("*.whl")))
    mark = site_dir / ".ice_site_ok"
    want = "\n".join(p.name for p in all_src)
    if mark.exists() and mark.read_text(encoding="utf-8") == want:
        return ("--any-rdkit",)

    site_dir.mkdir(parents=True, exist_ok=True)
    tmp_w = site_dir / ".wheels_py313"
    tmp_w.mkdir(parents=True, exist_ok=True)
    compat_whls: List[str] = []
    for p in all_src:
        base_name = p.name[:-4] if p.name.endswith(".ice") else p.name
        # Skip incompatible cp312 binary rdkit wheel on Python 3.13 (use main env's rdkit 2026.03.3 with --any-rdkit)
        if "cp312" in base_name and "none-any" not in base_name:
            continue
        dst = tmp_w / base_name
        shutil.copyfile(p, dst)
        compat_whls.append(str(dst))
    if compat_whls:
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-index",
            "--no-deps",
            "--no-compile",
            "--disable-pip-version-check",
            "--upgrade",
            "--target",
            str(site_dir),
        ] + compat_whls
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0:
            print(f"[OptionA Clean-Room] py3.13 compat wheel install warning: {r.stdout[-500:]}")
            shutil.rmtree(tmp_w, ignore_errors=True)
            return ("--any-rdkit",)
    shutil.rmtree(tmp_w, ignore_errors=True)
    mark.write_text(want, encoding="utf-8")
    return ("--any-rdkit",)


def augment_items_as355_inplace(
    items: List[dict],
    test_df: pd.DataFrame,
    fallback_adducts: Tuple[str, ...] = ("[M+NH4]+", "[M-H2O+H]+", "[M+H-H2O]+"),
) -> int:
    """In-place AS355 multi-adduct fallback for positive molecules lacking [M+H]+/[M+Na]+ spectra.

    CRITICAL SAFETY INVARIANT: ONLY fills `it['spectra']` for items whose `spectra` list is
    currently EMPTY (`len(it['spectra']) == 0`), NEVER duplicating `mid` or overwriting already-covered
    `[M+H]+`/`[M+Na]+` molecules!
    """
    if not items or test_df is None or len(test_df) == 0 or "molecule_id" not in test_df.columns:
        return 0
    empty_by_mid: Dict[str, dict] = {}
    for it in items:
        if isinstance(it, dict) and not it.get("spectra"):
            mid_k = str(it.get("mid", ""))
            if mid_k:
                empty_by_mid[mid_k] = it
    if not empty_by_mid:
        return 0

    fb_set = set(fallback_adducts)
    added_mols = 0
    by_mid_rows: Dict[str, List] = defaultdict(list)
    for r in test_df.itertuples(index=False):
        mid_s = str(getattr(r, "molecule_id", ""))
        if mid_s not in empty_by_mid:
            continue
        mode_s = str(getattr(r, "ionization_mode", "") or "").strip().lower()
        add_s = str(getattr(r, "adduct", "") or "").strip()
        if mode_s.startswith("pos") and add_s in fb_set:
            by_mid_rows[mid_s].append(r)

    for mid_s, rows in by_mid_rows.items():
        specs: List[dict] = []
        for r in rows:
            try:
                mzs = [float(x) for x in getattr(r, "ms2_mzs", [])]
                its = [float(x) for x in getattr(r, "ms2_normalized_intensities", [])]
                if not mzs or len(mzs) != len(its):
                    continue
                ce_raw = getattr(r, "collision_energy_ev", None)
                ce_list = [float(x) for x in ce_raw] if isinstance(ce_raw, (list, tuple, np.ndarray)) else None
                specs.append(
                    {
                        "mz": mzs,
                        "it": its,
                        "prec": float(getattr(r, "precursor_mz", 0.0)),
                        "adduct": "[M+H]+",
                        "mode": "positive",
                        "instrument": str(getattr(r, "instrument_type", "QTOF") or "QTOF"),
                        "ce_ev": ce_list,
                        "ce_orig": None,
                        "ce_units": None,
                    }
                )
            except Exception:
                continue
        if specs:
            empty_by_mid[mid_s]["spectra"] = specs
            added_mols += 1
    return added_mols


def run_iceberg_glacier_post_rerank(
    input_root: Path,
    test_df: pd.DataFrame,
    mol_candidates: Dict[str, List[dict]],
    top_n: int = 40,
    ice_budget_s: int = 1500,
    gl_budget_s: int = 1500,
    lam_ice: float = 0.45,
    lam_gl: float = 0.45,
    exact_lock_cos: float = 0.94,
    exact_lock_peaks: int = 10,
    enable_as355: bool = False,
    workdir_root: Path = Path("/tmp/cleanroom_ig"),
) -> Tuple[Dict[str, List[dict]], List[ComplianceAuditRecord]]:
    """Run optional isolated ICEBERG 2.1 + GLACIER post-ranker isomer verification on GPU."""
    audits: List[ComplianceAuditRecord] = []
    if not torch.cuda.is_available():
        return mol_candidates, audits

    ice_runner = locate_first_file(input_root, "ice_runner.py")
    gl_runner = locate_first_file(input_root, "gl_runner.py")
    if ice_runner is None and gl_runner is None:
        return mol_candidates, audits

    ice_pkg = ice_runner.parent if ice_runner is not None else None
    gl_pkg = gl_runner.parent if gl_runner is not None else None
    site_dir = workdir_root / "ice_site"
    workdir_root.mkdir(parents=True, exist_ok=True)
    extra_runner_args = _prepare_py313_compat_site(ice_pkg, site_dir) if ice_pkg is not None else ()

    # Free main-process GPU memory before spawning isolated subprocesses
    gc.collect()
    torch.cuda.empty_cache()

    ice_scores: Dict[str, Dict[str, Optional[float]]] = {}
    gl_scores: Dict[str, Dict[str, Optional[float]]] = {}
    items = None

    if ice_pkg is not None and (ice_pkg / "fuse.py").exists():
        t_i = time.time()
        try:
            spec = importlib.util.spec_from_file_location("casmi26_ice_fuse_ro", str(ice_pkg / "fuse.py"))
            if spec is None or spec.loader is None:
                raise RuntimeError("failed to import ice fuse.py")
            ice_fuse = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ice_fuse)

            cands_for_ice: Dict[str, List[str]] = {}
            for mid, rows in mol_candidates.items():
                if not rows:
                    continue
                head = rows[:top_n]
                smis = [str(r["smiles"]) for r in head]
                forms = [_ensure_formula(r) for r in head]
                cands_for_ice[mid] = ice_fuse.ice_candidates(smis, forms, top_n=top_n)

            items = ice_fuse.build_ice_input(test_df, cands_for_ice)
            if enable_as355 and isinstance(items, list):
                n_as355 = augment_items_as355_inplace(items, test_df)
                if n_as355 > 0:
                    print(f"[OptionA Clean-Room] AS355 in-place fallback covered +{n_as355} positive [M+NH4]+/[M-H2O+H]+ molecules.")
            ice_scores = ice_fuse.run_ice(
                str(ice_pkg),
                items,
                workdir=str(workdir_root / "ice_work"),
                device="cuda",
                budget_s=int(ice_budget_s),
                site=str(site_dir),
                extra_args=extra_runner_args,
            )
            n_scored = sum(sum(1 for v in d.values() if v is not None) for d in ice_scores.values())
            audits.append(
                ComplianceAuditRecord(
                    channel="iceberg21_massspecgym_mit",
                    path=str(ice_pkg),
                    loaded_rows=n_scored,
                    excluded_nist_rows=0,
                    excluded_other_rows=0,
                    status=f"approved_mit_msg_all_zero_nist_top{top_n}_{time.time()-t_i:.1f}s",
                )
            )
        except Exception as exc:
            audits.append(
                ComplianceAuditRecord(
                    channel="iceberg21_massspecgym_mit",
                    path=str(ice_pkg),
                    loaded_rows=0,
                    excluded_nist_rows=0,
                    excluded_other_rows=0,
                    status=f"skipped:{exc}",
                )
            )
            ice_scores = {}

    if gl_pkg is not None and (gl_pkg / "gl_fuse.py").exists() and items is not None:
        t_g = time.time()
        try:
            spec_g = importlib.util.spec_from_file_location("casmi26_gl_fuse_ro", str(gl_pkg / "gl_fuse.py"))
            if spec_g is None or spec_g.loader is None:
                raise RuntimeError("failed to import gl_fuse.py")
            gl_fuse = importlib.util.module_from_spec(spec_g)
            spec_g.loader.exec_module(gl_fuse)

            wheels_dir = str(ice_pkg / "wheels") if (ice_pkg is not None and (ice_pkg / "wheels").exists()) else None
            gl_scores = gl_fuse.run_gl(
                str(gl_pkg),
                items,
                workdir=str(workdir_root / "gl_work"),
                device="cuda",
                budget_s=int(gl_budget_s),
                site=str(site_dir),
                wheels=wheels_dir,
                extra_args=extra_runner_args,
            )
            n_scored_g = sum(sum(1 for v in d.values() if v is not None) for d in gl_scores.values())
            audits.append(
                ComplianceAuditRecord(
                    channel="glacier_massspecgym_mit",
                    path=str(gl_pkg),
                    loaded_rows=n_scored_g,
                    excluded_nist_rows=0,
                    excluded_other_rows=0,
                    status=f"approved_mit_msg_zero_nist_top{top_n}_{time.time()-t_g:.1f}s",
                )
            )
        except Exception as exc:
            audits.append(
                ComplianceAuditRecord(
                    channel="glacier_massspecgym_mit",
                    path=str(gl_pkg),
                    loaded_rows=0,
                    excluded_nist_rows=0,
                    excluded_other_rows=0,
                    status=f"skipped:{exc}",
                )
            )
            gl_scores = {}

    if not ice_scores and not gl_scores:
        return mol_candidates, audits

    reranked, stats = rerank_same_formula_isomers_cleanroom(
        mol_candidates,
        ice_scores=ice_scores,
        gl_scores=gl_scores,
        lam_ice=lam_ice,
        lam_gl=lam_gl,
        top_n=top_n,
        exact_lock_cos=exact_lock_cos,
        exact_lock_peaks=exact_lock_peaks,
    )
    print(
        f"[OptionA Clean-Room] ICEBERG+GLACIER isomer rerank: "
        f"touched={stats['molecules_touched']}, groups={stats['groups_reranked']}, "
        f"rank1_changed={stats['rank1_changed']}, exact_locked={stats['exact_locked']}"
    )
    return reranked, audits
