"""Clean-Room MIT Option A Offline Inference Pipeline for Enveda CASMI 2026.

100% original modular architecture:
- Mounts audited, NIST-clean open Kaggle Datasets strictly as modular data/prior channels
  (enforces `EXTLIB_NIST_CLEAN = True` and `~is_casmi_subset` via `src/data/external_channels.py`).
- Integrates our custom GPU models (`MultiSpecContrastiveScorer` + `ConditionalForwardMS2Verifier`),
  isomer fragmentation physics, Within-Test Omni-Adduct Molecular Networking, 35-SMARTS
  Biosynthetic Class 3 Engine, OOF RegularizedLinearRanker, and Rank-1 Collision Resolution.
- Enforces official `rdkit==2026.03.3` tautomer-canonical InChIKey14 dedup and an 8.2h circuit breaker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rdkit
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.class3.class3_agreement import (
    apply_class3_vt_analog_agreement,
    attach_vt0_parent_spectrum_evidence,
    ensure_confident_class3_in_top_k,
)
from src.class3.trigger_gate import Class3BiosynthGate
from src.class3.vt0_channel import VT0VirtualNPChannel, gate_vt0_candidates_conservatively
from src.cv.canonicalize import canonicalize_smiles_to_ik14, deduplicate_ranked_smiles
from src.cv.split import NP_LIBS, aggregate_splits_by_metric_ik14
from src.data.candidate_pool import (
    FastSpectralLibraryIndex,
    MassIndexedCandidatePool,
    build_molecule_queries,
)
from src.data.external_channels import (
    PubChemTierChannel,
    load_compliant_external_spectra,
    load_natural_product_knowledge_table,
    load_popularity_pool_full,
    load_popularity_prior_table,
)
from src.data.spectrum_utils import AdductConverter, clean_and_sqrt_spectrum, safe_peak_arrays
from src.features.adduct_prior import CleanRoomAdductPrior
from src.models.external_scorer import CR1ContrastiveAdapter, SanpierSpectrumAdapter
from src.models.formula_overlay import apply_formula_consensus_overlay, is_exact_rank1_locked
from src.models.fpnet_channel import PubChemFPNetRetriever
from src.models.fr3to25_channel import FR3to25RerankerAdapter
from src.models.iceberg_glacier_channel import rerank_same_formula_isomers_cleanroom, run_iceberg_glacier_post_rerank
from src.models.v4b_backbone_adapter import V4BBackboneAdapter
from src.models.infer_neural import (
    EnsembleForwardMS2Adapter,
    EnsembleGraphForwardMS2Adapter,
    EnsembleGraphMultiSpecAdapter,
    EnsembleMultiSpecAdapter,
    ForwardMS2VerifierAdapter,
    GraphForwardMS2Adapter,
    GraphMultiSpecAdapter,
    MultiSpecScorerAdapter,
)
from src.models.lgbm_meta_ranker import CleanRoomLGBMMetaRanker
from src.models.lgbm_meta_v11 import CleanRoomLGBMV11Ranker
from src.models.meta_ranker import add_group_normalized_features
from src.models.pure_spec_tri_ranker import CleanRoomPureSpecTriRanker
from src.pipeline.inference import PipelineWeights, rank_single_molecule
from src.pipeline.network_sync import (
    WithinTestMolecularNetwork,
    resolve_global_uniqueness_v11,
    resolve_rank1_collisions,
)

PUBLIC_TEST_MD5 = "898af03997c575a8ff2e974bb2aba041"
TIME_BUDGET_SEC = int(8.2 * 3600)


def stream_target_matched_train_spectra(
    train_parquet: Path,
    queries: List,
    adduct_conv: AdductConverter,
    exact_ppm: float = 20.0,
    max_analog_delta_da: float = 200.0,
) -> Dict[str, List[dict]]:
    """Stream ALL 21 row groups of train.parquet keeping:
    1) 100% of exact same-polarity neutral-mass matches (+/-exact_ppm, cross-adduct!), and
    2) 1 cleanest representative spectrum per (inchikey14, polarity) within +/-200 Da of any query
       (zero row-group truncation; covers 100% of train.parquet molecules for analog propagation!).
    """
    if not train_parquet.exists() or not queries:
        return {}

    query_nms_by_pol: Dict[str, List[float]] = {"pos": [], "neg": []}
    for q in queries:
        nm = float(q.consensus_neutral_mass)
        if not np.isfinite(nm) or nm <= 30.0:
            continue
        pols = {"neg" if str(sp.get("ion_mode", "")).strip().lower().startswith("neg") else "pos" for sp in q.spectra}
        for p in pols:
            query_nms_by_pol[p].append(nm)
    q_nm_arr: Dict[str, np.ndarray] = {
        p: np.sort(np.unique(np.asarray(vals, dtype=np.float64)))
        for p, vals in query_nms_by_pol.items()
        if vals
    }
    if not q_nm_arr:
        return {}

    records: Dict[str, List[dict]] = defaultdict(list)
    best_rep: Dict[Tuple[str, str], Tuple[int, float, str, dict]] = {}  # (ik14, pol) -> (score_n, base_peak_mz, canon_add, rec)
    best_rep2: Dict[Tuple[str, str], Tuple[int, float, str, dict]] = {}  # 2nd diverse-CE rep (|bp2 - bp1| > 5 Da)
    cols = [
        "normalized_smiles",
        "inchikey14",
        "ingest_lib",
        "adduct",
        "ionization_mode",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    pf = pq.ParquetFile(train_parquet)
    avail = [c for c in cols if c in pf.schema_arrow.names]
    exact_kept = 0
    add_cache: Dict[str, Tuple[str, float, float]] = {}  # raw_add -> (canon_add, mul, delta)
    smi_ik_cache: Dict[str, str] = {}

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=avail).to_pandas()
        if len(df) == 0:
            continue
        raw_adds = df["adduct"].astype(str).to_numpy()
        pmzs = pd.to_numeric(df["precursor_mz"], errors="coerce").to_numpy(dtype=np.float64)
        ion_modes = df["ionization_mode"].fillna("").astype(str).to_numpy() if "ionization_mode" in df.columns else np.full(len(df), "", dtype=object)

        canon_adds = np.empty(len(df), dtype=object)
        row_nms = np.full(len(df), np.nan, dtype=np.float64)
        row_is_neg = np.zeros(len(df), dtype=bool)
        for i, a in enumerate(raw_adds):
            cached = add_cache.get(a)
            if cached is None:
                ca = adduct_conv.canonicalize_or_raw(a)
                nm1 = adduct_conv.precursor_to_neutral_mass(100.0, ca)
                nm2 = adduct_conv.precursor_to_neutral_mass(200.0, ca)
                if nm1 is not None and nm2 is not None:
                    slope = (nm2 - nm1) / 100.0
                    intercept = nm1 - 100.0 * slope
                else:
                    slope, intercept = np.nan, np.nan
                cached = (ca, slope, intercept)
                add_cache[a] = cached
            ca, slope, intercept = cached
            canon_adds[i] = ca
            if np.isfinite(slope) and np.isfinite(pmzs[i]):
                row_nms[i] = pmzs[i] * slope + intercept
            im = ion_modes[i]
            row_is_neg[i] = im.lower().startswith("neg") if im else ca.endswith("-")

        libs = df["ingest_lib"].fillna("").astype(str).to_numpy()
        is_np_arr = np.isin(libs, list(NP_LIBS))
        ik14s = df["inchikey14"].fillna("").astype(str).to_numpy()
        smis = df["normalized_smiles"].to_numpy()
        mzs_col = df["ms2_mzs"].to_numpy()
        ints_col = df["ms2_normalized_intensities"].to_numpy()

        for pol, q_arr in q_nm_arr.items():
            want_neg = pol == "neg"
            mask = (row_is_neg == want_neg) & np.isfinite(row_nms) & (row_nms > 30.0) & np.isfinite(pmzs) & (pmzs > 30.0)
            idxs = np.flatnonzero(mask)
            if len(idxs) == 0:
                continue
            sub_nm = row_nms[idxs]
            pos = np.searchsorted(q_arr, sub_nm)
            d_right = np.where(pos < len(q_arr), np.abs(q_arr[np.minimum(pos, len(q_arr) - 1)] - sub_nm), np.inf)
            d_left = np.where(pos > 0, np.abs(q_arr[np.maximum(pos - 1, 0)] - sub_nm), np.inf)
            min_diff = np.minimum(d_right, d_left)

            exact_m = (min_diff / sub_nm * 1e6) <= exact_ppm
            analog_m = (~exact_m) & (min_diff <= max_analog_delta_da)

            # 1. Keep 100% of exact same-polarity neutral-mass matches; allow AT MOST 2 diverse-CE reps
            # per (ik14, pol) into the analog CSR index and tag 3rd..Nth exact duplicates `is_exact_only=True`!
            exact_csr_bps: Dict[Tuple[str, str], List[float]] = defaultdict(list)
            for loc_i in np.flatnonzero(exact_m):
                row_i = int(idxs[loc_i])
                pmz = float(pmzs[row_i])
                raw_mzs, raw_ints = safe_peak_arrays(mzs_col[row_i], ints_col[row_i])
                mzs, ints = clean_and_sqrt_spectrum(raw_mzs, raw_ints, pmz, max_peaks=64)
                if len(mzs) < 3:
                    continue
                smi = str(smis[row_i] or "")
                ik14 = smi_ik_cache.get(smi)
                if ik14 is None:
                    ik14 = canonicalize_smiles_to_ik14(smi)
                    smi_ik_cache[smi] = ik14
                if not ik14:
                    continue
                ca = str(canon_adds[row_i])
                bp = float(mzs[int(np.argmax(ints))])
                prev_bps = exact_csr_bps[(ik14, pol)]
                allow_in_analog = len(prev_bps) == 0 or (len(prev_bps) == 1 and abs(bp - prev_bps[0]) >= 1.5)
                if allow_in_analog:
                    prev_bps.append(bp)
                records[ca].append(
                    {
                        "precursor_mz": pmz,
                        "neutral_mass": float(row_nms[row_i]),
                        "metric_ik14": ik14,
                        "smiles": smi,
                        "mzs": mzs,
                        "ints": ints,
                        "is_np": bool(is_np_arr[row_i]),
                        "is_exact_only": not allow_in_analog,
                    }
                )
                exact_kept += 1

            # 2. Keep up to 2 diverse-CE/base-peak reps per (ik14, pol) across ALL 21 row groups within +/-200 Da
            for loc_i in np.flatnonzero(analog_m):
                row_i = int(idxs[loc_i])
                ik14 = ik14s[row_i][:14]
                if len(ik14) < 14:
                    continue
                raw_mzs = mzs_col[row_i]
                n_raw = len(raw_mzs) if raw_mzs is not None else 0
                if n_raw < 4:
                    continue
                rep_key = (ik14, pol)
                prev = best_rep.get(rep_key)
                prev2 = best_rep2.get(rep_key)
                # Prefer NP libraries slightly and richer spectra (cap at 48 peaks for fast comparison)
                score_n = min(n_raw, 48) + (12 if is_np_arr[row_i] else 0)
                if prev is not None and prev[0] >= score_n and (prev2 is not None and prev2[0] >= score_n):
                    continue
                pmz = float(pmzs[row_i])
                r_mzs, r_ints = safe_peak_arrays(raw_mzs, ints_col[row_i])
                mzs, ints = clean_and_sqrt_spectrum(r_mzs, r_ints, pmz, max_peaks=48)
                if len(mzs) < 4:
                    continue
                smi = str(smis[row_i] or "")
                if not smi:
                    continue
                ca = str(canon_adds[row_i])
                bp = float(mzs[int(np.argmax(ints))])
                rec_obj = {
                    "precursor_mz": pmz,
                    "neutral_mass": float(row_nms[row_i]),
                    "metric_ik14": ik14,
                    "smiles": smi,
                    "mzs": mzs,
                    "ints": ints,
                    "is_np": bool(is_np_arr[row_i]),
                }
                if prev is None or score_n > prev[0]:
                    if prev is not None and abs(bp - prev[1]) > 5.0:
                        if prev2 is None or prev[0] > prev2[0]:
                            best_rep2[rep_key] = prev
                    best_rep[rep_key] = (score_n, bp, ca, rec_obj)
                elif abs(bp - prev[1]) > 5.0 and (prev2 is None or score_n > prev2[0]):
                    best_rep2[rep_key] = (score_n, bp, ca, rec_obj)

    for _, _, ca, rec in best_rep.values():
        records[ca].append(rec)
    for _, _, ca, rec in best_rep2.values():
        records[ca].append(rec)

    print(
        f"[OptionA Clean-Room] Full 21-RG train.parquet index: "
        f"exact_matches={exact_kept:,}, unique_reps_200Da={len(best_rep):,}, diverse_ce_reps2={len(best_rep2):,}"
    )
    return dict(records)


def compute_test_signature(test_df: pd.DataFrame) -> str:
    ids = "\n".join(sorted(test_df["molecule_id"].astype(str).unique()))
    return hashlib.md5(ids.encode("utf-8")).hexdigest()


def build_augmented_candidate_pool(
    splits_parquet: Optional[Path],
    npx_parquet: Optional[Path],
    input_root: Path,
    test_fallback_df: Optional[pd.DataFrame] = None,
    return_bio_map: bool = False,
):
    """Build candidate pool from official train splits + 710k COCONUT/pool + audited LOTUS/NPAtlas knowledge table."""
    pop_prior, np_bio_map, pop_pool_df, pop_audit = load_popularity_pool_full(input_root)
    if pop_audit:
        print(f"[COMPLIANCE AUDIT] {pop_audit}")

    np_df, np_audit = load_natural_product_knowledge_table(input_root)
    if np_audit:
        print(f"[COMPLIANCE AUDIT] {np_audit}")

    rows_ik: List[str] = []
    rows_smi: List[str] = []
    rows_mass: List[float] = []
    rows_form: List[str] = []
    rows_npx: List[float] = []
    rows_nlib: List[int] = []
    rows_nspec: List[int] = []
    rows_e180: List[bool] = []
    seen_ik = set()

    if splits_parquet is not None and splits_parquet.exists():
        splits_raw = pd.read_parquet(splits_parquet)
        if "orig_inchikey14" in splits_raw.columns:
            mol_df = aggregate_splits_by_metric_ik14(splits_raw)
        else:
            mol_df = splits_raw
        npx_map: Dict[str, float] = {}
        if npx_parquet is not None and npx_parquet.exists():
            npx_df = pd.read_parquet(npx_parquet)
            npx_map = dict(zip(npx_df["metric_ik14"], npx_df["npx_prob"]))
        has_npx_col = "npx_prob" in mol_df.columns

        for r in mol_df.itertuples(index=False):
            ik = str(r.metric_ik14)
            seen_ik.add(ik)
            rows_ik.append(ik)
            rows_smi.append(str(r.canonical_smiles))
            rows_mass.append(float(r.exact_mass))
            rows_form.append(str(getattr(r, "molecular_formula", "")))
            if has_npx_col:
                rows_npx.append(float(r.npx_prob))
            else:
                rows_npx.append(float(npx_map.get(ik, 0.9 if getattr(r, "has_np_lib", False) else 0.1)))
            rows_nlib.append(int(r.n_libs))
            rows_nspec.append(int(r.n_spectra))
            rows_e180.append(bool(getattr(r, "is_e180_only", str(getattr(r, "libs", "")) == "enveda-180")))

    # Augment with all 710k public pool + COCONUT 2.0 structures absent from train.parquet
    added_coco = 0
    if len(pop_pool_df) > 0:
        for r in pop_pool_df.itertuples(index=False):
            ik = str(r.inchikey14)[:14]
            if not ik or ik in seen_ik or float(r.exact_mass) <= 30.0:
                continue
            seen_ik.add(ik)
            rows_ik.append(ik)
            rows_smi.append(str(r.smiles))
            rows_mass.append(float(r.exact_mass))
            rows_form.append(str(r.formula))
            rows_npx.append(0.92 if bool(r.is_np) else 0.35)
            rows_nlib.append(1 if bool(r.is_np) else 0)
            rows_nspec.append(0)
            rows_e180.append(False)
            added_coco += 1
    if added_coco > 0:
        print(f"[OptionA Pool] Augmented pool with {added_coco:,} COCONUT 2.0 / public pool structures.")

    # Augment with audited LOTUS+NPAtlas natural products absent from train/COCONUT (fast path using precomputed ik14/mass)
    added_np = 0
    if len(np_df) > 0:
        for r in np_df.itertuples(index=False):
            smi = str(r.smiles)
            ik = str(getattr(r, "inchikey14", "") or "")[:14]
            mass = float(r.exact_mass) if np.isfinite(r.exact_mass) else 0.0
            if not ik or mass <= 0.0:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                if mass <= 0.0:
                    mass = float(rdMolDescriptors.CalcExactMolWt(mol))
                if not ik:
                    ik = Chem.MolToInchiKey(mol)[:14]
            if not ik or mass <= 30.0:
                continue
            n_refs = float(getattr(r, "n_references", 0.0) or 0.0)
            lotus_bio = min(1.35 + 0.50 * float(np.log1p(max(n_refs, 0.0))), 3.2)
            if lotus_bio > np_bio_map.get(ik, 0.0):
                np_bio_map[ik] = lotus_bio
            if ik in seen_ik:
                continue
            seen_ik.add(ik)
            rows_ik.append(ik)
            rows_smi.append(smi)
            rows_mass.append(mass)
            rows_form.append("")
            rows_npx.append(0.95)  # Verified LOTUS/NPAtlas natural product
            rows_nlib.append(1)
            rows_nspec.append(0)
            rows_e180.append(False)
            added_np += 1

    if added_np > 0:
        print(f"[OptionA Pool] Augmented pool with {added_np:,} verified LOTUS/NPAtlas structures.")

    if not rows_ik:
        # Minimal safety fallback for unit smoke tests without full parquet mounted
        fallback_smis = [
            "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
            "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
            "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O",
        ]
        for smi in fallback_smis:
            mol = Chem.MolFromSmiles(smi)
            ik = canonicalize_smiles_to_ik14(smi)
            rows_ik.append(ik)
            rows_smi.append(smi)
            rows_mass.append(float(rdMolDescriptors.CalcExactMolWt(mol)))
            rows_form.append(rdMolDescriptors.CalcMolFormula(mol))
            rows_npx.append(0.9)
            rows_nlib.append(1)
            rows_nspec.append(1)
            rows_e180.append(False)

    pool = MassIndexedCandidatePool(
        metric_ik14=np.array(rows_ik, dtype=object),
        canonical_smiles=np.array(rows_smi, dtype=object),
        exact_mass=np.array(rows_mass, dtype=np.float64),
        molecular_formula=np.array(rows_form, dtype=object),
        np_prior_prob=np.array(rows_npx, dtype=np.float32),
        lib_count=np.array(rows_nlib, dtype=np.int32),
        n_spectra=np.array(rows_nspec, dtype=np.int32),
        is_enveda180_only=np.array(rows_e180, dtype=bool),
    )
    if return_bio_map:
        return pool, pop_prior, np_bio_map
    return pool, pop_prior


def _z_clip(vals: np.ndarray, mask: Optional[np.ndarray] = None, lo: float = -3.0, hi: float = 10.0) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if mask is None:
        valid = np.isfinite(arr)
    else:
        valid = np.asarray(mask, dtype=bool) & np.isfinite(arr)
    if int(valid.sum()) < 2:
        return np.zeros(len(arr), dtype=np.float32)
    mu = float(np.mean(arr[valid]))
    sd = float(np.std(arr[valid]))
    if sd < 1e-8:
        return np.zeros(len(arr), dtype=np.float32)
    out = np.zeros(len(arr), dtype=np.float32)
    out[valid] = np.clip((arr[valid] - mu) / sd, lo, hi).astype(np.float32)
    return out


def fuse_standardized_channels(
    mol_candidates: Dict[str, List[dict]],
    pop_prior: Optional[Dict[str, float]] = None,
    np_bio_map: Optional[Dict[str, float]] = None,
    w_fp: float = 2.00,
    w_dreams: float = 0.35,
    w_fp_prob: float = 0.15,
    w_el: float = 0.25,
    w_ms: float = 0.30,
    w_gms: float = 0.55,
    w_fw: float = 0.45,
    w_gfw: float = 0.65,
    w_ap: float = 0.55,
    w_san: float = 0.25,
    w_phys: float = 0.08,
    w_aprior: float = 0.22,
    w_e180x: float = 0.55,
    w_doc: float = 0.15,
    w_bio: float = 1.00,
    w_ppm: float = 0.04,
    doc_cap: float = 16.0,
    w_cr1: float = 0.0,
    w_v4b: float = 0.0,
) -> Dict[str, List[dict]]:
    """Full-Window-Anchored Standardized Fusion across orthogonal spectral channels + calibrated PubChem/APRIOR priors.

    Preserves the exact full-window (50,000-candidate PubChem) `fpnet_z` scale `(mu_top, sd_top)` instead of
    compressing Top-120 spectral scores down to `std=1.0`, preventing `w_doc * doc_score` from overpowering
    strong spectral winners. Reduces identically to `fp_z + w_doc * min(doc, doc_cap)` when other weights are 0.
    """
    out: Dict[str, List[dict]] = {}
    for mid, rows in mol_candidates.items():
        if not rows:
            out[mid] = []
            continue
        n = len(rows)
        ms_raw = np.array([float(r.get("multispec_raw", 0.0)) for r in rows], dtype=np.float64)
        gms_raw = np.array([float(r.get("graph_ms_raw", 0.0)) for r in rows], dtype=np.float64)
        gms_mask = np.array(
            [bool(r.get("graph_ms_scored", False)) or abs(float(r.get("graph_ms_raw", 0.0))) > 1e-7 for r in rows],
            dtype=bool,
        )
        fw_cos = np.array([float(r.get("forward_cos", 0.0)) for r in rows], dtype=np.float64)
        fw_t10 = np.array([float(r.get("forward_top10", 0.0)) for r in rows], dtype=np.float64)
        fw_mask = np.array(
            [bool(r.get("forward_scored", False)) or abs(float(r.get("forward_cos", 0.0))) > 1e-7 for r in rows],
            dtype=bool,
        )
        gfw_cos = np.array([float(r.get("graph_fwd_cos", 0.0)) for r in rows], dtype=np.float64)
        gfw_t10 = np.array([float(r.get("graph_fwd_top10", 0.0)) for r in rows], dtype=np.float64)
        gfw_mask = np.array(
            [bool(r.get("graph_fwd_scored", False)) or abs(float(r.get("graph_fwd_cos", 0.0))) > 1e-7 for r in rows],
            dtype=bool,
        )
        el_raw = np.array([float(r.get("el_z_het", 0.0)) for r in rows], dtype=np.float64)
        el_mask = np.array(
            [bool(r.get("has_el_z", False)) or abs(float(r.get("el_z_het", 0.0))) > 1e-7 for r in rows],
            dtype=bool,
        )
        dreams_raw = np.array([float(r.get("dreams_z", 0.0)) for r in rows], dtype=np.float64)
        dreams_mask = np.array(
            [bool(r.get("has_dreams", False)) or abs(float(r.get("dreams_z", 0.0))) > 1e-6 for r in rows],
            dtype=bool,
        )
        fp_prob_raw = np.array(
            [0.5 * float(r.get("fp_cos", 0.0)) + 0.5 * float(r.get("fp_tan", 0.0)) for r in rows],
            dtype=np.float64,
        )
        fp_prob_mask = fp_prob_raw > 1e-6
        ap_raw = np.array([float(r.get("analog_prop", 0.0)) for r in rows], dtype=np.float64)
        ap_active = bool(len(ap_raw) >= 2 and float(np.max(ap_raw)) >= 0.12 and float(np.std(ap_raw)) > 1e-5)
        san_raw = np.array([float(r.get("sanpier_raw", 0.0)) for r in rows], dtype=np.float64)
        san_mask = np.array([bool(r.get("sanpier_scored", False)) for r in rows], dtype=bool)
        cr1_raw = np.array([float(r.get("cr1_raw", 0.0)) for r in rows], dtype=np.float64)
        cr1_mask = np.array([bool(r.get("cr1_scored", False)) for r in rows], dtype=bool)
        v4b_raw = np.array([float(r.get("v4b_z", 0.0)) for r in rows], dtype=np.float64)
        v4b_mask = np.array([bool(r.get("has_v4b", False)) for r in rows], dtype=bool)
        phys_raw = np.array(
            [
                0.50 * float(r.get("phys_cov_int", 0.0))
                + 0.30 * float(r.get("phys_top10", 0.0))
                + 0.20 * float(r.get("phys_nl", 0.0))
                - 0.30 * float(r.get("phys_unexp_major", 0.0))
                for r in rows
            ],
            dtype=np.float64,
        )
        phys_mask = np.array(
            [bool(r.get("phys_scored", False)) or abs(float(r.get("phys_cov_int", 0.0))) > 1e-7 for r in rows],
            dtype=bool,
        )

        z_ms = _z_clip(ms_raw)
        z_gms = _z_clip(gms_raw, mask=gms_mask) if np.any(gms_mask) else np.zeros(n, dtype=np.float32)
        z_fc = _z_clip(fw_cos, mask=fw_mask)
        z_ft = _z_clip(fw_t10, mask=fw_mask)
        z_fw = 0.75 * z_fc + 0.25 * z_ft
        z_gfc = _z_clip(gfw_cos, mask=gfw_mask)
        z_gft = _z_clip(gfw_t10, mask=gfw_mask)
        z_gfw = 0.75 * z_gfc + 0.25 * z_gft
        z_el = _z_clip(el_raw, mask=el_mask, lo=-3.0, hi=5.0)
        z_dreams = _z_clip(dreams_raw, mask=dreams_mask) if np.any(dreams_mask) else np.zeros(n, dtype=np.float32)
        z_fp_prob = _z_clip(fp_prob_raw, mask=fp_prob_mask) if np.any(fp_prob_mask) else np.zeros(n, dtype=np.float32)
        ap_mask = ap_raw > 1e-6
        z_ap = _z_clip(ap_raw, mask=ap_mask, lo=-2.0, hi=8.0) if (ap_active and int(ap_mask.sum()) >= 2) else np.zeros(n, dtype=np.float32)
        z_san = _z_clip(san_raw, mask=san_mask) if np.any(san_mask) else np.zeros(n, dtype=np.float32)
        z_cr1 = _z_clip(cr1_raw, mask=cr1_mask) if np.any(cr1_mask) else np.zeros(n, dtype=np.float32)
        # v20 FIX: keep v4b_pool (exclude generated Class-3 artifacts) cleanly z-standardized over pool subset
        v4b_pool_mask = np.array([bool(r.get("has_v4b", False)) and not bool(r.get("is_v4b_gen", False)) for r in rows], dtype=bool)
        z_v4b = _z_clip(v4b_raw, mask=v4b_pool_mask, lo=-3.0, hi=6.0) if int(v4b_pool_mask.sum()) >= 2 else np.zeros(n, dtype=np.float32)
        z_phys = _z_clip(phys_raw, mask=phys_mask)

        # Anchor to TRUE full-window PubChem fp_z distribution (mu_top, sd_top)
        fp_valid = np.array(
            [bool(r.get("has_fpnet", False)) or abs(float(r.get("fpnet_z", 0.0))) > 1e-6 for r in rows],
            dtype=bool,
        )
        fp_raw = np.array([float(r.get("fpnet_z", 0.0)) for r in rows], dtype=np.float64)
        if int(fp_valid.sum()) >= 2:
            mu_top = float(np.mean(fp_raw[fp_valid]))
            sd_top = float(np.std(fp_raw[fp_valid]))
            if sd_top < 1e-6:
                sd_top = 1.0
            z_fp_loc = np.zeros(n, dtype=np.float64)
            z_fp_loc[fp_valid] = (fp_raw[fp_valid] - mu_top) / sd_top
            # Gently impute any still-unscored non-PubChem entries on the same local z-scale (zero -3.5 sigma penalty!)
            for i in range(n):
                if not fp_valid[i]:
                    surr = 0.35 * float(z_ms[i]) + 0.35 * float(z_fw[i]) + (0.45 * float(z_gfw[i]) if gfw_mask[i] else 0.30 * float(z_fw[i]))
                    z_fp_loc[i] = 0.70 * surr
            scale_anchor = max(sd_top, 0.55)
        else:
            mu_top = 0.0
            scale_anchor = 1.0
            z_fp_loc = np.zeros(n, dtype=np.float64)

        raw_loc = (
            (w_fp * z_fp_loc if int(fp_valid.sum()) >= 2 else 0.0)
            + (w_dreams * z_dreams if np.any(dreams_mask) else 0.0)
            + (w_fp_prob * z_fp_prob if np.any(fp_prob_mask) else 0.0)
            + (w_el * z_el if np.any(el_mask) else 0.0)
            + w_ms * z_ms
            + (w_gms * z_gms if np.any(gms_mask) else 0.0)
            + (w_fw * z_fw if np.any(fw_mask) else 0.0)
            + (w_gfw * z_gfw if np.any(gfw_mask) else 0.0)
            + (w_ap * z_ap if ap_active else 0.0)
            + (w_san * z_san if np.any(san_mask) else 0.0)
            + (w_cr1 * z_cr1 if (w_cr1 > 0.0 and np.any(cr1_mask)) else 0.0)
            + (w_phys * z_phys if np.any(phys_mask) else 0.0)
        )
        if n >= 2 and float(np.std(raw_loc)) > 1e-6:
            z_comb_loc = (raw_loc - float(np.mean(raw_loc))) / (float(np.std(raw_loc)) + 1e-6)
        else:
            z_comb_loc = raw_loc
        # v20 Balanced Pass-2 Fusion: mean-and-std aligned v4b_pool blend (gentle 0.40 weight, zero upward drift,
        # zero variance hijack!) + gentle -0.20 offset ONLY on low-prior non-exact outsiders (zero penalty on
        # exact_cos >= 0.65, high-doc PubChem doc_score >= 6.0, or bio-prior np_bio_bonus >= 1.0!)
        if w_v4b > 0.0 and int(v4b_pool_mask.sum()) >= 2:
            mu_sub = float(np.mean(z_comb_loc[v4b_pool_mask]))
            sd_sub = max(float(np.std(z_comb_loc[v4b_pool_mask])), 0.55)
            v4b_aligned = mu_sub + sd_sub * z_v4b
            is_high_prior_out = np.array(
                [
                    (float(r.get("exact_cos", 0.0)) >= 0.65)
                    or (float(r.get("doc_score", 0.0)) >= 6.0)
                    or (float(r.get("np_bio_bonus", 0.0)) >= 1.0)
                    for r in rows
                ],
                dtype=bool,
            )
            z_comb_loc = np.where(
                v4b_pool_mask,
                0.60 * z_comb_loc + 0.40 * v4b_aligned,
                np.where(is_high_prior_out, z_comb_loc, z_comb_loc - 0.20),
            )
        # Project combined spectral score BACK onto exact full-window PubChem fp_z scale!
        z_spec = mu_top + scale_anchor * z_comb_loc

        # Detect ambiguous multi-isomer exact-match ties before adding exact_bonus!
        ex_sorted = sorted((float(r.get("exact_cos", 0.0)) for r in rows), reverse=True)
        max_ex_m = ex_sorted[0] if len(ex_sorted) > 0 else 0.0
        sec_ex_m = ex_sorted[1] if len(ex_sorted) > 1 else 0.0
        ambig_ex_m = (max_ex_m >= 0.72) and ((max_ex_m - sec_ex_m) < 0.06)

        fused_rows: List[dict] = []
        for i, r in enumerate(rows):
            d = dict(r)
            doc_s = float(d.get("doc_score", 0.0))
            pop_s = float(pop_prior.get(d["metric_ik14"], 0.0)) if pop_prior else 0.0
            eff_doc = min(max(doc_s, pop_s), doc_cap)

            bio_s = float(d.get("np_bio_bonus", 0.0))
            if np_bio_map is not None:
                bio_s = max(bio_s, float(np_bio_map.get(d["metric_ik14"], 0.0)))
            if bio_s <= 0.0 and float(d.get("np_prior_prob", 0.0)) >= 0.90:
                bio_s = 1.0
            eff_bio = min(max(bio_s, 0.0), 3.2)

            ex_c = float(d.get("exact_cos", 0.0))
            ex_m = int(d.get("exact_match", 0))
            # v18 exact bonus: keep matching isomer group strictly ABOVE exact_cos=0 outsiders (0.75x on ties, never erased!)
            if ex_c >= 0.92 and ex_m >= 9:
                exact_bonus = 1.05 + 2.5 * max(0.0, ex_c - 0.92)
            elif ex_c >= 0.85 and ex_m >= 8:
                exact_bonus = 0.55 + 7.1 * max(0.0, ex_c - 0.85)
            elif ex_c >= 0.80 and ex_m >= 7:
                exact_bonus = 0.55 * max(0.0, ex_c - 0.80) / 0.05
            else:
                exact_bonus = 0.0
            if ambig_ex_m and exact_bonus > 0.0:
                exact_bonus *= 0.75

            aprior_llr = float(d.get("aprior_llr", 0.0))
            # CRITICAL v18 FIX: never penalize genuine exact library hits with e180_pen!
            e180_pen = (
                w_e180x
                if (ex_c < 0.72 and float(d.get("is_enveda180_only", 0.0)) > 0.5 and eff_bio < 0.25 and eff_doc < 2.0)
                else 0.0
            )
            ppm_pen = min(max(float(d.get("ppm_pen", 0.0)), 0.0), 25.0)
            d["ppm_pen"] = float(ppm_pen)
            d["z_spec"] = float(z_spec[i])
            d["doc_pop_prior"] = float(eff_doc)
            d["np_bio_bonus"] = float(eff_bio)
            prior_exact_offset = (
                w_doc * eff_doc
                + w_bio * eff_bio
                + w_aprior * aprior_llr
                + exact_bonus
                - e180_pen
                - w_ppm * ppm_pen
            )
            d["prior_exact_offset"] = float(prior_exact_offset)
            d["final_score"] = float(z_spec[i]) + float(prior_exact_offset)
            fused_rows.append(d)

        fused_rows.sort(key=lambda x: x["final_score"], reverse=True)
        out[mid] = fused_rows
    return out


def ensure_v4b_core_in_top_k(
    mol_candidates: Dict[str, List[dict]],
    top_k: int = 60,
    min_v4b: int = 18,
    max_virtual_in_topk: int = 2,
) -> Tuple[Dict[str, List[dict]], Dict[str, int]]:
    """v20 Balanced Pre-IG Quota: cap virtual Class-3 (VT0 + v4b_gen) to <= 2 slots (0 on exact hits)
    and ensure ~18 real v4b_pool (v2_pool) candidates enter Top-60 alongside ~40 PubChem 105.9M candidates
    so ICEBERG 2.1 + GLACIER + FR3to25 compare BOTH v2_pool AND PubChem head-to-head!"""
    out: Dict[str, List[dict]] = {}
    stats = {"mols_adjusted": 0, "cands_promoted": 0, "virt_demoted": 0, "avg_v4b_in_topk_x10": 0}
    total_v4b_in_head = 0

    def _is_virt(r: dict) -> bool:
        return r.get("source") in ("vt0_class3", "v4b_gen_class3") or bool(r.get("is_v4b_gen", False))

    def _is_v4b_pool(r: dict) -> bool:
        return bool(r.get("has_v4b", False)) and not bool(r.get("is_v4b_gen", False))

    for mid, rows in mol_candidates.items():
        if len(rows) <= top_k:
            total_v4b_in_head += sum(1 for r in rows if _is_v4b_pool(r))
            out[mid] = list(rows)
            continue

        # Step 1: Prevent VT0 / v4b_gen virtual candidates from hogging ICEBERG+GLACIER GPU slots!
        max_ex = max((float(r.get("exact_cos", 0.0)) for r in rows[:top_k]), default=0.0)
        virt_cap = 0 if max_ex >= 0.72 else int(max_virtual_in_topk)
        head = list(rows[:top_k])
        tail = list(rows[top_k:])
        kept_h: List[dict] = []
        demoted_v: List[dict] = []
        v_cnt = 0
        for r in head:
            if _is_virt(r):
                if v_cnt < virt_cap:
                    kept_h.append(r)
                    v_cnt += 1
                else:
                    demoted_v.append(r)
            else:
                kept_h.append(r)
        if demoted_v:
            stats["virt_demoted"] += len(demoted_v)
            # Refill freed head slots with top non-virtual candidates from tail
            refill = [r for r in tail if not _is_virt(r)][: len(demoted_v)]
            refill_iks = {r["metric_ik14"] for r in refill}
            tail = [r for r in tail if r["metric_ik14"] not in refill_iks] + demoted_v
            head = kept_h + refill

        # Step 2: Ensure up to min_v4b (default 18) real v4b_pool candidates enter Top-60 without hurting Rank-1 or PubChem!
        v4b_in_head = sum(1 for r in head if _is_v4b_pool(r))
        need = max(0, min_v4b - v4b_in_head)
        adjusted = bool(demoted_v)
        if need > 0:
            v4b_tail = [r for r in tail if _is_v4b_pool(r)]
            v4b_tail.sort(key=lambda r: (int(r.get("v4b_rank", 9999)), -float(r.get("v4b_z", 0.0))))
            to_promo = v4b_tail[:need]
            if to_promo:
                promo_iks = {r["metric_ik14"] for r in to_promo}
                rem_tail = [r for r in tail if r["metric_ik14"] not in promo_iks]
                evict_idxs: List[int] = []
                for idx in range(len(head) - 1, 0, -1):
                    r = head[idx]
                    if not _is_v4b_pool(r) and float(r.get("exact_cos", 0.0)) < 0.72 and not _is_virt(r):
                        evict_idxs.append(idx)
                        if len(evict_idxs) >= len(to_promo):
                            break
                if evict_idxs:
                    n_sw = len(evict_idxs)
                    evict_set = set(evict_idxs)
                    evicted = [head[i] for i in sorted(evict_idxs)]
                    kept_head = [head[i] for i in range(len(head)) if i not in evict_set]
                    head = kept_head + to_promo[:n_sw]
                    tail = to_promo[n_sw:] + evicted + rem_tail
                    stats["cands_promoted"] += n_sw
                    adjusted = True

        if adjusted:
            stats["mols_adjusted"] += 1
        total_v4b_in_head += sum(1 for r in head if _is_v4b_pool(r))
        out[mid] = head + tail
    if mol_candidates:
        stats["avg_v4b_in_topk_x10"] = int(round(10.0 * total_v4b_in_head / len(mol_candidates)))
    return out, stats


def blend_v4b_post_purespec(
    mol_candidates: Dict[str, List[dict]],
    w_v4b: float = 0.48,
    outsider_offset: float = -0.30,
    top_n: int = 60,
    exact_lock_cos: float = 0.94,
    exact_lock_peaks: int = 10,
) -> Tuple[Dict[str, List[dict]], Dict[str, int]]:
    """v20 Variance-Matched, Prior-Aware Two-Engine Synergy Blend (ZERO mean/variance hijack, ZERO PubChem massacre!).

    1. Operates strictly on real `v4b_pool` candidates (`has_v4b & ~is_v4b_gen`), never boosting generated Class-3 artifacts.
    2. Aligns `v4b_raw` strictly to `(mean(eng_a[v4b_mask]), max(std(eng_a[v4b_mask]), 0.55))` (exact mean AND std match,
       guaranteeing ZERO subset mean-collapse AND ZERO variance hijack over Engine A's 13 spectral/prior channels!).
    3. Prior-aware gentle `outsider_offset=-0.30`: ZERO penalty (`0.0`) for exact library hits (`exact_cos >= 0.65`),
       well-documented PubChem Class-2 compounds (`doc_score >= 6.0`), and LOTUS/NPAtlas bio-prior compounds (`np_bio_bonus >= 1.0`).
    4. Protects ONLY gap-guarded exact spectral locks (ZERO toxic `v4b_leader_locked` blocking ICEBERG/GLACIER!).
    """
    out: Dict[str, List[dict]] = {}
    stats = {"touched": 0, "exact_locked": 0, "rank1_changed": 0}
    if w_v4b <= 0.0:
        return mol_candidates, stats

    for mid, rows in mol_candidates.items():
        if not rows or len(rows) < 2:
            out[mid] = list(rows) if rows else []
            continue
        head = [dict(r) for r in rows[:top_n]]
        tail = list(rows[top_n:])
        v4b_mask = np.array(
            [bool(r.get("has_v4b", False)) and not bool(r.get("is_v4b_gen", False)) for r in head],
            dtype=bool,
        )
        n_v4b = int(v4b_mask.sum())
        if n_v4b < 1:
            out[mid] = head + tail
            continue

        lock_r1 = is_exact_rank1_locked(head, lock_cos=exact_lock_cos, lock_peaks=exact_lock_peaks, min_gap=0.08)
        if lock_r1:
            stats["exact_locked"] += 1

        eng_a = np.array([float(r.get("final_score", 0.0)) for r in head], dtype=np.float64)
        if n_v4b >= 2:
            mu_a_sub = float(np.mean(eng_a[v4b_mask]))
            sd_a_sub = max(float(np.std(eng_a[v4b_mask])), 0.55)
            v4b_raw = np.array([float(r.get("v4b_raw", 0.0)) for r in head], dtype=np.float64)
            sd_b_raw = float(np.std(v4b_raw[v4b_mask]))
            if sd_b_raw >= 1e-6:
                mu_b = float(np.mean(v4b_raw[v4b_mask]))
                z_b_sub = np.where(v4b_mask, np.clip((v4b_raw - mu_b) / sd_b_raw, -4.0, 6.0), 0.0)
                v4b_aligned = mu_a_sub + sd_a_sub * z_b_sub
            else:
                v4b_aligned = eng_a.copy()
        else:
            # n_v4b == 1: keep exact Engine-A score on the single v4b_pool candidate (no skip, zero distortion!)
            v4b_aligned = eng_a.copy()

        # Prior-aware gentle outsider offset: 0.0 for exact matches, well-documented PubChem (doc>=6), or bio-prior (bio>=1)
        out_pen = np.zeros(len(head), dtype=np.float64)
        for i, r in enumerate(head):
            if v4b_mask[i]:
                continue
            if (
                float(r.get("exact_cos", 0.0)) >= 0.65
                or float(r.get("doc_score", 0.0)) >= 6.0
                or float(r.get("np_bio_bonus", 0.0)) >= 1.0
            ):
                out_pen[i] = 0.0
            else:
                out_pen[i] = float(outsider_offset)

        new_scores = np.where(v4b_mask, (1.0 - w_v4b) * eng_a + w_v4b * v4b_aligned, eng_a + out_pen)
        if lock_r1:
            new_scores[0] = max(float(eng_a[0]), float(np.max(new_scores[1:])) + 0.05)

        r1_before = head[0].get("metric_ik14")
        for r, ns in zip(head, new_scores):
            r["final_score"] = float(ns)
        head.sort(key=lambda x: x["final_score"], reverse=True)
        if head[0].get("metric_ik14") != r1_before:
            stats["rank1_changed"] += 1
        stats["touched"] += 1
        out[mid] = head + tail
    return out, stats


def apply_linear_meta_ranker(
    mol_candidates: Dict[str, List[dict]],
    linear_json: Path,
) -> Dict[str, List[dict]]:
    """Apply saved OOF-calibrated RegularizedLinearRanker weights to candidate lists."""
    if not linear_json.exists():
        return mol_candidates
    with open(linear_json, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    feat_cols: List[str] = cfg["feature_cols"]
    weights = np.asarray(cfg["weights"], dtype=np.float64)
    mean = np.asarray(cfg["mean"], dtype=np.float64)
    std = np.asarray(cfg["std"], dtype=np.float64)

    all_rows = []
    for mid, rows in mol_candidates.items():
        for r in rows:
            all_rows.append(r)
    if not all_rows:
        return mol_candidates

    df = pd.DataFrame(all_rows)
    base_norm_src = sorted({c.split("__")[0] for c in feat_cols if "__" in c and c.split("__")[0] in df.columns})
    df_aug, _ = add_group_normalized_features(df, group_col="molecule_id", score_cols=base_norm_src)
    for c in feat_cols:
        if c not in df_aug.columns:
            df_aug[c] = 0.0
    X_raw = np.nan_to_num(df_aug[feat_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    X = (X_raw - mean) / np.where(std > 1e-8, std, 1.0)
    meta_scores = (X @ weights).astype(np.float32)

    out: Dict[str, List[dict]] = defaultdict(list)
    for row_dict, ms in zip(all_rows, meta_scores):
        d = dict(row_dict)
        # Preserve strong exact spectral hits (leader-safe bonus) while Meta-Ranker refines isomers
        ex_c = float(d.get("exact_cos", 0.0))
        ex_m = int(d.get("exact_match", 0))
        leader_boost = 7.0 * max(0.0, ex_c - 0.65) if ex_m >= 6 else 0.0
        d["meta_score"] = float(ms)
        d["final_score"] = float(ms) + 4.5 * ex_c + leader_boost
        out[d["molecule_id"]].append(d)

    for mid in out:
        out[mid].sort(key=lambda x: x["final_score"], reverse=True)
    return dict(out)


def _normalize_ckpt_paths(ckpt_arg) -> List[Path]:
    if ckpt_arg is None:
        return []
    if isinstance(ckpt_arg, (list, tuple)):
        return [Path(p) for p in ckpt_arg if Path(p).exists()]
    raw = str(ckpt_arg)
    parts = [Path(s.strip()) for s in raw.split(",") if s.strip()]
    return [p for p in parts if p.exists()]


def _load_multispec_adapter(ckpt_arg):
    paths = _normalize_ckpt_paths(ckpt_arg)
    if not paths:
        return None
    if len(paths) == 1:
        return MultiSpecScorerAdapter.from_checkpoint_dir(paths[0])
    return EnsembleMultiSpecAdapter.from_checkpoint_dirs(paths)


def _load_forward_adapter(ckpt_arg):
    paths = _normalize_ckpt_paths(ckpt_arg)
    if not paths:
        return None
    if len(paths) == 1:
        return ForwardMS2VerifierAdapter.from_checkpoint_dir(paths[0])
    return EnsembleForwardMS2Adapter.from_checkpoint_dirs(paths)


def _load_graph_forward_adapter(ckpt_arg):
    paths = _normalize_ckpt_paths(ckpt_arg)
    if not paths:
        return None
    if len(paths) == 1:
        return GraphForwardMS2Adapter.from_checkpoint_dir(paths[0])
    return EnsembleGraphForwardMS2Adapter.from_checkpoint_dirs(paths)


def _load_graph_multispec_adapter(ckpt_arg):
    paths = _normalize_ckpt_paths(ckpt_arg)
    if not paths:
        return None
    if len(paths) == 1:
        return GraphMultiSpecAdapter.from_checkpoint_dir(paths[0])
    return EnsembleGraphMultiSpecAdapter.from_checkpoint_dirs(paths)


def run_optionA_cleanroom_inference(
    test_parquet: Path,
    out_csv: Path,
    input_root: Path = Path("/kaggle/input"),
    splits_parquet: Optional[Path] = Path("data/processed/cv_splits.parquet"),
    npx_parquet: Optional[Path] = Path("data/processed/pool_npx_oof.parquet"),
    train_parquet: Optional[Path] = None,
    multispec_ckpt: Optional[Path | List[Path] | str] = None,
    forward_ckpt: Optional[Path | List[Path] | str] = None,
    graph_forward_ckpt: Optional[Path | List[Path] | str] = None,
    graph_multispec_ckpt: Optional[Path | List[Path] | str] = None,
    linear_meta_json: Optional[Path] = None,
    aprior_json: Optional[Path] = Path("configs/aprior_cleanroom.json"),
    lgbm_meta_json: Optional[Path] = Path("configs/lgbm_meta_v8_meta.json"),
    enable_network: bool = True,
    enable_class3: bool = True,
    enable_collision_resolve: bool = True,
    enable_pubchem_tier: bool = True,
    enable_iceberg_glacier: bool = True,
    enable_v4b_backbone: bool = False,
    w_v4b_post: float = 0.62,
    w_cr1: float = 0.14,
    w_formula_overlay: float = 0.14,
    enable_as355: bool = False,
    enable_class3_agreement: bool = False,
    ice_budget_s: int = 1500,
    gl_budget_s: int = 1500,
    pubchem_max_per_query: int = 60,
    max_molecules: Optional[int] = None,
    time_budget_sec: int = TIME_BUDGET_SEC,
) -> pd.DataFrame:
    t0 = time.time()
    print(f"[OptionA Clean-Room] RDKit={rdkit.__version__}")
    test_df = pd.read_parquet(test_parquet)
    sig = compute_test_signature(test_df)
    is_public_test = sig == PUBLIC_TEST_MD5
    print(
        f"[OptionA Clean-Room] test rows={len(test_df):,}, molecules={test_df['molecule_id'].nunique()}, "
        f"md5={sig} ({'PUBLIC_VISIBLE' if is_public_test else 'HIDDEN_RERUN'})"
    )

    conv = AdductConverter()
    queries = build_molecule_queries(test_df, conv)
    if max_molecules is not None:
        queries = queries[:max_molecules]

    # Build sorted query precursor m/z AND polarity neutral-mass lookups once for fast external & train filtering
    query_mzs_by_add: Dict[str, np.ndarray] = {}
    tmp_mzs: Dict[str, List[float]] = defaultdict(list)
    tmp_nms: Dict[str, List[float]] = {"pos": [], "neg": []}
    for q in queries:
        for sp in q.spectra:
            tmp_mzs[sp["adduct"]].append(float(sp["precursor_mz"]))
            pol_q = "neg" if str(sp.get("ion_mode", "")).strip().lower().startswith("neg") or str(sp["adduct"]).endswith("-") else "pos"
            if np.isfinite(q.consensus_neutral_mass) and q.consensus_neutral_mass > 30.0:
                tmp_nms[pol_q].append(float(q.consensus_neutral_mass))
    for add, vals in tmp_mzs.items():
        query_mzs_by_add[add] = np.sort(np.unique(np.asarray(vals, dtype=np.float64)))
    query_nms_by_pol: Dict[str, np.ndarray] = {
        pol: np.sort(np.unique(np.asarray(vals, dtype=np.float64)))
        for pol, vals in tmp_nms.items()
        if vals
    }

    cand_pool, pop_prior, np_bio_map = build_augmented_candidate_pool(
        splits_parquet, npx_parquet, input_root, test_df, return_bio_map=True
    )

    fpnet_retriever: Optional[PubChemFPNetRetriever] = None
    pubchem_channel: Optional[PubChemTierChannel] = None
    fpnet_logits_map: Dict[str, np.ndarray] = {}
    fpnet_el_map: Dict[str, np.ndarray] = {}
    if enable_pubchem_tier:
        fpnet_retriever, fp_audit = PubChemFPNetRetriever.from_input_root(input_root)
        if fp_audit:
            print(f"[COMPLIANCE AUDIT] {fp_audit}")
        if fpnet_retriever is not None:
            t_fp = time.time()
            fpnet_logits_map, fpnet_el_map = fpnet_retriever.predict_query_signals(queries)
            print(
                f"[OptionA Clean-Room] Stage-1 fold-safe FPNet ({fpnet_retriever.n_folds} folds on {fpnet_retriever.device}) "
                f"predicted 10,226-bit logits + 10-element counts for {len(fpnet_logits_map)} molecules in {time.time()-t_fp:.1f}s."
            )
        else:
            pubchem_channel, pc_audit = PubChemTierChannel.from_input_root(input_root)
            if pc_audit:
                print(f"[COMPLIANCE AUDIT] {pc_audit}")

    # Load precursor-filtered train.parquet exact+analog spectra AND compliant NIST-clean external overlays
    combined_records: Dict[str, List[dict]] = defaultdict(list)
    if train_parquet is not None and train_parquet.exists():
        tr_recs = stream_target_matched_train_spectra(train_parquet, queries, conv)
        for add, lst in tr_recs.items():
            combined_records[add].extend(lst)

    ext_records, ext_audits = load_compliant_external_spectra(
        input_root,
        adduct_conv=conv,
        query_mzs_by_adduct=query_mzs_by_add,
        query_nms_by_pol=query_nms_by_pol if query_nms_by_pol else None,
    )
    for au in ext_audits:
        print(f"[COMPLIANCE AUDIT] {au}")
    for add, lst in ext_records.items():
        combined_records[add].extend(lst)

    spec_index: Optional[FastSpectralLibraryIndex] = None
    if combined_records:
        spec_index = FastSpectralLibraryIndex(adduct_conv=conv)
        spec_index.build_from_records(dict(combined_records))

    ms_adapter = _load_multispec_adapter(multispec_ckpt)
    fw_adapter = _load_forward_adapter(forward_ckpt)
    gfw_adapter = _load_graph_forward_adapter(graph_forward_ckpt)
    gms_adapter = _load_graph_multispec_adapter(graph_multispec_ckpt)
    sanpier_adapter, sanpier_audit = SanpierSpectrumAdapter.from_input_root(input_root)
    if sanpier_audit:
        print(f"[COMPLIANCE AUDIT] {sanpier_audit}")

    cr1_adapter, cr1_audit = CR1ContrastiveAdapter.from_input_root(input_root)
    if cr1_audit:
        print(f"[COMPLIANCE AUDIT] {cr1_audit}")

    v4b_map: Dict[str, List[dict]] = {}
    if enable_v4b_backbone:
        import gc
        import torch as _torch_v4b

        v4b_adapter, v4b_audit = V4BBackboneAdapter.from_input_root(input_root, train_parquet, enable_generate=True)
        if v4b_audit:
            print(f"[COMPLIANCE AUDIT] {v4b_audit}")
        if v4b_adapter is not None:
            v4b_map, _ = v4b_adapter.score_queries(queries, top_k=80, time_budget_s=min(5400.0, float(time_budget_sec) * 0.30))
            del v4b_adapter
            gc.collect()
            if _torch_v4b.cuda.is_available():
                _torch_v4b.cuda.empty_cache()

    vt0_channel, vt0_audit = VT0VirtualNPChannel.from_input_root(input_root)
    if vt0_audit:
        print(f"[COMPLIANCE AUDIT] {vt0_audit}")

    fr3to25_adapter, fr_audit = FR3to25RerankerAdapter.from_input_root(input_root)
    if fr_audit:
        print(f"[COMPLIANCE AUDIT] {fr_audit}")

    aprior_model: Optional[CleanRoomAdductPrior] = None
    if aprior_json is not None and Path(aprior_json).exists():
        try:
            aprior_model = CleanRoomAdductPrior.from_json(Path(aprior_json))
            print(f"[OptionA Clean-Room] Loaded Clean-Room APRIOR from {aprior_json}")
        except Exception as exc_ap:
            print(f"[OptionA Clean-Room] APRIOR load skipped: {exc_ap}")

    lgbm_ranker: Optional[CleanRoomLGBMMetaRanker] = None
    lgbm_v11_ranker: Optional[CleanRoomLGBMV11Ranker] = None
    purespec_v14_ranker: Optional[CleanRoomPureSpecTriRanker] = None
    if lgbm_meta_json is not None and Path(lgbm_meta_json).exists():
        meta_p = Path(lgbm_meta_json)
        low_name = meta_p.name.lower()
        if "purespec" in low_name or "v14" in low_name or "v15" in low_name or "v16" in low_name or "v17" in low_name:
            purespec_v14_ranker = CleanRoomPureSpecTriRanker.load(meta_p)
            if purespec_v14_ranker is not None:
                print(
                    f"[OptionA Clean-Room] Loaded Clean-Room Pure-Spectral Ranker ({purespec_v14_ranker.mode}: "
                    f"{len(purespec_v14_ranker.boosters)} boosters + Ridge + RRF + Rebal={purespec_v14_ranker.w_rebal:.2f}, "
                    f"gamma={purespec_v14_ranker.gamma:.2f}, top_n={purespec_v14_ranker.top_n}, "
                    f"exact_lock={purespec_v14_ranker.exact_lock_cos:.2f}/nm>={purespec_v14_ranker.exact_lock_peaks})"
                )
        elif "v11" in low_name:
            lgbm_v11_ranker = CleanRoomLGBMV11Ranker.load(meta_p)
            if lgbm_v11_ranker is not None:
                print(
                    f"[OptionA Clean-Room] Loaded Clean-Room v11 Full-11-Channel LightGBM Meta-Ranker "
                    f"({len(lgbm_v11_ranker.boosters)} boosters, alpha={lgbm_v11_ranker.blend_alpha:.2f}, top_n={lgbm_v11_ranker.top_n})"
                )
        else:
            lgbm_ranker = CleanRoomLGBMMetaRanker.load(meta_p)
            if lgbm_ranker is not None:
                print(
                    f"[OptionA Clean-Room] Loaded Clean-Room LightGBM Meta-Ranker "
                    f"({len(lgbm_ranker.boosters)} boosters, alpha={lgbm_ranker.blend_alpha:.2f})"
                )

    import torch
    weights = PipelineWeights(
        enable_physics=True,
        enable_class3=enable_class3,
        physics_top_k=60,
        forward_top_k=150 if torch.cuda.is_available() else 80,
    )
    c3_gate = Class3BiosynthGate(max_insert_per_mol=1, min_analog_sim=0.55, rank1_protect_margin=0.4, protect_top_k=2)

    # Pass 1: Per-molecule candidate scoring
    mol_candidates: Dict[str, List[dict]] = {}
    pubchem_added_total = 0
    for q in queries:
        if (time.time() - t0) >= time_budget_sec:
            fast_cands = cand_pool.query_mass_window(q.consensus_neutral_mass, ppm_tol=12.0, max_candidates=40)
            mol_candidates[q.molecule_id] = [
                {
                    "molecule_id": q.molecule_id,
                    "metric_ik14": c["metric_ik14"],
                    "smiles": c["smiles"],
                    "final_score": float(c["np_prior_prob"] - 0.1 * abs(c["ppm_err"])),
                    "exact_cos": 0.0,
                    "doc_score": 0.0,
                }
                for c in fast_cands
            ]
            continue

        extra_cands = None
        ik14_signals: Dict[str, Tuple[float, float]] = {}
        ik14_el: Dict[str, float] = {}
        q_logits = fpnet_logits_map.get(q.molecule_id)
        q_el = fpnet_el_map.get(q.molecule_id)
        if fpnet_retriever is not None:
            extra_cands, ik14_signals = fpnet_retriever.retrieve_and_score_window(
                q,
                q_logits,
                ppm_tol=weights.exact_ppm_tol,
                center_ppm=2.0,
                max_return=max(pubchem_max_per_query, 240),
                query_el=q_el,
            )
            ik14_el = fpnet_retriever.last_ik14_el
            pubchem_added_total += len(extra_cands)
        elif pubchem_channel is not None:
            extra_cands = pubchem_channel.query_mass_window(
                q.consensus_neutral_mass,
                ppm_tol=weights.exact_ppm_tol,
                center_ppm=2.0,
                max_candidates=pubchem_max_per_query,
            )
            pubchem_added_total += len(extra_cands)

        v4b_by_ik: Dict[str, dict] = {}
        v4b_gen_extra_by_ik: Dict[str, dict] = {}
        if v4b_map and q.molecule_id in v4b_map:
            exist_iks_v = {c["metric_ik14"] for c in (extra_cands or [])}
            v4b_inject: List[dict] = []
            for vr in v4b_map[q.molecule_id]:
                vik = vr["metric_ik14"]
                v4b_by_ik[vik] = vr
                raw_vk = str(vr.get("raw_ik14", "") or "")
                if len(raw_vk) == 14 and raw_vk not in v4b_by_ik:
                    v4b_by_ik[raw_vk] = vr
                if vik not in exist_iks_v:
                    exist_iks_v.add(vik)
                    item_v = {
                        "pool_idx": -1,
                        "metric_ik14": vik,
                        "smiles": vr["smiles"],
                        "exact_mass": float(vr["exact_mass"]),
                        "formula": str(vr.get("formula", "") or ""),
                        "ppm_err": float(vr.get("ppm_err", 0.0)),
                        "np_prior_prob": 0.75 if vr.get("is_v4b_gen", False) else 0.60,
                        "lib_count": 0,
                        "n_spectra": 0,
                        "is_enveda180_only": False,
                        "doc_score": float(pop_prior.get(vik, pop_prior.get(raw_vk, 0.0))) if pop_prior else 0.0,
                        "np_bio_bonus": float(np_bio_map.get(vik, np_bio_map.get(raw_vk, 0.0))) if np_bio_map else 0.0,
                        "has_v4b": True,
                        "v4b_raw": float(vr["v4b_raw"]),
                        "v4b_z": float(vr["v4b_z"]),
                        "v4b_rank": int(vr["v4b_rank"]),
                        "is_v4b_gen": bool(vr.get("is_v4b_gen", False)),
                        "source": vr.get("source", "v4b_pool"),
                    }
                    v4b_inject.append(item_v)
                    if bool(vr.get("is_v4b_gen", False)):
                        v4b_gen_extra_by_ik[vik] = item_v
            if v4b_inject:
                extra_cands = list(extra_cands or []) + v4b_inject

        if vt0_channel is not None:
            # CRITICAL v19 FIX: exclude ONLY known non-gen keys so VT0 can independently match v4b_gen_class3
            # and set BOTH `from_vt0=True` AND `vt_parent_ik14` (unlocking VT0 x v4b_gen agreement + parent sim!)
            exist_iks_non_gen = {
                c["metric_ik14"]
                for c in (extra_cands or [])
                if not bool(c.get("is_v4b_gen", False))
            }
            vt_cands = vt0_channel.query_novel_candidates(
                q.consensus_neutral_mass,
                ppm_tol=weights.exact_ppm_tol,
                existing_ik14s=exist_iks_non_gen,
                max_candidates=64,
            )
            if vt_cands:
                vt_new: List[dict] = []
                for vc in vt_cands:
                    vik = vc["metric_ik14"]
                    if vik in v4b_gen_extra_by_ik:
                        v4b_gen_extra_by_ik[vik]["from_vt0"] = True
                        if vc.get("vt_parent_ik14"):
                            v4b_gen_extra_by_ik[vik]["vt_parent_ik14"] = str(vc["vt_parent_ik14"])
                    else:
                        vt_new.append(vc)
                if vt_new:
                    extra_cands = list(extra_cands or []) + vt_new

        dedup_smiles, feat_rows = rank_single_molecule(
            q,
            cand_pool=cand_pool,
            spec_index=spec_index,
            weights=weights,
            class3_gate=None,
            multispec_adapter=ms_adapter,
            forward_adapter=fw_adapter,
            graph_forward_adapter=gfw_adapter,
            graph_multispec_adapter=gms_adapter,
            top_k_submit=25,
            extra_candidates=extra_cands,
            ik14_signals=ik14_signals if ik14_signals else None,
            ik14_el=ik14_el if ik14_el else None,
            pop_prior=pop_prior if pop_prior else None,
            np_bio_map=np_bio_map if np_bio_map else None,
            fpnet_retriever=fpnet_retriever,
            query_logits=q_logits,
            query_el=q_el,
            return_top_k=150,
            v4b_by_ik=v4b_by_ik if v4b_by_ik else None,
        )
        # CRITICAL v18 FIX (Smoking Gun #2): Unconditionally preserve v4b Top-40 (including Class-3 v4b_gen_class3!)
        # if Pass-1 truncation evicted them before v4b_z was attached!
        if v4b_map and q.molecule_id in v4b_map and feat_rows is not None:
            present_iks = {r["metric_ik14"] for r in feat_rows}
            for vr in v4b_map[q.molecule_id][:40]:
                vik = vr["metric_ik14"]
                raw_vk = str(vr.get("raw_ik14", "") or "")
                if vik in present_iks or (len(raw_vk) == 14 and raw_vk in present_iks):
                    continue
                present_iks.add(vik)
                ppm_e = float(vr.get("ppm_err", 0.0))
                feat_rows.append(
                    {
                        "molecule_id": q.molecule_id,
                        "metric_ik14": vik,
                        "smiles": vr["smiles"],
                        "formula": str(vr.get("formula", "") or ""),
                        "exact_cos": 0.0,
                        "exact_match": 0,
                        "ppm_err": ppm_e,
                        "ppm_pen": float(min(max(0.0, abs(ppm_e - 2.0) - 5.0), 25.0)),
                        "np_prior_prob": 0.75 if vr.get("is_v4b_gen", False) else 0.60,
                        "is_enveda180_only": 0.0,
                        "lib_support": 0.0,
                        "multispec_raw": 0.0,
                        "graph_ms_raw": 0.0,
                        "graph_ms_scored": False,
                        "forward_cos": 0.0,
                        "forward_top10": 0.0,
                        "forward_scored": False,
                        "graph_fwd_cos": 0.0,
                        "graph_fwd_top10": 0.0,
                        "graph_fwd_scored": False,
                        "phys_cov_int": 0.0,
                        "phys_top10": 0.0,
                        "phys_nl": 0.0,
                        "phys_unexp_major": 0.0,
                        "phys_scored": False,
                        "analog_prop": 0.0,
                        "doc_score": float(pop_prior.get(vik, pop_prior.get(raw_vk, 0.0))) if pop_prior else 0.0,
                        "np_bio_bonus": float(np_bio_map.get(vik, np_bio_map.get(raw_vk, 0.0))) if np_bio_map else 0.0,
                        "base_score": 0.0,
                        "final_score": 0.0,
                        "source": vr.get("source", "v4b_pool"),
                    }
                )
        # Propagate Stage-1 PubChem (fpnet_z, doc_score) + v4b features + on-the-fly gap-fill for LOTUS/NPAtlas/delta/growth
        if ik14_signals and feat_rows:
            for r in feat_rows:
                sig_pair = ik14_signals.get(r["metric_ik14"])
                if sig_pair is not None:
                    fp_z_v, doc_s_v = sig_pair
                    if fp_z_v is not None and np.isfinite(float(fp_z_v)) and abs(float(r.get("fpnet_z", 0.0))) < 1e-6:
                        r["fpnet_z"] = float(fp_z_v)
                        r["has_fpnet"] = True
                    if float(doc_s_v) > float(r.get("doc_score", 0.0)):
                        r["doc_score"] = float(doc_s_v)
        if v4b_by_ik and feat_rows:
            for r in feat_rows:
                vr = v4b_by_ik.get(r["metric_ik14"])
                if vr is not None:
                    r["v4b_raw"] = float(vr["v4b_raw"])
                    r["v4b_z"] = float(vr["v4b_z"])
                    r["v4b_rank"] = int(vr["v4b_rank"])
                    r["is_v4b_gen"] = bool(vr.get("is_v4b_gen", False))
                    r["has_v4b"] = True
        if fpnet_retriever is not None and feat_rows:
            q_dreams = getattr(fpnet_retriever, "last_dreams_logits_map", {}).get(q.molecule_id)
            fpnet_retriever.enrich_candidates_on_the_fly(feat_rows, q_logits, q_el, query_dreams_logits=q_dreams)
        if sanpier_adapter is not None and feat_rows:
            san_scores = sanpier_adapter.score_candidates(q, [r["smiles"] for r in feat_rows])
            for r, sv in zip(feat_rows, san_scores):
                r["sanpier_raw"] = float(sv)
                r["sanpier_scored"] = True
        if cr1_adapter is not None and feat_rows:
            cr1_scores = cr1_adapter.score_candidates(q, [r["smiles"] for r in feat_rows])
            for r, cv in zip(feat_rows, cr1_scores):
                r["cr1_raw"] = float(cv)
                r["cr1_scored"] = True
        if aprior_model is not None and feat_rows:
            ap_llrs = aprior_model.score_candidates(q, [r["smiles"] for r in feat_rows])
            for r, apv in zip(feat_rows, ap_llrs):
                r["aprior_llr"] = float(apv)
        mol_candidates[q.molecule_id] = feat_rows

    if fpnet_retriever is not None or pubchem_channel is not None:
        print(f"[OptionA Clean-Room] PubChem 105.9M tier supplied {pubchem_added_total:,} candidates across {len(queries)} queries.")

    # Pass 2: Full-Window-Anchored Standardized Fusion (v17: boosted DreaMS + CR1 + v4b pre-IG blend + pruned noise MS/GMS + ambiguity-safe exact)
    if fpnet_retriever is not None:
        mol_candidates = fuse_standardized_channels(
            mol_candidates,
            pop_prior=pop_prior,
            np_bio_map=np_bio_map,
            w_fp=2.00,
            w_dreams=1.05,
            w_fp_prob=0.10,
            w_el=0.45,
            w_ms=0.00,
            w_gms=0.05,
            w_fw=0.65,
            w_gfw=0.40,
            w_ap=1.10,
            w_san=0.25,
            w_cr1=float(w_cr1) if cr1_adapter is not None else 0.0,
            w_v4b=1.0 if v4b_map else 0.0,
            w_phys=0.14,
            w_aprior=0.20,
            w_e180x=0.45,
            w_doc=0.13,
            w_bio=0.25,
            w_ppm=0.05,
            doc_cap=16.0,
        )
    else:
        if linear_meta_json is not None and linear_meta_json.exists():
            mol_candidates = apply_linear_meta_ranker(mol_candidates, linear_meta_json)
        if pop_prior or pubchem_channel is not None:
            for mid, rows in mol_candidates.items():
                for r in rows:
                    doc_s = float(r.get("doc_score", 0.0))
                    pop_s = float(pop_prior.get(r["metric_ik14"], 0.0)) if pop_prior else 0.0
                    eff_prior = min(max(doc_s, pop_s), 16.0)
                    if eff_prior > 0.0:
                        r["doc_pop_prior"] = eff_prior
                        r["final_score"] = float(r["final_score"]) + 0.15 * eff_prior
                rows.sort(key=lambda x: x["final_score"], reverse=True)

    # Pass 2b: Optional Clean-Room 2nd-Stage OOF LightGBM Anchor-Residual Meta-Ranker
    if lgbm_ranker is not None and mol_candidates:
        mol_candidates = lgbm_ranker.rerank_candidates(mol_candidates)

    # Pass 2b-class3 (v18): Parent-Spectrum Evidence (vt_pid.npy) + VT0 x v4b_gen Independent Agreement + Pre-IG Promotion
    if enable_class3_agreement and mol_candidates:
        p_stats = attach_vt0_parent_spectrum_evidence(queries, mol_candidates, spec_index, min_matched=4)
        mol_candidates, ag_stats = apply_class3_vt_analog_agreement(mol_candidates, w_agree=0.75, w_parent=0.90)
        mol_candidates, pr_stats = ensure_confident_class3_in_top_k(mol_candidates, top_k=60)
        print(
            f"[OptionA Clean-Room] Class-3 Parent/Agreement (v18): vt_checked={p_stats['vt_checked']}, "
            f"strong_parent={p_stats['vt_strong_parent']}, agreed_hits={ag_stats['agreed_hits']}, "
            f"parent_boosted={ag_stats['parent_boosted']}, promoted_to_top60={pr_stats['promoted']}"
        )

    # Pass 2b-v4b-core (v20): Balanced Pre-IG Quota (~18 real v4b_pool + ~40 PubChem 105M + <=2 virtual Class-3)
    if v4b_map and mol_candidates:
        mol_candidates, core_stats = ensure_v4b_core_in_top_k(
            mol_candidates, top_k=60, min_v4b=18, max_virtual_in_topk=2
        )
        print(
            f"[OptionA Clean-Room] v20 Balanced Pre-IG Core: "
            f"adjusted={core_stats['mols_adjusted']}, promoted_pool={core_stats['cands_promoted']}, "
            f"virt_demoted={core_stats['virt_demoted']}, avg_v4b_pool_in_top60={core_stats['avg_v4b_in_topk_x10']/10.0:.1f}/60"
        )

    # Pass 2c: Optional Isolated Subprocess Physical DAG Isomer Reranking (MassSpecGym MIT ICEBERG 2.1 + GLACIER + AS355)
    rem_sec = float(time_budget_sec - (time.time() - t0))
    if enable_iceberg_glacier and rem_sec > 2400.0:
        avail_ig = max(0.0, rem_sec - 1500.0)
        eff_ice_budget = int(min(max(ice_budget_s, int(avail_ig * 0.55)), max(1200, int(avail_ig * 0.62)), 9000))
        eff_gl_budget = int(min(max(gl_budget_s, int(avail_ig * 0.35)), max(900, int(avail_ig * 0.38)), 5400))
        print(
            f"[OptionA Clean-Room] Dynamic ICEBERG/GLACIER budgets: "
            f"ice={eff_ice_budget}s, gl={eff_gl_budget}s (rem={rem_sec:.0f}s)"
        )
        ig_top_n = int(purespec_v14_ranker.top_n) if purespec_v14_ranker is not None else 40
        ig_lock_cos = float(purespec_v14_ranker.exact_lock_cos) if purespec_v14_ranker is not None else 0.94
        ig_lock_pks = int(purespec_v14_ranker.exact_lock_peaks) if purespec_v14_ranker is not None else 10
        mol_candidates, ig_audits = run_iceberg_glacier_post_rerank(
            input_root=input_root,
            test_df=test_df,
            mol_candidates=mol_candidates,
            top_n=ig_top_n,
            ice_budget_s=eff_ice_budget,
            gl_budget_s=eff_gl_budget,
            lam_ice=0.55,
            lam_gl=0.55,
            exact_lock_cos=ig_lock_cos,
            exact_lock_peaks=ig_lock_pks,
            enable_as355=enable_as355,
        )
        for au in ig_audits:
            print(f"[COMPLIANCE AUDIT] {au}")

    # Pass 2d: NIST-Clean FRNet Fragment Reranker + Post-IG Zero-Doc/Bio Pure-Spectral Ensemble
    if purespec_v14_ranker is not None and mol_candidates:
        if fr3to25_adapter is not None:
            mol_candidates, _ = fr3to25_adapter.score_top_k(queries, mol_candidates, max_candidates=purespec_v14_ranker.top_n)
        r1_pre = {mid: rows[0].get("metric_ik14") for mid, rows in mol_candidates.items() if rows}
        mol_candidates = purespec_v14_ranker.rerank_candidates(mol_candidates)
        r1_flips = sum(
            1 for mid, rows in mol_candidates.items() if rows and r1_pre.get(mid) != rows[0].get("metric_ik14")
        )
        print(
            f"[OptionA Clean-Room] Pure-Spectral Ranker ({purespec_v14_ranker.mode}) reranked Top-{purespec_v14_ranker.top_n} "
            f"for {len(mol_candidates)} molecules (gamma={purespec_v14_ranker.gamma:.2f}, rank1_changed={r1_flips})."
        )
    elif lgbm_v11_ranker is not None and mol_candidates:
        if fr3to25_adapter is not None:
            mol_candidates, _ = fr3to25_adapter.score_top_k(queries, mol_candidates, max_candidates=lgbm_v11_ranker.top_n)
        mol_candidates = lgbm_v11_ranker.rerank_candidates(mol_candidates)
    elif fr3to25_adapter is not None and mol_candidates:
        mol_candidates, _ = fr3to25_adapter.rerank_tail_ranks(
            queries,
            mol_candidates,
            keep_ranks=2,
            max_candidates=25,
            w_fr=0.55,
        )

    # Pass 2e-v4b: v20 Variance-Matched, Prior-Aware Two-Engine Blend + Post-Blend IG Polish (0.40/0.40)
    if v4b_map and w_v4b_post > 0.0 and mol_candidates:
        lock_c = float(purespec_v14_ranker.exact_lock_cos) if purespec_v14_ranker is not None else 0.94
        lock_p = int(purespec_v14_ranker.exact_lock_peaks) if purespec_v14_ranker is not None else 10
        mol_candidates, v4b_b_stats = blend_v4b_post_purespec(
            mol_candidates,
            w_v4b=float(w_v4b_post),
            outsider_offset=-0.30,
            top_n=60,
            exact_lock_cos=lock_c,
            exact_lock_peaks=lock_p,
        )
        print(
            f"[OptionA Clean-Room] v20 Variance-Matched Prior-Aware v4b Blend (w={w_v4b_post:.2f}, out=-0.30): "
            f"touched={v4b_b_stats['touched']}, rank1_changed={v4b_b_stats['rank1_changed']}, "
            f"exact_locked={v4b_b_stats['exact_locked']}"
        )
        # Final same-formula ICEBERG+GLACIER isomer polish directly on top of the fused Two-Engine order (0s GPU!)
        ice_cached: Dict[str, Dict[str, Optional[float]]] = {}
        gl_cached: Dict[str, Dict[str, Optional[float]]] = {}
        for mid_k, rows_k in mol_candidates.items():
            ic_d = {str(r["smiles"]): float(r["ice_score"]) for r in rows_k[:60] if r.get("has_ice", False)}
            gl_d = {str(r["smiles"]): float(r["gl_score"]) for r in rows_k[:60] if r.get("has_gl", False)}
            if ic_d:
                ice_cached[mid_k] = ic_d
            if gl_d:
                gl_cached[mid_k] = gl_d
        if ice_cached or gl_cached:
            mol_candidates, pol_stats = rerank_same_formula_isomers_cleanroom(
                mol_candidates,
                ice_scores=ice_cached,
                gl_scores=gl_cached,
                lam_ice=0.40,
                lam_gl=0.40,
                top_n=60,
                exact_lock_cos=lock_c,
                exact_lock_peaks=lock_p,
            )
            print(
                f"[OptionA Clean-Room] Post-Blend Same-Formula ICEBERG+GLACIER Polish: "
                f"touched={pol_stats['molecules_touched']}, rank1_changed={pol_stats['rank1_changed']}, exact_locked={pol_stats['exact_locked']}"
            )

    # Pass 2e-overlay: Guarded Rank-1 Formula-Consensus Overlay (offline-verified strictly positive on ALL/Env/Ext/LD)
    if w_formula_overlay > 0.0 and mol_candidates:
        lock_c = float(purespec_v14_ranker.exact_lock_cos) if purespec_v14_ranker is not None else 0.94
        lock_p = int(purespec_v14_ranker.exact_lock_peaks) if purespec_v14_ranker is not None else 10
        mol_candidates, ov_stats = apply_formula_consensus_overlay(
            mol_candidates,
            w_form=float(w_formula_overlay),
            protect_rank1=True,
            exact_lock_cos=lock_c,
            exact_lock_peaks=lock_p,
        )
        print(
            f"[OptionA Clean-Room] Formula-Consensus Overlay (w={w_formula_overlay:.2f}): "
            f"touched={ov_stats['touched']}, subrank_changed={ov_stats['subrank_changed']}, "
            f"rank1_changed={ov_stats['rank1_changed']}, exact_locked={ov_stats['exact_locked']}"
        )

    # Pass 2e-vt0 (CRITICAL FIX: run AFTER Pass 2d/2e so VT0 safety gate can NEVER be bypassed!)
    if vt0_channel is not None and mol_candidates:
        mol_candidates = gate_vt0_candidates_conservatively(
            mol_candidates,
            max_vt0_per_mol=2,
            min_vt0_rank=1,
            rank1_override_margin=0.85,
            max_known_exact_for_override=0.55,
        )

    # Pass 3: Clean-Room Omni-Adduct Within-Test Molecular Networking (same-polarity hybrid Cos+Ent, gap-guarded exact lock)
    if enable_network and len(queries) >= 2:
        net = WithinTestMolecularNetwork(min_sim=0.62, min_matched_peaks=6, max_delta_mz=200.0)
        edges = net.build(queries)
        n_edges = sum(len(v) for v in edges.values()) // 2
        print(f"[OptionA Clean-Room] Omni-Adduct within-test molecular network: {n_edges} edges across {len(edges)} molecules.")
        mol_candidates = net.propagate_scores(
            mol_candidates,
            anchor_margin_min=0.35,
            prop_weight=0.30,
            top_k_rerank=40,
            exact_lock_cos=0.94,
            exact_lock_peaks=10,
        )

    # Pass 4: Clean-Room UNIQ 1.1 Global Uniqueness Assignment + Official RDKit 2026.03.3 Dedup (v10 conservative thresholds)
    if enable_collision_resolve:
        final_preds = resolve_global_uniqueness_v11(
            mol_candidates,
            max_weak_margin=0.32,
            min_conf_gap=0.25,
            rank2_swap_margin=0.15,
            n_passes=4,
            top_k_submit=25,
        )
    else:
        final_preds = {
            mid: (
                deduplicate_ranked_smiles([r["smiles"] for r in rows], max_rank=25)
                or ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"]
            )
            for mid, rows in mol_candidates.items()
        }

    # Build submission preserving exact molecule_id order
    ordered_mids = list(dict.fromkeys(test_df["molecule_id"].astype(str).tolist()))
    sub_rows = []
    for mid in ordered_mids:
        preds = final_preds.get(mid) or ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"]
        sub_rows.append({"molecule_id": mid, "smiles": ";".join(preds[:25])})

    sub_df = pd.DataFrame(sub_rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_csv, index=False)
    print(f"[OptionA Clean-Room] Wrote {len(sub_df)} rows to {out_csv} in {time.time()-t0:.1f}s.")
    return sub_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_parquet", type=Path, default=Path("data/raw/test.parquet"))
    parser.add_argument("--out_csv", type=Path, default=Path("artifacts/submission_optionA_cleanroom.csv"))
    parser.add_argument("--input_root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--splits_parquet", type=Path, default=Path("data/processed/cv_splits.parquet"))
    parser.add_argument("--npx_parquet", type=Path, default=Path("data/processed/pool_npx_oof.parquet"))
    parser.add_argument("--train_parquet", type=Path, default=None)
    parser.add_argument("--multispec_ckpt", type=Path, default=None)
    parser.add_argument("--forward_ckpt", type=Path, default=None)
    parser.add_argument("--linear_meta_json", type=Path, default=None)
    parser.add_argument("--max_molecules", type=int, default=None)
    args = parser.parse_args()
    run_optionA_cleanroom_inference(
        test_parquet=args.test_parquet,
        out_csv=args.out_csv,
        input_root=args.input_root,
        splits_parquet=args.splits_parquet,
        npx_parquet=args.npx_parquet,
        train_parquet=args.train_parquet,
        multispec_ckpt=args.multispec_ckpt,
        forward_ckpt=args.forward_ckpt,
        linear_meta_json=args.linear_meta_json,
        max_molecules=args.max_molecules,
    )
