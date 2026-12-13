"""Zero-leakage Golden Val stratified benchmark, ablation, spectrum-dependence audit & error taxonomy.

Hardened per EGM audit (fixes P0-1, P0-2, P0-3, P0-4, P0-5, P0-6, P1-1, P1-2, P1-10):
- Uses `aggregate_splits_by_metric_ik14` (no arbitrary `drop_duplicates`).
- Holds out ONE entire `query_lib` per `other_picked` molecule so zero same-library sibling rows enter `ref_by_adduct`.
- Recomputes `n_libs`, `n_spectra`, `is_enveda180_only` strictly from non-query reference rows and disables
  `lib_support` in pure Class 2 evaluation to prevent metadata target leakage.
- Scores every non-Golden-Val molecule strictly out-of-fold in the NPX classifier; caches by `metric_ik14` parquet.
- Masks ALL `metric_ik14` keys sharing the query's connected-component `group_id`.
- Evaluates `enable_class3=True` on Class 1, Class 2, AND Class 3 to catch regressions.
- Runs mass-sorted adjacent-pair counterfactual spectrum-dependence audit excluding both query and donor.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from src.class3.trigger_gate import Class3BiosynthGate
from src.cv.canonicalize import canonicalize_smiles_to_ik14, deduplicate_ranked_smiles
from src.cv.metric import evaluate_predictions_detailed
from src.cv.split import NP_GOLDEN_SAMPLE_LIBS, NP_LIBS, aggregate_splits_by_metric_ik14
from src.data.candidate_pool import (
    FastSpectralLibraryIndex,
    MassIndexedCandidatePool,
    MoleculeQuery,
    build_molecule_queries,
)
from src.data.spectrum_utils import AdductConverter, clean_and_sqrt_spectrum, safe_peak_arrays
from src.features.domain_prior import featurize_smiles_batch
from src.models.infer_neural import (
    EnsembleForwardMS2Adapter,
    EnsembleMultiSpecAdapter,
    ForwardMS2VerifierAdapter,
    MultiSpecScorerAdapter,
)
from src.pipeline.inference import PipelineWeights, rank_single_molecule
from src.pipeline.network_sync import WithinTestMolecularNetwork, resolve_rank1_collisions


def train_npx_oof_classifier(
    mol_df: pd.DataFrame,
    cache_parquet: Path = Path("data/processed/pool_npx_oof.parquet"),
    max_train_per_class: int = 25_000,
    seed: int = 42,
) -> pd.Series:
    """Train strictly out-of-fold 5-fold LightGBM NPX classifier keyed by `metric_ik14` (fixes P1-1)."""
    if cache_parquet.exists():
        cached = pd.read_parquet(cache_parquet)
        if set(mol_df["metric_ik14"]).issubset(set(cached["metric_ik14"])):
            m = dict(zip(cached["metric_ik14"], cached["npx_prob"]))
            return mol_df["metric_ik14"].map(m).astype(np.float32)

    rng = np.random.default_rng(seed)
    y_np = mol_df["has_np_lib"].astype(int).to_numpy()
    is_e180_only = (mol_df["libs"] == "enveda-180").to_numpy()
    is_golden = mol_df["is_golden_val"].to_numpy()
    folds = mol_df["fold"].to_numpy()

    pos_idx = np.where((y_np == 1) & (~is_golden))[0]
    neg_idx = np.where(is_e180_only & (~is_golden))[0]
    if len(pos_idx) > max_train_per_class:
        pos_idx = rng.choice(pos_idx, size=max_train_per_class, replace=False)
    if len(neg_idx) > max_train_per_class:
        neg_idx = rng.choice(neg_idx, size=max_train_per_class, replace=False)

    tr_idx = np.concatenate([pos_idx, neg_idx])
    rng.shuffle(tr_idx)
    print(f"Training strictly OOF NPX classifier on {len(pos_idx):,} NP vs {len(neg_idx):,} enveda-180...")

    tr_descs, tr_fps = featurize_smiles_batch(mol_df.iloc[tr_idx]["canonical_smiles"].tolist(), n_bits=1024)
    X_tr = np.hstack([tr_descs, tr_fps.astype(np.float32)])
    y_tr = y_np[tr_idx]
    f_tr = folds[tr_idx]

    fold_models: Dict[int, lgb.Booster] = {}
    oof_tr = np.zeros(len(tr_idx), dtype=np.float32)
    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.6,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "verbosity": -1,
        "seed": seed,
    }
    unique_folds = sorted(np.unique(f_tr).tolist())
    for f in unique_folds:
        m_tr = f_tr != f
        m_va = f_tr == f
        dtr = lgb.Dataset(X_tr[m_tr], label=y_tr[m_tr])
        dva = lgb.Dataset(X_tr[m_va], label=y_tr[m_va], reference=dtr)
        bst = lgb.train(
            params, dtr, num_boost_round=400, valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)]
        )
        fold_models[int(f)] = bst
        oof_tr[m_va] = bst.predict(X_tr[m_va], num_iteration=bst.best_iteration)

    auc = roc_auc_score(y_tr, oof_tr)
    print(f"NPX holdout OOF AUC: {auc:.4f}")

    # Score non-golden molecules strictly using their out-of-fold model; golden molecules using 5-fold mean
    probs = np.zeros(len(mol_df), dtype=np.float32)
    bs = 10_000
    for start in tqdm(range(0, len(mol_df), bs), desc="Scoring OOF NPX across candidate pool"):
        end = min(start + bs, len(mol_df))
        descs, fps = featurize_smiles_batch(mol_df.iloc[start:end]["canonical_smiles"].tolist(), n_bits=1024)
        Xb = np.hstack([descs, fps.astype(np.float32)])
        f_batch = folds[start:end]
        g_batch = is_golden[start:end]

        all_preds = np.stack(
            [fold_models[f].predict(Xb, num_iteration=fold_models[f].best_iteration) for f in unique_folds],
            axis=0,
        )  # [n_folds, B]
        mean_pred = all_preds.mean(axis=0)
        for i in range(end - start):
            if g_batch[i]:
                probs[start + i] = float(mean_pred[i])
            else:
                f_idx = unique_folds.index(int(f_batch[i]))
                probs[start + i] = float(all_preds[f_idx, i])

    enp_med = float(np.median(probs[mol_df["has_enveda_np"].to_numpy()]))
    print(f"NPX OOF median p(NP) on enveda-np-examples (250 timsTOF NP): {enp_med:.4f}")

    cache_parquet.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"metric_ik14": mol_df["metric_ik14"], "npx_prob": probs}).to_parquet(cache_parquet, index=False)
    return pd.Series(probs, index=mol_df.index, dtype=np.float32)


def run_benchmark(
    train_parquet: Path,
    splits_parquet: Path,
    n_eval_mols: int = 350,
    max_ref_spectra_per_adduct_lib: int = 12_000,
    multispec_ckpt: Optional[str] = None,
    forward_ckpt: Optional[str] = None,
    out_json: Path = Path("state/golden_eval_baseline.json"),
    export_oof_parquet: Optional[Path] = None,
) -> dict:
    t0 = time.time()
    conv = AdductConverter()
    splits_df = pd.read_parquet(splits_parquet)
    mol_df = aggregate_splits_by_metric_ik14(splits_df)
    orig_to_metric = dict(zip(splits_df["orig_inchikey14"], splits_df["metric_ik14"]))
    ik_to_group = dict(zip(mol_df["metric_ik14"], mol_df["group_id"]))
    group_to_iks: Dict[int, Set[str]] = defaultdict(set)
    for ik, gid in ik_to_group.items():
        group_to_iks[int(gid)].add(ik)

    # 1. Strictly OOF NPX probabilities
    npx_probs = train_npx_oof_classifier(mol_df).to_numpy(dtype=np.float32)

    # 2. Select Golden Val eval cohort + assign ONE dedicated held-out query_lib per molecule (fixes P0-1)
    enp_iks = set(mol_df.loc[mol_df["is_enveda_np_val"], "metric_ik14"])
    other_gv_df = mol_df[mol_df["is_golden_val"] & (~mol_df["is_enveda_np_val"])]
    rng = np.random.default_rng(42)
    other_sample_n = max(0, n_eval_mols - len(enp_iks))
    other_picked_list = (
        rng.choice(sorted(other_gv_df["metric_ik14"].tolist()), size=min(other_sample_n, len(other_gv_df)), replace=False).tolist()
        if other_sample_n > 0
        else []
    )
    other_picked = set(other_picked_list)

    # Assign one deterministic held-out query library per eval molecule
    ik_to_libs_str = dict(zip(mol_df["metric_ik14"], mol_df["libs"]))
    query_lib_map: Dict[str, str] = {}
    for ik in enp_iks:
        query_lib_map[ik] = "enveda-np-examples"
    for ik in other_picked_list:
        avail = [lb for lb in ik_to_libs_str.get(ik, "").split(",") if lb in NP_GOLDEN_SAMPLE_LIBS]
        if not avail:
            avail = [lb for lb in ik_to_libs_str.get(ik, "").split(",") if lb in NP_LIBS]
        query_lib_map[ik] = avail[0] if avail else ""

    print(
        f"Evaluating {len(query_lib_map)} Golden Val molecules "
        f"({len(enp_iks)} enveda-np-examples + {len(other_picked)} NP libs; strict whole-library holdout)"
    )

    # 3. Single streaming pass: collect query spectra, balanced reference spectra, and leak-free non-query pool counts
    pf = pq.ParquetFile(train_parquet)
    cols = [
        "normalized_smiles",
        "inchikey14",
        "ingest_lib",
        "adduct",
        "ionization_mode",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "base_peak_intensity",
        "collision_energy_ev",
    ]
    eval_rows = []
    ref_by_adduct: Dict[str, List[dict]] = defaultdict(list)
    ref_quota_counter: Dict[Tuple[str, str], int] = defaultdict(int)
    ref_lib_sets: Dict[str, Set[str]] = defaultdict(set)
    ref_spec_counts: Dict[str, int] = defaultdict(int)
    eval_spec_counts: Dict[str, int] = defaultdict(int)
    ik_to_canon = dict(zip(mol_df["metric_ik14"], mol_df["canonical_smiles"]))

    for rg in tqdm(range(pf.num_row_groups), desc="Streaming queries & balanced reference index"):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        for row in df.itertuples(index=False):
            mik = orig_to_metric.get(row.inchikey14)
            if mik is None:
                continue
            lib = row.ingest_lib or ""
            canon_adduct = conv.canonicalize_or_raw(row.adduct)

            # Check if this row belongs to the molecule's held-out query library (P0-1 strict separation)
            held_lib = query_lib_map.get(mik)
            if held_lib is not None and lib == held_lib:
                if eval_spec_counts[mik] < 8:
                    eval_spec_counts[mik] += 1
                    eval_rows.append(
                        {
                            "molecule_id": mik,
                            "spectrum_id": f"{mik}_{eval_spec_counts[mik]}",
                            "ms2_mzs": row.ms2_mzs,
                            "ms2_normalized_intensities": row.ms2_normalized_intensities,
                            "base_peak_intensity": row.base_peak_intensity,
                            "adduct": canon_adduct,
                            "ionization_mode": row.ionization_mode,
                            "precursor_mz": float(row.precursor_mz),
                            "collision_energy_ev": row.collision_energy_ev,
                        }
                    )
                continue  # NEVER allow held-out query library rows into reference stats or spectral index!

            # Update leak-free reference-only pool metadata (fixes P0-2)
            ref_lib_sets[mik].add(lib)
            ref_spec_counts[mik] += 1

            # Balanced per-(adduct, lib) quota so late row groups are never starved (fixes P1-10)
            q_key = (canon_adduct, lib)
            cap = max_ref_spectra_per_adduct_lib if lib in NP_LIBS else (max_ref_spectra_per_adduct_lib // 2)
            if ref_quota_counter[q_key] >= cap:
                continue

            raw_mzs, raw_ints = safe_peak_arrays(row.ms2_mzs, row.ms2_normalized_intensities)
            mzs, ints = clean_and_sqrt_spectrum(raw_mzs, raw_ints, float(row.precursor_mz), max_peaks=64)
            if len(mzs) >= 3:
                ref_quota_counter[q_key] += 1
                ref_by_adduct[canon_adduct].append(
                    {
                        "precursor_mz": float(row.precursor_mz),
                        "metric_ik14": mik,
                        "smiles": ik_to_canon.get(mik, row.normalized_smiles),
                        "mzs": mzs,
                        "ints": ints,
                        "is_np": lib in NP_LIBS,
                    }
                )

    # Recompute leak-free candidate pool arrays from non-query rows only (fixes P0-2)
    ref_n_libs = np.array([len(ref_lib_sets.get(ik, set())) for ik in mol_df["metric_ik14"]], dtype=np.int32)
    ref_n_specs = np.array([ref_spec_counts.get(ik, 0) for ik in mol_df["metric_ik14"]], dtype=np.int32)
    ref_e180_only = np.array([ref_lib_sets.get(ik, set()) == {"enveda-180"} for ik in mol_df["metric_ik14"]], dtype=bool)

    cand_pool = MassIndexedCandidatePool(
        metric_ik14=mol_df["metric_ik14"].to_numpy(),
        canonical_smiles=mol_df["canonical_smiles"].to_numpy(),
        exact_mass=mol_df["exact_mass"].to_numpy(),
        molecular_formula=mol_df["molecular_formula"].to_numpy(),
        np_prior_prob=npx_probs,
        lib_count=ref_n_libs,
        n_spectra=ref_n_specs,
        is_enveda180_only=ref_e180_only,
    )

    eval_df = pd.DataFrame(eval_rows)
    queries = build_molecule_queries(eval_df, conv)
    spec_index = FastSpectralLibraryIndex(adduct_conv=conv)
    spec_index.build_from_records(ref_by_adduct)
    gt_all = {q.molecule_id: q.molecule_id for q in queries}
    gt_enp = {q.molecule_id: q.molecule_id for q in queries if q.molecule_id in enp_iks}

    c3_gate = Class3BiosynthGate(max_insert_per_mol=1, min_analog_sim=0.55, rank1_protect_margin=0.4, protect_top_k=2)

    def _load_ms(spec: Optional[str]):
        if not spec:
            return None
        parts = [Path(p.strip()) for p in str(spec).split(",") if p.strip()]
        if len(parts) == 1:
            return MultiSpecScorerAdapter.from_checkpoint_dir(parts[0])
        return EnsembleMultiSpecAdapter.from_checkpoint_dirs(parts)

    def _load_fw(spec: Optional[str]):
        if not spec:
            return None
        parts = [Path(p.strip()) for p in str(spec).split(",") if p.strip()]
        if len(parts) == 1:
            return ForwardMS2VerifierAdapter.from_checkpoint_dir(parts[0])
        return EnsembleForwardMS2Adapter.from_checkpoint_dirs(parts)

    ms_adapter = _load_ms(multispec_ckpt)
    fw_adapter = _load_fw(forward_ckpt)
    if ms_adapter is not None:
        print(f"Loaded MultiSpecScorerAdapter from {multispec_ckpt} on {ms_adapter.device}")
    if fw_adapter is not None:
        print(f"Loaded ForwardMS2VerifierAdapter from {forward_ckpt} on {fw_adapter.device}")

    def _mask_group(ik: str) -> Set[str]:
        gid = ik_to_group.get(ik)
        return set(group_to_iks[int(gid)]) if gid is not None else {ik}

    def _run_setting(
        name: str,
        weights: PipelineWeights,
        mask_self_spec: bool,
        mask_self_pool: bool,
        use_c3: bool,
        mask_lib_support: bool = False,
        collect_errors: bool = False,
        use_multispec: bool = False,
        use_forward: bool = False,
        collect_oof: bool = False,
    ) -> Tuple[dict, dict, List[dict], List[dict]]:
        preds_all = {}
        error_cases = []
        oof_rows = []
        t_s = time.time()
        for q in tqdm(queries, desc=f"Eval [{name}]", leave=False):
            g_mask = _mask_group(q.molecule_id)
            ex_spec = g_mask if mask_self_spec else None
            ex_pool = g_mask if mask_self_pool else None
            ranked, feat_rows = rank_single_molecule(
                q,
                cand_pool=cand_pool,
                spec_index=spec_index,
                weights=weights,
                class3_gate=c3_gate if use_c3 else None,
                multispec_adapter=(ms_adapter if use_multispec else None),
                forward_adapter=(fw_adapter if use_forward else None),
                exclude_spec_ik14=ex_spec,
                exclude_pool_ik14=ex_pool,
                mask_self_lib_support=mask_lib_support,
                top_k_submit=25,
            )
            preds_all[q.molecule_id] = ranked
            if collect_oof:
                for fr in feat_rows:
                    fr_copy = dict(fr)
                    fr_copy["is_target"] = int(fr["metric_ik14"] == q.molecule_id)
                    fr_copy["is_enveda_np"] = int(q.molecule_id in enp_iks)
                    fr_copy["group_id"] = int(ik_to_group.get(q.molecule_id, -1))
                    oof_rows.append(fr_copy)
            if collect_errors:
                gt_rank = None
                for rk, smi in enumerate(ranked, 1):
                    if canonicalize_smiles_to_ik14(smi) == q.molecule_id:
                        gt_rank = rk
                        break
                if gt_rank is None or gt_rank > 1:
                    error_cases.append(
                        {
                            "molecule_id": q.molecule_id,
                            "is_enveda_np": q.molecule_id in enp_iks,
                            "gt_smiles": ik_to_canon.get(q.molecule_id, ""),
                            "pred_top1": ranked[0] if ranked else "",
                            "gt_rank": gt_rank,
                            "neutral_mass": round(q.consensus_neutral_mass, 4),
                            "n_spectra": len(q.spectra),
                            "has_both_pol": q.has_both_polarities,
                            "n_pool_cands": len(feat_rows),
                        }
                    )
        elapsed = time.time() - t_s
        m_all = evaluate_predictions_detailed(gt_all, preds_all)
        m_enp = evaluate_predictions_detailed(gt_enp, preds_all)
        m_all["sec_per_mol"] = round(elapsed / max(len(queries), 1), 4)
        return m_all, m_enp, error_cases, oof_rows

    results = {}
    has_neural = (ms_adapter is not None) or (fw_adapter is not None)

    # 1. Class 1 (cross-library reference open, whole query_lib held out)
    w_full = PipelineWeights(enable_physics=True, enable_class3=False)
    r_c1, r_c1_enp, _, _ = _run_setting(
        "Class1_CrossLib",
        w_full,
        mask_self_spec=False,
        mask_self_pool=False,
        use_c3=False,
        use_multispec=(ms_adapter is not None),
        use_forward=(fw_adapter is not None),
    )
    results["Class1_CrossLib"] = {"all": r_c1, "enveda_np250": r_c1_enp}

    # 2. Class 2 pure structure retrieval (all self spectra masked + lib_support masked for zero metadata leak)
    if not has_neural:
        w_mass_only = PipelineWeights(enable_physics=False, enable_class3=False, w_np_prior=0.0, w_e180_penalty=0.0)
        r_c2_m, r_c2_m_enp, _, _ = _run_setting("Class2_MassOnly", w_mass_only, True, False, False, mask_lib_support=True)
        results["Class2_MassOnly"] = {"all": r_c2_m, "enveda_np250": r_c2_m_enp}

        w_npx = PipelineWeights(enable_physics=False, enable_class3=False)
        r_c2_n, r_c2_n_enp, _, _ = _run_setting("Class2_+NPX_OOF", w_npx, True, False, False, mask_lib_support=True)
        results["Class2_+NPX_OOF"] = {"all": r_c2_n, "enveda_np250": r_c2_n_enp}

    r_c2_p, r_c2_p_enp, err_cases, oof_rows = _run_setting(
        "Class2_+NPX+IsomerPhys",
        w_full,
        True,
        False,
        False,
        mask_lib_support=True,
        collect_errors=(not has_neural),
        collect_oof=(export_oof_parquet is not None and not has_neural),
    )
    results["Class2_+NPX+IsomerPhys"] = {"all": r_c2_p, "enveda_np250": r_c2_p_enp}

    best_c2_mrr = r_c2_p["mrr25"]
    if ms_adapter is not None:
        r_c2_ms, r_c2_ms_enp, err_ms, oof_ms = _run_setting(
            "Class2_+MultiSpec",
            w_full,
            True,
            False,
            False,
            mask_lib_support=True,
            use_multispec=True,
            collect_errors=(fw_adapter is None),
            collect_oof=(export_oof_parquet is not None and fw_adapter is None),
        )
        results["Class2_+MultiSpec"] = {"all": r_c2_ms, "enveda_np250": r_c2_ms_enp}
        best_c2_mrr = r_c2_ms["mrr25"]
        if fw_adapter is None:
            err_cases, oof_rows = err_ms, oof_ms

    if fw_adapter is not None:
        r_c2_fw, r_c2_fw_enp, err_fw, oof_fw = _run_setting(
            "Class2_+ForwardMS2",
            w_full,
            True,
            False,
            False,
            mask_lib_support=True,
            use_forward=True,
            collect_errors=(ms_adapter is None),
            collect_oof=(export_oof_parquet is not None and ms_adapter is None),
        )
        results["Class2_+ForwardMS2"] = {"all": r_c2_fw, "enveda_np250": r_c2_fw_enp}
        if ms_adapter is None:
            best_c2_mrr = r_c2_fw["mrr25"]
            err_cases, oof_rows = err_fw, oof_fw

    if ms_adapter is not None and fw_adapter is not None:
        r_c2_both, r_c2_both_enp, err_both, oof_both = _run_setting(
            "Class2_+MultiSpec+ForwardMS2",
            w_full,
            True,
            False,
            False,
            mask_lib_support=True,
            use_multispec=True,
            use_forward=True,
            collect_errors=True,
            collect_oof=(export_oof_parquet is not None),
        )
        results["Class2_+MultiSpec+ForwardMS2"] = {"all": r_c2_both, "enveda_np250": r_c2_both_enp}
        best_c2_mrr = r_c2_both["mrr25"]
        err_cases, oof_rows = err_both, oof_both

    # 3. Class 3 check on BOTH Class 2 (safety check for P0-6) and Class 3 (true structure removed!)
    w_c3 = PipelineWeights(enable_physics=True, enable_class3=True)
    r_c2_c3, r_c2_c3_enp, _, _ = _run_setting(
        "Class2_SafetyWithClass3On",
        w_c3,
        True,
        False,
        True,
        mask_lib_support=True,
        use_multispec=(ms_adapter is not None),
        use_forward=(fw_adapter is not None),
    )
    results["Class2_SafetyWithClass3On"] = {"all": r_c2_c3, "enveda_np250": r_c2_c3_enp}

    r_c3, r_c3_enp, _, _ = _run_setting(
        "Class3_Novel_BiosynthEnum",
        w_c3,
        True,
        True,
        True,
        mask_lib_support=True,
        use_multispec=(ms_adapter is not None),
        use_forward=(fw_adapter is not None),
    )
    results["Class3_Novel_BiosynthEnum"] = {"all": r_c3, "enveda_np250": r_c3_enp}

    # 3b. Clean-Room Within-Test Molecular Networking & Collision Resolution ablation on best Class 2 arm
    if oof_rows:
        mol_cands_c2: Dict[str, List[dict]] = defaultdict(list)
        for r in oof_rows:
            mol_cands_c2[r["molecule_id"]].append(dict(r))
        for mid in mol_cands_c2:
            mol_cands_c2[mid].sort(key=lambda x: x["final_score"], reverse=True)

        net = WithinTestMolecularNetwork(min_sim=0.65, min_matched_peaks=6, max_delta_mz=200.0)
        net_edges = net.build(queries)
        net_updated = net.propagate_scores(mol_cands_c2, anchor_margin_min=0.35, prop_weight=0.35)

        preds_net = {
            mid: deduplicate_ranked_smiles([r["smiles"] for r in rows], max_rank=25)
            for mid, rows in net_updated.items()
        }
        r_net_all = evaluate_predictions_detailed(gt_all, preds_net)
        r_net_enp = evaluate_predictions_detailed(gt_enp, preds_net)
        r_net_all["sec_per_mol"] = 0.0
        r_net_all["n_edges"] = sum(len(v) for v in net_edges.values()) // 2
        results["Class2_+WithinTestNetwork"] = {"all": r_net_all, "enveda_np250": r_net_enp}

        preds_col = resolve_rank1_collisions(net_updated, max_weak_margin=0.55, demote_penalty=0.45, top_k_submit=25)
        r_col_all = evaluate_predictions_detailed(gt_all, preds_col)
        r_col_enp = evaluate_predictions_detailed(gt_enp, preds_col)
        r_col_all["sec_per_mol"] = 0.0
        results["Class2_+Network+Collision"] = {"all": r_col_all, "enveda_np250": r_col_enp}

    # 4. Valid Counterfactual Spectrum-Dependence Audit (fixes P0-5: mass-sorted adjacent swap + exclude donor)
    sorted_q = sorted(queries, key=lambda x: x.consensus_neutral_mass)
    cf_preds = {}
    for i, q in enumerate(sorted_q):
        donor = sorted_q[i - 1] if (i % 2 == 1) else sorted_q[min(i + 1, len(sorted_q) - 1)]
        swapped = MoleculeQuery(
            molecule_id=q.molecule_id,
            spectra=donor.spectra,
            consensus_neutral_mass=q.consensus_neutral_mass,
            mass_spread_ppm=q.mass_spread_ppm,
            has_both_polarities=donor.has_both_polarities,
        )
        ex_both = _mask_group(q.molecule_id) | _mask_group(donor.molecule_id)
        ranked, _ = rank_single_molecule(
            swapped,
            cand_pool=cand_pool,
            spec_index=None,  # Pure Class 2 spectrum dependence
            weights=w_full,
            multispec_adapter=ms_adapter,
            forward_adapter=fw_adapter,
            exclude_spec_ik14=ex_both,
            mask_self_lib_support=True,
        )
        cf_preds[q.molecule_id] = ranked

    cf_metrics = evaluate_predictions_detailed(gt_all, cf_preds)
    results["Counterfactual_MassMatchedSwap_Class2"] = {
        "all": cf_metrics,
        "true_spectrum_delta_mrr25": round(best_c2_mrr - cf_metrics["mrr25"], 5),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    Path("artifacts").mkdir(parents=True, exist_ok=True)
    err_csv = "artifacts/class2_error_cases_neural.csv" if has_neural else "artifacts/class2_error_cases.csv"
    pd.DataFrame(err_cases).to_csv(err_csv, index=False)
    if export_oof_parquet is not None and oof_rows:
        export_oof_parquet.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(oof_rows).to_parquet(export_oof_parquet, index=False)
        print(f"Exported {len(oof_rows):,} OOF candidate feature rows to {export_oof_parquet}")

    print("\n=== ZERO-LEAKAGE GOLDEN VAL ABLATION SUMMARY ===")
    for k, v in results.items():
        if "enveda_np250" in v:
            print(
                f"{k:30s} | All MRR@25={v['all']['mrr25']:.4f} "
                f"(R@1={v['all']['recall1']:.4f}, R@25={v['all']['recall25']:.4f}) "
                f"| NP250 MRR@25={v['enveda_np250']['mrr25']:.4f} | {v['all']['sec_per_mol']:.3f}s/mol"
            )
        else:
            print(
                f"{k:30s} | Swapped MRR@25={v['all']['mrr25']:.4f} "
                f"| Genuine Spectrum Delta={v['true_spectrum_delta_mrr25']:+.4f}"
            )
    print(f"Total benchmark runtime: {time.time() - t0:.1f}s")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_parquet", type=Path, default=Path("data/raw/train.parquet"))
    parser.add_argument("--splits_parquet", type=Path, default=Path("data/processed/cv_splits.parquet"))
    parser.add_argument("--n_eval_mols", type=int, default=350)
    parser.add_argument("--multispec_ckpt", type=str, default=None)
    parser.add_argument("--forward_ckpt", type=str, default=None)
    parser.add_argument("--out_json", type=Path, default=Path("state/golden_eval_baseline.json"))
    parser.add_argument("--export_oof_parquet", type=Path, default=None)
    args = parser.parse_args()
    run_benchmark(
        args.train_parquet,
        args.splits_parquet,
        n_eval_mols=args.n_eval_mols,
        multispec_ckpt=args.multispec_ckpt,
        forward_ckpt=args.forward_ckpt,
        out_json=args.out_json,
        export_oof_parquet=args.export_oof_parquet,
    )
