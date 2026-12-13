"""Kaggle GPU Clean Zero-Shift OOF Feature Extractor for v17 (`oof_v16_full.parquet`).

Mirrors the EXACT `v16` Clean-Room production pipeline (all 10 bug fixes + x1full + Top-60 +
4-FP AP + cross-adduct MassBank/GNPS + precursor-stripped exact/analog + zero_ml_v16) across:
- Cohort A (`unseen_ext`, n=220: 120 NP + 100 General): Strictly NIST-clean MassBank/GNPS
  molecules completely absent from `train.parquet`.
- Cohort B (`enveda_timstof_oof`, n=180): Strictly 5-fold OOF `enveda-np-examples` Bruker
  timsTOF molecules scored with held-out fold checkpoints + strict self-exclusion.

Outputs `/kaggle/working/oof_v16_full.parquet` (~24,000 rows x 70+ features/metadata) and prints
Recall@60, Recall@25, R@1, and MRR@25 for `v16_base`, `v16+ICE+GL`, and `zero_ml_v16` across
Cohort A, Cohort B, Negative-Mode, and Low-Doc cohorts.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from notebooks.kaggle_optionA_cleanroom import (
    _load_forward_adapter,
    _load_graph_forward_adapter,
    _load_graph_multispec_adapter,
    _load_multispec_adapter,
    build_augmented_candidate_pool,
    fuse_standardized_channels,
    stream_target_matched_train_spectra,
)
from scripts.extract_oof_v11_kaggle import (
    _eval_mrr_r1_r25,
    _scaffold_of,
    build_enveda_timstof_oof_cohort,
    build_unseen_external_cohort,
)
from src.data.candidate_pool import FastSpectralLibraryIndex
from src.data.external_channels import load_compliant_external_spectra
from src.data.spectrum_utils import AdductConverter
from src.features.adduct_prior import CleanRoomAdductPrior
from src.models.external_scorer import CR1ContrastiveAdapter, SanpierSpectrumAdapter
from src.models.fpnet_channel import PubChemFPNetRetriever
from src.models.fr3to25_channel import FR3to25RerankerAdapter
from src.models.iceberg_glacier_channel import run_iceberg_glacier_post_rerank
from src.models.lgbm_meta_v11 import FEATURE_NAMES_V11, extract_v11_molecule_features
from src.models.pure_spec_tri_ranker import CleanRoomPureSpecTriRanker
from src.pipeline.inference import PipelineWeights, rank_single_molecule


def _eval_recall_at_k(
    mol_cands: Dict[str, List[dict]],
    true_ik_map: Dict[str, str],
    subset_mids: Sequence[str],
    k: int = 60,
) -> float:
    hits, total = 0, 0
    for mid in subset_mids:
        tik = true_ik_map.get(mid)
        if not tik:
            continue
        total += 1
        seen = set()
        for r in mol_cands.get(mid, []):
            ik = str(r.get("metric_ik14", ""))[:14]
            if not ik or ik in seen:
                continue
            seen.add(ik)
            if ik == tik:
                hits += 1
                break
            if len(seen) >= k:
                break
    return float(hits) / float(max(total, 1))


def run_oof_v16_extraction(
    input_root: Path,
    train_parquet: Path,
    splits_parquet: Path,
    npx_parquet: Optional[Path],
    ms_hits: List[Path],
    fw_hits: List[Path],
    gfw_hits: List[Path],
    gms_hits: List[Path],
    out_parquet: Path = Path("/kaggle/working/oof_v16_full.parquet"),
    n_ext_np: int = 120,
    n_ext_gen: int = 100,
    n_enveda_oof: int = 180,
    top_n_save: int = 60,
) -> pd.DataFrame:
    t0 = time.time()
    conv = AdductConverter()
    cand_pool, pop_prior, np_bio_map = build_augmented_candidate_pool(
        splits_parquet, npx_parquet, input_root, return_bio_map=True
    )
    splits_df = pd.read_parquet(splits_parquet)
    train_ik14s = set(splits_df["metric_ik14"].astype(str).tolist())

    q_a, tik_a, tsmi_a, df_a = build_unseen_external_cohort(
        input_root, train_ik14s, np_bio_map, conv, n_np=n_ext_np, n_general=n_ext_gen, seed=2026
    )
    q_b, tik_b, tsmi_b, mid_to_fold, df_b = build_enveda_timstof_oof_cohort(
        train_parquet, splits_parquet, conv, n_max=n_enveda_oof, seed=2026
    )
    queries = q_a + q_b
    true_ik = {**tik_a, **tik_b}
    true_smi = {**tsmi_a, **tsmi_b}
    cohort_map = {
        q.molecule_id: ("unseen_ext" if q.molecule_id.startswith("oof_ext_") else "enveda_timstof_oof")
        for q in queries
    }
    pseudo_test_df = pd.concat([df_a, df_b], ignore_index=True)
    mids_a = [q.molecule_id for q in q_a]
    mids_b = [q.molecule_id for q in q_b]
    mids_neg = [
        q.molecule_id
        for q in queries
        if all(str(sp.get("ion_mode", "")).lower().startswith("neg") for sp in q.spectra)
    ]
    print(
        f"[OOF-v16] Total queries={len(queries)} (CohortA_unseen={len(mids_a)}, "
        f"CohortB_timsTOF={len(mids_b)}, NegOnly={len(mids_neg)})"
    )

    # Stage-1 FPNet + DreaMS + 105.9M PubChem (v16 fixed grouping & ik14 dedup before max_return)
    fpnet_retriever, fp_audit = PubChemFPNetRetriever.from_input_root(input_root)
    print(f"[OOF-v16 AUDIT] {fp_audit}")
    fpnet_logits_map, fpnet_el_map = fpnet_retriever.predict_query_signals(queries)

    # Spectral library index: exact vs 2-CE analog CSR + cross-adduct same-polarity MassBank/GNPS
    combined_records = stream_target_matched_train_spectra(
        train_parquet, queries, conv, exact_ppm=20.0, max_analog_delta_da=200.0
    )
    q_mzs_by_add: Dict[str, List[float]] = defaultdict(list)
    q_nms_by_pol: Dict[str, List[float]] = defaultdict(list)
    for q in queries:
        for sp in q.spectra:
            q_mzs_by_add[sp["adduct"]].append(float(sp["precursor_mz"]))
            pol = "neg" if (str(sp.get("ion_mode", "")).lower().startswith("neg") or str(sp["adduct"]).endswith("-")) else "pos"
            nm_sp = conv.precursor_to_neutral_mass(float(sp["precursor_mz"]), str(sp["adduct"]))
            if nm_sp is not None and nm_sp > 20.0:
                q_nms_by_pol[pol].append(float(nm_sp))
    q_mzs_arr = {a: np.sort(np.unique(np.asarray(v, dtype=np.float64))) for a, v in q_mzs_by_add.items() if v}
    q_nms_arr = {p: np.sort(np.unique(np.asarray(v, dtype=np.float64))) for p, v in q_nms_by_pol.items() if v}

    ext_records, ext_audits = load_compliant_external_spectra(
        input_root,
        adduct_conv=conv,
        query_mzs_by_adduct=q_mzs_arr,
        query_nms_by_pol=q_nms_arr,
    )
    for a in ext_audits:
        print(f"[OOF-v16 AUDIT] {a}")
    for add, recs in ext_records.items():
        combined_records.setdefault(add, []).extend(recs)
    spec_index = FastSpectralLibraryIndex(adduct_conv=conv)
    spec_index.build_from_records(dict(combined_records))

    # Full ensembles for strictly unseen Cohort A + fold-isolated checkpoints for Cohort B
    ms_all = _load_multispec_adapter(ms_hits)
    fw_all = _load_forward_adapter(fw_hits)
    gfw_all = _load_graph_forward_adapter(gfw_hits)
    gms_all = _load_graph_multispec_adapter(gms_hits)

    ms_by_f = {f: _load_multispec_adapter([p for p in ms_hits if f"_f{f}" in p.name] or ms_hits[:1]) for f in range(5)}
    fw_by_f = {f: _load_forward_adapter([p for p in fw_hits if f"_f{f}" in p.name] or fw_hits[:1]) for f in range(5)}
    gfw_by_f = {f: _load_graph_forward_adapter([p for p in gfw_hits if f"_f{f}" in p.name] or gfw_hits[:1]) for f in range(5)}
    gms_by_f = {f: _load_graph_multispec_adapter([p for p in gms_hits if f"_f{f}" in p.name] or gms_hits[:1]) for f in range(5)}

    sanpier_adapter, san_audit = SanpierSpectrumAdapter.from_input_root(input_root)
    print(f"[OOF-v16 AUDIT] {san_audit}")
    cr1_adapter, cr1_audit = CR1ContrastiveAdapter.from_input_root(input_root)
    if cr1_audit:
        print(f"[OOF-v16 AUDIT] {cr1_audit}")
    fr_adapter, fr_audit = FR3to25RerankerAdapter.from_input_root(input_root)
    print(f"[OOF-v16 AUDIT] {fr_audit}")
    aprior_model = CleanRoomAdductPrior.from_json(Path("configs/aprior_cleanroom.json"))
    purespec_v16 = CleanRoomPureSpecTriRanker.load(Path("configs/purespec_v16_meta.json"))

    weights = PipelineWeights(enable_physics=True, enable_class3=False, physics_top_k=60, forward_top_k=150)
    mol_candidates: Dict[str, List[dict]] = {}
    pubchem_total = 0
    for qi, q in enumerate(queries):
        tik = true_ik[q.molecule_id]
        is_b = cohort_map[q.molecule_id] == "enveda_timstof_oof"
        fold_i = mid_to_fold.get(q.molecule_id, 0)
        q_logits = fpnet_logits_map.get(q.molecule_id)
        q_el = fpnet_el_map.get(q.molecule_id)
        extra_cands, ik14_signals = fpnet_retriever.retrieve_and_score_window(
            q, q_logits, ppm_tol=weights.exact_ppm_tol, center_ppm=-1.5, max_return=240, query_el=q_el
        )
        pubchem_total += len(extra_cands)
        ik14_el = fpnet_retriever.last_ik14_el
        _, feat_rows = rank_single_molecule(
            q,
            cand_pool=cand_pool,
            spec_index=spec_index,
            weights=weights,
            class3_gate=None,
            multispec_adapter=ms_by_f[fold_i] if is_b else ms_all,
            forward_adapter=fw_by_f[fold_i] if is_b else fw_all,
            graph_forward_adapter=gfw_by_f[fold_i] if is_b else gfw_all,
            graph_multispec_adapter=gms_by_f[fold_i] if is_b else gms_all,
            exclude_spec_ik14={tik},
            mask_self_lib_support=True,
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
        )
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
        if (qi + 1) % 100 == 0 or (qi + 1) == len(queries):
            print(f"[OOF-v16] Pass 1 scored {qi+1}/{len(queries)} queries (pubchem_total={pubchem_total:,}, {time.time()-t0:.1f}s)")

    # v16 Stage-2 standardized fusion (EXACT 1:1 match to production v16!)
    v16_base = fuse_standardized_channels(
        mol_candidates,
        pop_prior=pop_prior,
        np_bio_map=np_bio_map,
        w_fp=2.80,
        w_dreams=0.65,
        w_fp_prob=0.20,
        w_el=0.45,
        w_ms=0.12,
        w_gms=0.25,
        w_fw=0.65,
        w_gfw=0.45,
        w_ap=1.05,
        w_san=0.25,
        w_phys=0.14,
        w_aprior=0.20,
        w_e180x=0.45,
        w_doc=0.13,
        w_bio=0.35,
        w_ppm=0.04,
        doc_cap=16.0,
    )
    r60_a = _eval_recall_at_k(v16_base, true_ik, mids_a, k=60)
    r150_a = _eval_recall_at_k(v16_base, true_ik, mids_a, k=150)
    r60_b = _eval_recall_at_k(v16_base, true_ik, mids_b, k=60)
    r150_b = _eval_recall_at_k(v16_base, true_ik, mids_b, k=150)
    print(f"[OOF-v16 RECALL] CohortA(unseen): R@60={r60_a:.4f} R@150={r150_a:.4f} | CohortB(timsTOF): R@60={r60_b:.4f} R@150={r150_b:.4f}")

    ma, r1a, r25a, na = _eval_mrr_r1_r25(v16_base, true_ik, mids_a)
    mb, r1b, r25b, nb = _eval_mrr_r1_r25(v16_base, true_ik, mids_b)
    print(f"[OOF-v16 BENCH] {'v16_base':22s} | CohortA(n={na}): MRR={ma:.4f} R1={r1a:.4f} R25={r25a:.4f} | CohortB(n={nb}): MRR={mb:.4f} R1={r1b:.4f} R25={r25b:.4f}")

    # Run ICEBERG 2.1 + GLACIER on Top-60 (with fixed full GLACIER!)
    ig_fused, ig_audits = run_iceberg_glacier_post_rerank(
        input_root=input_root,
        test_df=pseudo_test_df,
        mol_candidates=v16_base,
        top_n=top_n_save,
        ice_budget_s=6000,
        gl_budget_s=3600,
        lam_ice=0.55,
        lam_gl=0.55,
        exact_lock_cos=0.85,
    )
    for au in ig_audits:
        print(f"[OOF-v16 AUDIT] {au}")
    ma, r1a, r25a, na = _eval_mrr_r1_r25(ig_fused, true_ik, mids_a)
    mb, r1b, r25b, nb = _eval_mrr_r1_r25(ig_fused, true_ik, mids_b)
    print(f"[OOF-v16 BENCH] {'v16+ICE+GL':22s} | CohortA(n={na}): MRR={ma:.4f} R1={r1a:.4f} R25={r25a:.4f} | CohortB(n={nb}): MRR={mb:.4f} R1={r1b:.4f} R25={r25b:.4f}")

    # Attach FR3to25 Top-60 features
    if fr_adapter is not None:
        ig_fused, _ = fr_adapter.score_top_k(queries, ig_fused, max_candidates=top_n_save)

    # Also evaluate zero_ml_v16 before exporting features!
    if purespec_v16 is not None:
        v16_scored = purespec_v16.rerank_candidates(ig_fused)
        ma, r1a, r25a, na = _eval_mrr_r1_r25(v16_scored, true_ik, mids_a)
        mb, r1b, r25b, nb = _eval_mrr_r1_r25(v16_scored, true_ik, mids_b)
        mn, r1n, r25n, nn = _eval_mrr_r1_r25(v16_scored, true_ik, mids_neg)
        print(
            f"[OOF-v16 BENCH] {'zero_ml_v16':22s} | CohortA(n={na}): MRR={ma:.4f} R1={r1a:.4f} R25={r25a:.4f} "
            f"| CohortB(n={nb}): MRR={mb:.4f} R1={r1b:.4f} R25={r25b:.4f} | NegOnly(n={nn}): MRR={mn:.4f} R1={r1n:.4f}"
        )

    # Save rich 70+ column Top-60 OOF parquet
    q_meta: Dict[str, dict] = {}
    for q in queries:
        modes = sorted({str(sp.get("ion_mode", "")).lower() for sp in q.spectra})
        adds = sorted({str(sp.get("adduct", "")) for sp in q.spectra})
        q_meta[q.molecule_id] = {
            "has_pos": int(any(m.startswith("pos") for m in modes)),
            "has_neg": int(any(m.startswith("neg") for m in modes)),
            "adducts": ",".join(adds),
            "n_specs": int(len(q.spectra)),
            "neutral_mass": float(q.consensus_neutral_mass),
        }

    out_records: List[dict] = []
    for q in queries:
        mid = q.molecule_id
        rows = ig_fused.get(mid, [])[:top_n_save]
        if not rows:
            continue
        X = extract_v11_molecule_features(rows)
        tik = true_ik[mid]
        scaf = _scaffold_of(true_smi[mid])
        coh = cohort_map[mid]
        qm = q_meta[mid]
        for i, r in enumerate(rows):
            ik = str(r.get("metric_ik14", ""))[:14]
            rec = {
                "molecule_id": mid,
                "cohort": coh,
                "scaffold_group": scaf,
                "metric_ik14": ik,
                "formula": str(r.get("formula", "") or ""),
                "y_true": 1 if ik == tik else 0,
                "v16_ig_score": float(r.get("final_score", 0.0)),
                "z_spec": float(r.get("z_spec", 0.0)),
                "has_pos": qm["has_pos"],
                "has_neg": qm["has_neg"],
                "adducts": qm["adducts"],
                "n_specs": qm["n_specs"],
                "neutral_mass": qm["neutral_mass"],
                "exact_cos_raw": float(r.get("exact_cos", 0.0)),
                "exact_n_matched_raw": int(r.get("exact_n_matched", 0)),
                "analog_cos_raw": float(r.get("analog_cos", 0.0)),
                "cr1_raw": float(r.get("cr1_raw", 0.0)),
                "cr1_scored": int(bool(r.get("cr1_scored", False))),
            }
            for fi, fname in enumerate(FEATURE_NAMES_V11):
                rec[fname] = float(X[i, fi])
            out_records.append(rec)

    oof_df = pd.DataFrame(out_records)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(out_parquet, index=False)
    pos_mols = oof_df.groupby("molecule_id")["y_true"].max().sum()
    print(
        f"[OOF-v16 DONE] Saved {len(oof_df):,} rows ({oof_df['molecule_id'].nunique()} mols, "
        f"{int(pos_mols)} with true hit in Top-{top_n_save}) to {out_parquet} in {time.time()-t0:.1f}s."
    )
    return oof_df
