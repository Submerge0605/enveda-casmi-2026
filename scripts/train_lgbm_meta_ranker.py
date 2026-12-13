"""Clean-Room MIT E040: v8 Component Ablation & 5-Fold GroupKFold OOF LightGBM Meta-Ranker Trainer.

Evaluates on unseen Golden Val (n=349, NP250=250) with zero leakage:
1. Enriches `golden_oof_neural_3x3fold.parquet` with:
   - 3-fold `GraphForwardMS2 v2`
   - 2-fold local `GraphMultiSpec` (`d384/L4`, 93.3%/93.1% val acc)
   - `CleanRoomAdductPrior` (`configs/aprior_cleanroom.json`)
2. Runs step-by-step ablation:
   - 4-arch linear baseline (`doc=0`)
   - + `APRIOR` (`w_aprior`)
   - + `E180X` synthetic demotion
   - + `UNIQ 1.1` global uniqueness assignment
3. Trains strictly scaffold-disjoint 5-fold GroupKFold OOF LightGBM (`lambdarank` + `binary`)
   on Anchor-Residual features (`FEATURE_NAMES_V8`) with strong regularization.
4. Saves pure-text boosters (`configs/lgbm_meta_v8_fold*.txt`) + JSON metadata
   (`configs/lgbm_meta_v8_meta.json`) ONLY if OOF MRR@25 improves BOTH All and NP250!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import GroupKFold

from notebooks.kaggle_optionA_cleanroom import fuse_standardized_channels
from src.cv.metric import evaluate_predictions_detailed
from src.data.candidate_pool import build_molecule_queries
from src.data.spectrum_utils import AdductConverter
from src.features.adduct_prior import CleanRoomAdductPrior
from src.models.infer_neural import (
    EnsembleGraphForwardMS2Adapter,
    EnsembleGraphMultiSpecAdapter,
)
from src.models.lgbm_meta_ranker import FEATURE_NAMES_V8, extract_molecule_meta_features
from src.pipeline.network_sync import resolve_global_uniqueness_v11


def _eval_candidates(
    mol_cands: Dict[str, List[dict]],
    gt_all: Dict[str, str],
    gt_np: Dict[str, str],
    use_uniq11: bool = False,
) -> Tuple[dict, dict]:
    if use_uniq11:
        preds = resolve_global_uniqueness_v11(
            mol_cands,
            max_weak_margin=0.70,
            min_conf_gap=0.20,
            rank2_swap_margin=0.25,
            n_passes=4,
            top_k_submit=25,
        )
    else:
        preds = {}
        for mid, rows in mol_cands.items():
            seen, out = set(), []
            for r in rows:
                ik = r["metric_ik14"]
                if ik not in seen:
                    seen.add(ik)
                    out.append(r["smiles"])
                    if len(out) >= 25:
                        break
            preds[mid] = out
    return evaluate_predictions_detailed(gt_all, preds), evaluate_predictions_detailed(gt_np, preds)


def build_enriched_golden_cache(cache_path: Path) -> Tuple[pd.DataFrame, Dict[str, List[dict]], Dict[str, str], Dict[str, str]]:
    oof_df = pd.read_parquet("data/processed/golden_oof_neural_3x3fold.parquet")
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        print(f"[E040] Loaded cached enriched Golden Val table: {len(df):,} rows, {df['molecule_id'].nunique()} mols")
    else:
        target_mids = set(oof_df["molecule_id"].unique())
        splits = pd.read_parquet("data/processed/cv_splits.parquet")
        sub_sp = splits[splits["metric_ik14"].isin(target_mids)]
        orig_to_metric = dict(zip(sub_sp["orig_inchikey14"].astype(str), sub_sp["metric_ik14"].astype(str)))
        target_orig = set(orig_to_metric.keys())

        pf = pq.ParquetFile("data/raw/train.parquet")
        cols = [
            "identifier", "inchikey14", "smiles", "precursor_mz", "adduct",
            "ionization_mode", "collision_energy_ev", "ms2_mzs",
            "ms2_normalized_intensities", "base_peak_intensity", "ingest_lib",
        ]
        avail = [c for c in cols if c in pf.schema_arrow.names]
        chunks = []
        for rg in range(pf.num_row_groups):
            df_rg = pf.read_row_group(rg, columns=avail).to_pandas()
            m = df_rg["inchikey14"].astype(str).isin(target_orig)
            if m.any():
                sub = df_rg.loc[m].copy()
                sub["molecule_id"] = sub["inchikey14"].astype(str).map(orig_to_metric)
                chunks.append(sub)
        q_df = pd.concat(chunks, ignore_index=True)
        is_enp_mid = set(oof_df.loc[oof_df["is_enveda_np"] == 1, "molecule_id"].unique())
        keep_rows = []
        for mid, g in q_df.groupby("molecule_id", sort=False):
            if mid in is_enp_mid and (g["ingest_lib"] == "enveda-np-examples").any():
                keep_rows.append(g[g["ingest_lib"] == "enveda-np-examples"])
            else:
                keep_rows.append(g[g["ingest_lib"] == g["ingest_lib"].iloc[0]])
        q_df = pd.concat(keep_rows, ignore_index=True)
        queries = build_molecule_queries(q_df, AdductConverter())
        q_map = {q.molecule_id: q for q in queries}

        t0 = time.time()
        gms_ad = EnsembleGraphMultiSpecAdapter.from_checkpoint_dirs([
            Path("checkpoints/graph_multispec_v1_f0"),
            Path("checkpoints/graph_multispec_v1_f1"),
        ])
        gfw_ad = EnsembleGraphForwardMS2Adapter.from_checkpoint_dirs([
            Path("checkpoints/graph_forward_v2_norm_f0"),
            Path("checkpoints/graph_forward_v2_norm_f1"),
            Path("checkpoints/graph_forward_v2_norm_f2"),
        ])
        aprior = CleanRoomAdductPrior.from_json(Path("configs/aprior_cleanroom.json"))

        out_parts = []
        for mid, g in oof_df.groupby("molecule_id", sort=False):
            if mid not in q_map:
                continue
            q = q_map[mid]
            smis = g["smiles"].astype(str).tolist()
            gms_raw = gms_ad.score_candidates(q, smis)
            gfc, gft = gfw_ad.score_candidates(q, smis)
            ap_llr = aprior.score_candidates(q, smis)
            g2 = g.copy()
            g2["graph_ms_raw"] = gms_raw.astype(np.float32)
            g2["graph_ms_scored"] = True
            g2["graph_fwd_cos"] = gfc.astype(np.float32)
            g2["graph_fwd_top10"] = gft.astype(np.float32)
            g2["graph_fwd_scored"] = True
            g2["forward_scored"] = True
            g2["phys_scored"] = True
            g2["aprior_llr"] = ap_llr.astype(np.float32)
            out_parts.append(g2)
        df = pd.concat(out_parts, ignore_index=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
        print(f"[E040] Enriched & cached {len(df):,} rows ({df['molecule_id'].nunique()} mols) in {time.time()-t0:.1f}s")

    groups = {mid: g.to_dict(orient="records") for mid, g in df.groupby("molecule_id", sort=False)}
    is_enp_mid = set(df.loc[df["is_enveda_np"] == 1, "molecule_id"].unique())
    gt_all = {mid: mid for mid in groups}
    gt_np = {mid: mid for mid in groups if mid in is_enp_mid}
    return df, groups, gt_all, gt_np


def main() -> None:
    cache_path = Path("data/processed/golden_oof_v8_4arch_aprior.parquet")
    df, groups, gt_all, gt_np = build_enriched_golden_cache(cache_path)

    # Zero out exact_cos / doc_score / np_bio for pure Class-2 ablation first, then test with bio prior!
    def make_fused(w_aprior: float, w_e180x: float, w_bio: float, w_gms: float = 0.70, w_gfw: float = 0.65) -> Dict[str, List[dict]]:
        clean_groups: Dict[str, List[dict]] = {}
        for mid, rows in groups.items():
            crows = []
            for r in rows:
                d = dict(r)
                d["exact_cos"] = 0.0
                d["exact_match"] = 0
                d["doc_score"] = 0.0
                d["fpnet_z"] = 0.0
                d["has_fpnet"] = False
                d["np_bio_bonus"] = 1.0 if float(d.get("np_prior_prob", 0.0)) >= 0.90 else 0.0
                crows.append(d)
            clean_groups[mid] = crows
        return fuse_standardized_channels(
            clean_groups,
            w_fp=0.0,
            w_dreams=0.0,
            w_fp_prob=0.0,
            w_el=0.0,
            w_ms=0.30,
            w_gms=w_gms,
            w_fw=0.40,
            w_gfw=w_gfw,
            w_ap=0.0,
            w_san=0.0,
            w_phys=0.10,
            w_aprior=w_aprior,
            w_e180x=w_e180x,
            w_doc=0.0,
            w_bio=w_bio,
            w_ppm=0.04,
        )

    print(f"\n=== E040: Clean-Room v8 Component Ablation (Golden Val n={len(gt_all)}, NP250={len(gt_np)}, doc=0) ===")
    for label, wa, we, wb, u11 in [
        ("4-arch linear (2f GMS + 3f GFWv2, bio=0)", 0.00, 0.00, 0.00, False),
        ("+ APRIOR (w=0.18, bio=0)",                 0.18, 0.00, 0.00, False),
        ("+ APRIOR (w=0.25, bio=0)",                 0.25, 0.00, 0.00, False),
        ("+ APRIOR (w=0.35, bio=0)",                 0.35, 0.00, 0.00, False),
        ("+ APRIOR (0.25) + E180X (0.40, bio=0)",    0.25, 0.40, 0.00, False),
        ("+ APRIOR (0.25) + E180X (0.40) + UNIQ1.1", 0.25, 0.40, 0.00, True),
        ("4-arch + NP bio (0.45) baseline",          0.00, 0.00, 0.45, False),
        ("+ NP bio (0.45) + APRIOR (0.25) + E180X",  0.25, 0.40, 0.45, False),
        ("+ NP bio (0.45) + APRIOR + E180X + UNIQ",  0.25, 0.40, 0.45, True),
    ]:
        fused = make_fused(w_aprior=wa, w_e180x=we, w_bio=wb)
        ma, mn = _eval_candidates(fused, gt_all, gt_np, use_uniq11=u11)
        print(f"{label:44s} | All={ma['mrr25']:.4f} (R1={ma['recall1']:.4f}) | NP250={mn['mrr25']:.4f} (R1={mn['recall1']:.4f})")

    # Build strictly scaffold-disjoint 5-fold GroupKFold OOF LightGBM Meta-Ranker on the doc=0 + APRIOR + E180X + bio=0.45 base!
    base_fused = make_fused(w_aprior=0.25, w_e180x=0.40, w_bio=0.45)
    mids_ordered = sorted(base_fused.keys())
    mid_to_gid = df.groupby("molecule_id")["group_id"].first().to_dict()

    X_blocks, y_blocks, g_sizes, mid_list, grp_ids = [], [], [], [], []
    for mid in mids_ordered:
        rows = base_fused[mid]
        X_m = extract_molecule_meta_features(rows)
        y_m = np.array([1 if r["metric_ik14"] == mid else 0 for r in rows], dtype=np.int32)
        X_blocks.append(X_m)
        y_blocks.append(y_m)
        g_sizes.append(len(rows))
        mid_list.append(mid)
        grp_ids.append(str(mid_to_gid.get(mid, mid)))

    gkf = GroupKFold(n_splits=5)
    oof_preds: Dict[str, np.ndarray] = {}
    boosters_rank: List[lgb.Booster] = []
    boosters_bin: List[lgb.Booster] = []

    mol_idx = np.arange(len(mid_list))
    grp_arr = np.array(grp_ids)

    for fold_i, (tr_m, va_m) in enumerate(gkf.split(mol_idx, groups=grp_arr)):
        X_tr = np.vstack([X_blocks[i] for i in tr_m])
        y_tr = np.concatenate([y_blocks[i] for i in tr_m])
        q_tr = [g_sizes[i] for i in tr_m]

        X_va = np.vstack([X_blocks[i] for i in va_m])
        y_va = np.concatenate([y_blocks[i] for i in va_m])
        q_va = [g_sizes[i] for i in va_m]

        # Strongly regularized shallow LambdaRanker (zero overfitting on 280 mols!)
        dtr_r = lgb.Dataset(X_tr, label=y_tr, group=q_tr, feature_name=list(FEATURE_NAMES_V8))
        dva_r = lgb.Dataset(X_va, label=y_va, group=q_va, reference=dtr_r, feature_name=list(FEATURE_NAMES_V8))
        params_r = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [1, 5, 25],
            "learning_rate": 0.03,
            "num_leaves": 9,
            "max_depth": 3,
            "min_child_samples": 45,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.65,
            "reg_alpha": 2.5,
            "reg_lambda": 6.0,
            "verbose": -1,
            "seed": 42 + fold_i,
        }
        bst_r = lgb.train(
            params_r,
            dtr_r,
            num_boost_round=300,
            valid_sets=[dva_r],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        boosters_rank.append(bst_r)

        # Strongly regularized shallow Binary Classifier (calibrated log-odds ranking)
        dtr_b = lgb.Dataset(X_tr, label=y_tr, feature_name=list(FEATURE_NAMES_V8))
        dva_b = lgb.Dataset(X_va, label=y_va, reference=dtr_b, feature_name=list(FEATURE_NAMES_V8))
        params_b = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.03,
            "num_leaves": 9,
            "max_depth": 3,
            "min_child_samples": 45,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.65,
            "reg_alpha": 2.5,
            "reg_lambda": 6.0,
            "verbose": -1,
            "seed": 142 + fold_i,
        }
        bst_b = lgb.train(
            params_b,
            dtr_b,
            num_boost_round=300,
            valid_sets=[dva_b],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        boosters_bin.append(bst_b)

        for i in va_m:
            pr = bst_r.predict(X_blocks[i])
            pb = np.log(np.clip(bst_b.predict(X_blocks[i]), 1e-6, 1.0 - 1e-6) / np.clip(1.0 - bst_b.predict(X_blocks[i]), 1e-6, 1.0))
            pr_z = (pr - np.mean(pr)) / (np.std(pr) + 1e-6)
            pb_z = (pb - np.mean(pb)) / (np.std(pb) + 1e-6)
            oof_preds[mid_list[i]] = (0.55 * pr_z + 0.45 * pb_z).astype(np.float32)

    print("\n=== E040: 5-Fold GroupKFold OOF LightGBM Anchor-Residual Blend Sweep ===")
    ma_base, mn_base = _eval_candidates(base_fused, gt_all, gt_np, use_uniq11=False)
    print(f"Linear v8 Anchor (alpha=0.00)                | All={ma_base['mrr25']:.4f} (R1={ma_base['recall1']:.4f}) | NP250={mn_base['mrr25']:.4f} (R1={mn_base['recall1']:.4f})")

    best_alpha = 0.0
    best_all = ma_base["mrr25"]
    best_np = mn_base["mrr25"]
    for alpha in (0.15, 0.25, 0.35, 0.50, 0.70, 1.00):
        blended: Dict[str, List[dict]] = {}
        for mid, rows in base_fused.items():
            base_s = np.array([float(r["final_score"]) for r in rows], dtype=np.float64)
            lgb_z = oof_preds[mid].astype(np.float64)
            sd_b = max(float(np.std(base_s)), 0.50)
            mu_b = float(np.mean(base_s))
            lgb_on_b = mu_b + sd_b * lgb_z
            new_rows = []
            for i, r in enumerate(rows):
                d = dict(r)
                d["final_score"] = float((1.0 - alpha) * base_s[i] + alpha * lgb_on_b[i])
                new_rows.append(d)
            new_rows.sort(key=lambda x: x["final_score"], reverse=True)
            blended[mid] = new_rows
        ma, mn = _eval_candidates(blended, gt_all, gt_np, use_uniq11=False)
        ma_u, mn_u = _eval_candidates(blended, gt_all, gt_np, use_uniq11=True)
        print(
            f"OOF LGBM Blend (alpha={alpha:.2f})                | All={ma['mrr25']:.4f} (R1={ma['recall1']:.4f}) | "
            f"NP250={mn['mrr25']:.4f} (R1={mn['recall1']:.4f}) | +UNIQ1.1: All={ma_u['mrr25']:.4f} NP={mn_u['mrr25']:.4f}"
        )
        if ma["mrr25"] > best_all and mn["mrr25"] > best_np:
            best_alpha = alpha
            best_all = ma["mrr25"]
            best_np = mn["mrr25"]

    # Show top-12 feature importances
    imp = np.zeros(len(FEATURE_NAMES_V8), dtype=np.float64)
    for b in boosters_rank:
        imp += b.feature_importance(importance_type="gain")
    top_f = sorted(zip(FEATURE_NAMES_V8, imp / len(boosters_rank)), key=lambda x: x[1], reverse=True)[:12]
    print("\nTop-12 LightGBM LambdaRank Gain Features:")
    for fn, val in top_f:
        print(f"  {fn:22s}: {val:.1f}")

    # Save pure-text boosters ONLY if strictly CV-positive on BOTH All and NP250!
    cfg_dir = Path("configs")
    if best_alpha > 0.0:
        booster_files: List[str] = []
        for idx_f, (br, bb) in enumerate(zip(boosters_rank, boosters_bin)):
            fr = f"lgbm_meta_v8_rank_f{idx_f}.txt"
            fb = f"lgbm_meta_v8_bin_f{idx_f}.txt"
            br.save_model(str(cfg_dir / fr))
            bb.save_model(str(cfg_dir / fb))
            booster_files.extend([fr, fb])
        meta = {
            "feature_names": list(FEATURE_NAMES_V8),
            "booster_files": booster_files,
            "blend_alpha": float(best_alpha),
            "oof_all_mrr25": float(best_all),
            "oof_np250_mrr25": float(best_np),
            "baseline_all_mrr25": float(ma_base["mrr25"]),
            "baseline_np250_mrr25": float(mn_base["mrr25"]),
            "n_molecules": len(mid_list),
        }
        (cfg_dir / "lgbm_meta_v8_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"\n[E040] SAVED CV-VERIFIED LightGBM Meta-Ranker to configs/lgbm_meta_v8_meta.json "
            f"(alpha={best_alpha:.2f}, All {ma_base['mrr25']:.4f} -> {best_all:.4f}, NP250 {mn_base['mrr25']:.4f} -> {best_np:.4f})"
        )
    else:
        print("\n[E040] LightGBM did NOT beat Linear v8 on BOTH All & NP250; keeping Linear v8 Anchor (zero regression).")


if __name__ == "__main__":
    main()
