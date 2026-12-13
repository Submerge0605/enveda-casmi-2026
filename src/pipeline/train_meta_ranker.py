"""Strict 5-fold GroupKFold OOF training & evaluation for Meta-Ranker (Linear + LightGBM LambdaRank).

Reads the candidate feature parquet exported by `src/pipeline/run_golden_eval.py --export_oof_parquet`
and evaluates:
  1. Pipeline heuristic `final_score` baseline
  2. RegularizedLinearRanker (Submission A: smooth exact-logsumexp listwise ranker)
  3. LGBMMetaRanker (Submission B: shallow regularized LambdaRank)
  4. Calibrated blend (Linear + LGBM)

All evaluations are strictly out-of-fold grouped by connected-component `group_id`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.cv.metric import evaluate_predictions_detailed
from src.models.meta_ranker import (
    LGBMMetaRanker,
    RegularizedLinearRanker,
    add_group_normalized_features,
)

BASE_FEATURE_COLS = [
    "ppm_pen",
    "np_prior_prob",
    "is_enveda180_only",
    "multispec_raw",
    "multispec_z",
    "forward_cos",
    "forward_cos_z",
    "forward_top10",
    "forward_top10_z",
    "phys_cov_int",
    "phys_top10",
    "phys_nl",
    "phys_unexp_major",
]

GROUP_NORM_COLS = [
    "np_prior_prob",
    "multispec_raw",
    "forward_cos",
    "forward_top10",
    "phys_cov_int",
    "phys_top10",
    "phys_nl",
    "phys_unexp_major",
    "ppm_pen",
]


def _score_to_mrr(df: pd.DataFrame, scores: np.ndarray, score_name: str) -> Dict[str, dict]:
    work = df[["molecule_id", "smiles", "metric_ik14", "is_enveda_np"]].copy()
    work["_score"] = scores
    work = work.sort_values(["molecule_id", "_score"], ascending=[True, False], kind="mergesort")

    preds: Dict[str, List[str]] = {}
    gt_all: Dict[str, str] = {}
    gt_enp: Dict[str, str] = {}
    for mid, sub in work.groupby("molecule_id", sort=False):
        seen = set()
        ranked = []
        for ik, smi in zip(sub["metric_ik14"], sub["smiles"]):
            if ik not in seen:
                seen.add(ik)
                ranked.append(smi)
                if len(ranked) >= 25:
                    break
        preds[mid] = ranked
        gt_all[mid] = mid
        if int(sub["is_enveda_np"].iloc[0]) == 1:
            gt_enp[mid] = mid

    return {
        "name": score_name,
        "all": evaluate_predictions_detailed(gt_all, preds),
        "enveda_np250": evaluate_predictions_detailed(gt_enp, preds) if gt_enp else {},
    }


def run_oof_meta_ranker(
    oof_parquet: Path,
    out_json: Path = Path("state/meta_ranker_oof.json"),
    linear_out: Path = Path("state/meta_ranker_linear.json"),
    n_splits: int = 5,
    no_e180: bool = False,
) -> dict:
    df = pd.read_parquet(oof_parquet).reset_index(drop=True)
    # Keep only active features that have non-trivial variance
    base_cols = [c for c in BASE_FEATURE_COLS if not (no_e180 and c == "is_enveda180_only")]
    active_raw = [c for c in base_cols if c in df.columns and float(df[c].std()) > 1e-8]
    active_norm_src = [c for c in GROUP_NORM_COLS if c in active_raw]

    df_feat, norm_cols = add_group_normalized_features(df, group_col="molecule_id", score_cols=active_norm_src)
    feature_cols: List[str] = active_raw + norm_cols

    # Strict connected-component GroupKFold
    gkf = GroupKFold(n_splits=n_splits)
    folds = np.zeros(len(df_feat), dtype=np.int32)
    for f_idx, (_, va_idx) in enumerate(gkf.split(df_feat, df_feat["is_target"], groups=df_feat["group_id"])):
        folds[va_idx] = f_idx
    df_feat["meta_fold"] = folds

    # 1. Baseline heuristic score
    res_base = _score_to_mrr(df_feat, df_feat["final_score"].to_numpy(dtype=np.float32), "Pipeline_Heuristic")

    # 2. Strict OOF RegularizedLinearRanker (sweeping conservative L2 strength)
    best_lin_l2 = 1.0
    best_lin_mrr = -1.0
    best_lin_oof = np.zeros(len(df_feat), dtype=np.float32)
    for l2 in (0.1, 0.5, 2.0, 5.0):
        oof_lin = np.zeros(len(df_feat), dtype=np.float32)
        for f in range(n_splits):
            tr_m = df_feat["meta_fold"] != f
            va_m = df_feat["meta_fold"] == f
            ranker = RegularizedLinearRanker(l2_reg=l2)
            ranker.fit(df_feat.loc[tr_m], feature_cols, group_col="molecule_id", label_col="is_target")
            oof_lin[va_m.to_numpy()] = ranker.predict(df_feat.loc[va_m])
        m_lin = _score_to_mrr(df_feat, oof_lin, f"Linear_L2_{l2}")
        if m_lin["all"]["mrr25"] > best_lin_mrr:
            best_lin_mrr = m_lin["all"]["mrr25"]
            best_lin_l2 = l2
            best_lin_oof = oof_lin

    res_lin = _score_to_mrr(df_feat, best_lin_oof, f"OOF_LinearRanker_L2_{best_lin_l2}")

    # Fit full linear ranker for downstream deployment
    full_linear = RegularizedLinearRanker(l2_reg=best_lin_l2).fit(
        df_feat, feature_cols, group_col="molecule_id", label_col="is_target"
    )
    linear_out.parent.mkdir(parents=True, exist_ok=True)
    with open(linear_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "l2_reg": best_lin_l2,
                "feature_cols": full_linear.feature_cols_,
                "weights": full_linear.weights_.tolist(),
                "mean": full_linear.mean_.tolist(),
                "std": full_linear.std_.tolist(),
            },
            f,
            indent=2,
        )

    # 3. Strict OOF LGBMMetaRanker
    lgbm_ranker = LGBMMetaRanker(num_boost_round=400)
    oof_lgbm = lgbm_ranker.fit_oof(
        df_feat,
        feature_cols=feature_cols,
        fold_col="meta_fold",
        group_col="molecule_id",
        label_col="is_target",
    )
    res_lgbm = _score_to_mrr(df_feat, oof_lgbm, "OOF_LGBMLambdaRank")

    # 4. Calibrated per-molecule z-score blend (65% Linear + 35% LGBM)
    blend_df = pd.DataFrame(
        {"molecule_id": df_feat["molecule_id"], "lin": best_lin_oof, "lgb": oof_lgbm}
    )
    g = blend_df.groupby("molecule_id", sort=False)
    lin_z = (blend_df["lin"] - g["lin"].transform("mean")) / (g["lin"].transform("std").fillna(0.0) + 1e-6)
    lgb_z = (blend_df["lgb"] - g["lgb"].transform("mean")) / (g["lgb"].transform("std").fillna(0.0) + 1e-6)
    oof_blend = (0.65 * lin_z + 0.35 * lgb_z).to_numpy(dtype=np.float32)
    res_blend = _score_to_mrr(df_feat, oof_blend, "OOF_Blend_65Lin_35LGB")

    summary = {
        "n_rows": int(len(df_feat)),
        "n_molecules": int(df_feat["molecule_id"].nunique()),
        "n_features": len(feature_cols),
        "active_raw_features": active_raw,
        "best_linear_l2": best_lin_l2,
        "results": {
            "heuristic": res_base,
            "linear_oof": res_lin,
            "lgbm_oof": res_lgbm,
            "blend_oof": res_blend,
        },
        "top_linear_weights": sorted(
            [(c, round(float(w), 4)) for c, w in zip(full_linear.feature_cols_, full_linear.weights_)],
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:15],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== STRICT 5-FOLD GROUPKFOLD OOF META-RANKER SUMMARY ===")
    for key in ("heuristic", "linear_oof", "lgbm_oof", "blend_oof"):
        r = summary["results"][key]
        enp_mrr = r["enveda_np250"].get("mrr25", 0.0)
        print(
            f"{r['name']:28s} | All MRR@25={r['all']['mrr25']:.4f} "
            f"(R@1={r['all']['recall1']:.4f}, R@25={r['all']['recall25']:.4f}) | NP250={enp_mrr:.4f}"
        )
    print("Top linear weights:", summary["top_linear_weights"][:8])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof_parquet", type=Path, required=True)
    parser.add_argument("--out_json", type=Path, default=Path("state/meta_ranker_oof.json"))
    parser.add_argument("--linear_out", type=Path, default=Path("state/meta_ranker_linear.json"))
    parser.add_argument("--no_e180", action="store_true", help="Drop is_enveda180_only for external PubChem/LOTUS pools")
    args = parser.parse_args()
    run_oof_meta_ranker(args.oof_parquet, args.out_json, args.linear_out, no_e180=args.no_e180)
