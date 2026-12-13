"""Train & cross-validate Clean-Room v11 Full-11-Channel LightGBM LambdaRank + Binary Meta-Ranker.

Strictly scaffold-disjoint 5-fold GroupKFold CV on `oof_v11_full11ch.parquet` extracted on Kaggle GPU
with ALL 11 zero-NIST channels populated (including `FPNet`, `DreaMS`, `PubChem doc_pop`, `np_bio`,
`4 custom neural archs`, `Sanpier+x1full`, `ICEBERG 2.1`, `GLACIER`, `FR3to25`, `APRIOR`).

Evaluates BOTH:
1. Cohort A (`unseen_ext`: 100% unseen MassBank/GNPS molecules absent from train.parquet — zero in-sample bias!)
2. Cohort B (`enveda_timstof_oof`: 5-fold OOF Bruker timsTOF natural products)

Exports pure-text LightGBM boosters (`configs/lgbm_meta_v11_*.txt`) + JSON metadata (`configs/lgbm_meta_v11_meta.json`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.models.lgbm_meta_v11 import FEATURE_NAMES_V11, _z_local


def eval_df_mrr(df: pd.DataFrame, score_col: str) -> Tuple[float, float, float, int]:
    mrrs, r1s, r25s = [], [], []
    for _, grp in df.groupby("molecule_id", sort=False):
        g = grp.sort_values(score_col, ascending=False)
        ys = g["y_true"].to_numpy()
        hits = np.flatnonzero(ys > 0)
        if len(hits) > 0 and hits[0] < 25:
            rk = int(hits[0]) + 1
            mrrs.append(1.0 / rk)
            r1s.append(1.0 if rk == 1 else 0.0)
            r25s.append(1.0)
        else:
            mrrs.append(0.0)
            r1s.append(0.0)
            r25s.append(0.0)
    return float(np.mean(mrrs)), float(np.mean(r1s)), float(np.mean(r25s)), len(mrrs)


def _blend_scores(df: pd.DataFrame, pred_col: str, anchor_col: str, alpha: float) -> np.ndarray:
    out = np.zeros(len(df), dtype=np.float64)
    for _, idxs in df.groupby("molecule_id", sort=False).groups.items():
        pos = df.index.get_indexer(idxs)
        b = df[anchor_col].to_numpy(dtype=np.float64)[pos]
        p = df[pred_col].to_numpy(dtype=np.float64)[pos]
        b_sd = float(np.std(b))
        p_sd = float(np.std(p))
        if b_sd > 1e-6 and p_sd > 1e-6:
            p_al = float(np.mean(b)) + b_sd * ((p - float(np.mean(p))) / p_sd)
            out[pos] = (1.0 - alpha) * b + alpha * p_al
        else:
            out[pos] = b
    return out


DROP_EXACT_V11 = {"exact_cos", "exact_match_log", "has_strong_exact", "fp_cos", "fp_tan"}


def train_v11_meta(
    oof_parquet: Path,
    out_dir: Path = Path("configs"),
    b_sample_weight: float = 0.70,
    blend_alpha: float = 0.50,
    bio_readd_weight: float = 0.22,
) -> dict:
    df = pd.read_parquet(oof_parquet).reset_index(drop=True)
    # Spec+Doc_NoBio (49f): strictly excludes exact_cos (Class-1 safe), np_bio (zero shortcut overfit), & fp_cos/tan (negative on unseen)
    feat_cols = [
        c for c in FEATURE_NAMES_V11
        if c in df.columns and c not in DROP_EXACT_V11 and "bio" not in c and "e180" not in c
    ]
    assert len(feat_cols) == 49, f"Expected 49 Spec+Doc_NoBio features, got {len(feat_cols)}"

    mol_has_pos = df.groupby("molecule_id")["y_true"].max()
    pos_mids = set(mol_has_pos[mol_has_pos > 0].index)

    cohorts_present = sorted(df["cohort"].unique().tolist())
    print(f"[Train-v11] Loaded {len(df):,} rows across {df['molecule_id'].nunique()} mols (pos in Top-40: {len(pos_mids)}), feats={len(feat_cols)}")

    gkf = GroupKFold(n_splits=5)
    mol_fold: Dict[str, int] = {}
    for coh in cohorts_present:
        cm = df[df["cohort"] == coh][["molecule_id", "scaffold_group"]].drop_duplicates("molecule_id").reset_index(drop=True)
        for fi, (_, va_idx) in enumerate(gkf.split(cm, groups=cm["scaffold_group"])):
            for mid in cm.iloc[va_idx]["molecule_id"]:
                mol_fold[str(mid)] = fi

    df["cv_fold"] = df["molecule_id"].map(mol_fold).astype(int)
    X_all = df[feat_cols].to_numpy(dtype=np.float32)

    oof_rank = np.zeros(len(df), dtype=np.float64)
    oof_bin = np.zeros(len(df), dtype=np.float64)
    booster_files: List[str] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    rank_params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [1, 3, 5, 10],
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 35,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.65,
        "reg_alpha": 2.0,
        "reg_lambda": 8.0,
        "verbose": -1,
        "seed": 42,
    }
    bin_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 35,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.65,
        "reg_alpha": 2.0,
        "reg_lambda": 8.0,
        "verbose": -1,
        "seed": 142,
    }

    for fold in range(5):
        tr_mask = (df["cv_fold"] != fold) & df["molecule_id"].isin(pos_mids)
        va_mask = (df["cv_fold"] == fold) & df["molecule_id"].isin(pos_mids)
        eval_mask = df["cv_fold"] == fold

        tr_df = df.loc[tr_mask].sort_values("molecule_id")
        va_df = df.loc[va_mask].sort_values("molecule_id")
        tr_groups = tr_df.groupby("molecule_id", sort=False).size().to_numpy()
        va_groups = va_df.groupby("molecule_id", sort=False).size().to_numpy()
        tr_w = np.where(tr_df["cohort"].to_numpy() == "unseen_ext", 1.0, b_sample_weight).astype(np.float32)
        va_w = np.where(va_df["cohort"].to_numpy() == "unseen_ext", 1.0, b_sample_weight).astype(np.float32)

        dtr_r = lgb.Dataset(tr_df[feat_cols].to_numpy(dtype=np.float32), label=tr_df["y_true"].to_numpy(), group=tr_groups, weight=tr_w, feature_name=feat_cols)
        dva_r = lgb.Dataset(va_df[feat_cols].to_numpy(dtype=np.float32), label=va_df["y_true"].to_numpy(), group=va_groups, weight=va_w, feature_name=feat_cols, reference=dtr_r)
        br = lgb.train(rank_params, dtr_r, num_boost_round=500, valid_sets=[dva_r], callbacks=[lgb.early_stopping(40, verbose=False)])

        dtr_b = lgb.Dataset(tr_df[feat_cols].to_numpy(dtype=np.float32), label=tr_df["y_true"].to_numpy(), weight=tr_w, feature_name=feat_cols)
        dva_b = lgb.Dataset(va_df[feat_cols].to_numpy(dtype=np.float32), label=va_df["y_true"].to_numpy(), weight=va_w, feature_name=feat_cols, reference=dtr_b)
        bb = lgb.train(bin_params, dtr_b, num_boost_round=500, valid_sets=[dva_b], callbacks=[lgb.early_stopping(40, verbose=False)])

        rf_name = f"lgbm_meta_v11_rank_f{fold}.txt"
        bf_name = f"lgbm_meta_v11_bin_f{fold}.txt"
        br.save_model(str(out_dir / rf_name))
        bb.save_model(str(out_dir / bf_name))
        booster_files.extend([rf_name, bf_name])

        oof_rank[eval_mask] = br.predict(X_all[eval_mask])
        p_bin = np.clip(bb.predict(X_all[eval_mask]), 1e-6, 1.0 - 1e-6)
        oof_bin[eval_mask] = np.log(p_bin / (1.0 - p_bin))

    # Reconstruct de-poisoned v11 base + IG for exact OOF blend validation
    s_base = np.zeros(len(df), dtype=np.float64)
    oof_comb = np.zeros(len(df), dtype=np.float64)
    for _, idxs in df.groupby("molecule_id", sort=False).groups.items():
        pos = df.index.get_indexer(idxs)
        zsp = df["z_spec"].to_numpy(dtype=np.float64)[pos]
        sd_z = max(float(np.std(zsp)), 0.55)
        ig = 0.50 * df["ice_z_form"].to_numpy(dtype=np.float64)[pos] + 0.50 * df["gl_z_form"].to_numpy(dtype=np.float64)[pos]
        s_base[pos] = (
            zsp
            + 0.55 * sd_z * ig
            + 0.15 * df["doc_pop_prior"].to_numpy(dtype=np.float64)[pos]
            + 0.22 * df["np_bio_bonus"].to_numpy(dtype=np.float64)[pos]
            + 0.20 * df["aprior_llr"].to_numpy(dtype=np.float64)[pos]
            - 0.45 * df["e180_pen_flag"].to_numpy(dtype=np.float64)[pos]
            - 0.04 * df["ppm_pen"].to_numpy(dtype=np.float64)[pos]
        )
        oof_comb[pos] = 0.55 * _z_local(oof_rank[pos], lo=-4.0, hi=6.0) + 0.45 * _z_local(oof_bin[pos], lo=-4.0, hi=6.0)
    df["clean_base_ig"] = s_base
    df["oof_lgbm_v11"] = oof_comb

    sweep = []
    for alpha in (0.0, 0.30, 0.50, 0.70):
        bl = np.zeros(len(df), dtype=np.float64)
        for _, idxs in df.groupby("molecule_id", sort=False).groups.items():
            pos = df.index.get_indexer(idxs)
            b = df["clean_base_ig"].to_numpy(dtype=np.float64)[pos]
            p = df["oof_lgbm_v11"].to_numpy(dtype=np.float64)[pos]
            bio = df["np_bio_bonus"].to_numpy(dtype=np.float64)[pos]
            b_sd = max(float(np.std(b)), 0.55)
            p_al = float(np.mean(b)) + b_sd * _z_local(p, lo=-4.0, hi=6.0) + bio_readd_weight * bio
            bl[pos] = (1.0 - alpha) * b + alpha * p_al
        df["tmp_blend"] = bl
        ma, r1a, r25a, na = eval_df_mrr(df[df["cohort"] == "unseen_ext"], "tmp_blend")
        mb, r1b, r25b, nb = eval_df_mrr(df[df["cohort"] != "unseen_ext"], "tmp_blend")
        sweep.append({"alpha": alpha, "mrr_A": ma, "r1_A": r1a, "mrr_B": mb, "r1_B": r1b})
        print(f"  alpha={alpha:.2f} | CohortA(unseen,n={na}): MRR={ma:.4f} R1={r1a:.4f} | CohortB(timsTOF,n={nb}): MRR={mb:.4f} R1={r1b:.4f}")

    meta = {
        "version": "v11_spec_doc_nobio_cleanroom",
        "feature_names": feat_cols,
        "booster_files": booster_files,
        "blend_alpha": float(blend_alpha),
        "bio_readd_weight": float(bio_readd_weight),
        "top_n": 40,
        "b_sample_weight": float(b_sample_weight),
        "cv_sweep": sweep,
    }
    meta_path = out_dir / "lgbm_meta_v11_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Train-v11 DONE] Saved {len(booster_files)} boosters + {meta_path} (alpha={blend_alpha:.2f}, feats={len(feat_cols)})")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof_parquet", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, default=Path("configs"))
    ap.add_argument("--b_weight", type=float, default=0.70)
    ap.add_argument("--alpha", type=float, default=0.50)
    args = ap.parse_args()
    train_v11_meta(args.oof_parquet, out_dir=args.out_dir, b_sample_weight=args.b_weight, blend_alpha=args.alpha)
