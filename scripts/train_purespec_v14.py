"""Train & export pure-text Zero-Doc/Bio Pure-Spectral Tri-Ensemble artifacts for Clean-Room v14."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from src.models.pure_spec_tri_ranker import PURE_SPEC_FEATURES_V14


def main() -> None:
    oof_path = Path("artifacts/kaggle_logs_oof_v11_v2/oof_v11_full11ch.parquet")
    out_dir = Path("configs")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(oof_path)
    hit_mols = set(df[df["y_true"] == 1]["molecule_id"])
    df_hit = df[df["molecule_id"].isin(hit_mols)].copy().reset_index(drop=True)
    mol_meta = df_hit.groupby("molecule_id").agg(scaf=("scaffold_group", "first")).reset_index()

    gkf = GroupKFold(n_splits=5)
    mol_to_fold = {}
    for fold, (_, va_i) in enumerate(gkf.split(mol_meta, groups=mol_meta["scaf"])):
        for m in mol_meta.iloc[va_i]["molecule_id"]:
            mol_to_fold[m] = fold
    df_hit["_fold"] = df_hit["molecule_id"].map(mol_to_fold)

    feats = list(PURE_SPEC_FEATURES_V14)
    for fn in feats:
        assert not any(bad in fn.lower() for bad in ("doc", "bio", "exact", "e180")), f"Non-spectral feature: {fn}"

    booster_files = []
    ridge_coefs = []
    ridge_intercepts = []
    gain_acc = np.zeros(len(feats), dtype=np.float64)

    for fold in range(5):
        tr = df_hit[df_hit["_fold"] != fold].sort_values("molecule_id")
        va = df_hit[df_hit["_fold"] == fold].sort_values("molecule_id")
        X_tr = np.nan_to_num(tr[feats].values.astype(np.float32), nan=0.0)
        y_tr = tr["y_true"].values.astype(np.int32)
        w_tr = np.where(tr["cohort"] == "unseen_ext", 1.0, 0.7).astype(np.float32)
        grp_tr = tr.groupby("molecule_id", sort=False).size().values

        X_va = np.nan_to_num(va[feats].values.astype(np.float32), nan=0.0)
        y_va = va["y_true"].values.astype(np.int32)
        grp_va = va.groupby("molecule_id", sort=False).size().values

        m_rank = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            eval_at=[1, 5, 25],
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42 + fold,
            verbose=-1,
        )
        m_rank.fit(
            X_tr,
            y_tr,
            group=grp_tr,
            sample_weight=w_tr,
            eval_set=[(X_va, y_va)],
            eval_group=[grp_va],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )

        m_bin = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=142 + fold,
            verbose=-1,
        )
        m_bin.fit(
            X_tr,
            y_tr,
            sample_weight=w_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )

        rg = Ridge(alpha=500.0).fit(X_tr, y_tr, sample_weight=w_tr)
        ridge_coefs.append(rg.coef_.astype(np.float64))
        ridge_intercepts.append(float(rg.intercept_))

        f_rank = f"purespec_v14_rank_f{fold}.txt"
        f_bin = f"purespec_v14_bin_f{fold}.txt"
        m_rank.booster_.save_model(str(out_dir / f_rank))
        m_bin.booster_.save_model(str(out_dir / f_bin))
        booster_files.extend([f_rank, f_bin])

        gr = m_rank.booster_.feature_importance("gain")
        gb = m_bin.booster_.feature_importance("gain")
        gain_acc += 0.5 * (gr / max(gr.sum(), 1e-9) + gb / max(gb.sum(), 1e-9))

    gain_acc /= 5.0
    avg_coef = np.mean(ridge_coefs, axis=0)
    avg_intercept = float(np.mean(ridge_intercepts))

    meta = {
        "version": "v14_purespec_tri_cleanroom_zero_doc_bio",
        "feature_names": feats,
        "booster_files": booster_files,
        "ridge_coef": [float(x) for x in avg_coef],
        "ridge_intercept": avg_intercept,
        "gamma": 0.35,
        "w_rrf": 0.40,
        "w_lgbm": 0.35,
        "w_ridge": 0.25,
        "top_n": 40,
        "rrf_k": 6.0,
        "top10_gain": [
            {"feature": feats[int(i)], "gain_share": round(float(gain_acc[int(i)]), 4)}
            for i in np.argsort(-gain_acc)[:10]
        ],
    }
    meta_path = out_dir / "purespec_v14_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[PureSpec v14] Saved {len(booster_files)} pure-text boosters + Ridge JSON to {meta_path} ({len(feats)} features, ZERO doc/bio/exact).")
    for row in meta["top10_gain"]:
        print(f"  {row['feature']:20s}: {row['gain_share']:.4f}")


if __name__ == "__main__":
    main()
