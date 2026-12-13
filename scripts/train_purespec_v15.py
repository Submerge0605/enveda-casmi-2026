"""Train Clean-Room MIT v15 Strict Zero-Doc/Bio/Anchor Pure-Spectral Quad-Ensemble.

Trains 5-fold Murcko-scaffold-disjoint LightGBM (LambdaRank + Binary, pure-text boosters)
and L2 Ridge on STRICTLY 36 pure-spectral features (ZERO doc, ZERO bio, ZERO exact,
ZERO e180, ZERO z_anchor_*, ZERO aprior_*), paired with zero-trainable-parameter
Rebal11 (cross-formula + same-formula ICEBERG/GLACIER/FRNet + Berkson-debiased Stage-2)
and RRF15 (rebalanced 7-family Pure-Spectral RRF).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OOF_PATH = ROOT / "artifacts" / "kaggle_logs_oof_v11_v2" / "oof_v11_full11ch.parquet"
OUT_DIR = ROOT / "configs"

STRICT_PURE_SPEC_V15: List[str] = [
    "fpnet_z_raw",
    "fpnet_z_loc",
    "dreams_z_raw",
    "dreams_z_loc",
    "fz_gap",
    "fz_grp_ent",
    "el_z_het",
    "z_ms_loc",
    "z_gms_loc",
    "z_fw_loc",
    "z_gfw_loc",
    "graph_minus_morgan",
    "fwd_minus_ctr",
    "spec_agree_min",
    "spec_spread_std",
    "z_san_loc",
    "has_san",
    "ice_raw",
    "ice_z_all",
    "ice_z_form",
    "gl_raw",
    "gl_z_all",
    "gl_z_form",
    "ig_agree_form",
    "has_ice",
    "has_gl",
    "fr_raw",
    "fr_z_all",
    "fr_z_form",
    "has_fr",
    "z_ap_loc",
    "analog_prop",
    "phys_z",
    "same_form_cnt_log",
    "cand_count_log",
    "ig_x_fp",
]


def _z_loc(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    sd = float(np.std(arr))
    if sd < 1e-6:
        return np.zeros_like(arr)
    return np.clip((arr - float(np.mean(arr))) / sd, -4.0, 6.0)


def _eval_mrr(groups, scores) -> tuple[float, float]:
    r1 = mrr = 0.0
    n = 0
    for (_, _, y), sc in zip(groups, scores):
        order = np.argsort(-sc, kind="mergesort")
        pos = np.flatnonzero(y[order] > 0)
        if len(pos) > 0:
            rk = int(pos[0]) + 1
            if rk == 1:
                r1 += 1.0
            if rk <= 25:
                mrr += 1.0 / rk
        n += 1
    return mrr / max(n, 1), r1 / max(n, 1)


def main() -> None:
    # Hard anti-shortcut guard
    for fn in STRICT_PURE_SPEC_V15:
        low = fn.lower()
        assert not any(bad in low for bad in ("doc", "bio", "exact", "e180", "anchor", "aprior")), f"Forbidden feature: {fn}"

    df = pd.read_parquet(OOF_PATH)
    rng = np.random.default_rng(42)
    groups = []
    for mid, g in df.groupby("molecule_id", sort=False):
        g_s = g.iloc[rng.permutation(len(g))].reset_index(drop=True)
        y = g_s["y_true"].to_numpy(dtype=np.int32)
        if y.sum() == 0:
            continue
        groups.append((mid, g_s, y))

    scaffs = [str(g.loc[0, "scaffold_group"]) for _, g, _ in groups]
    gkf = GroupKFold(n_splits=5)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    booster_files: List[str] = []
    oof_lgbm = [None] * len(groups)
    oof_ridge = [None] * len(groups)
    ridge_coefs = []
    ridge_intercepts = []
    gain_acc = np.zeros(len(STRICT_PURE_SPEC_V15), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(np.arange(len(groups)), groups=scaffs)):
        X_tr = np.vstack([groups[i][1][STRICT_PURE_SPEC_V15].fillna(0.0).to_numpy(dtype=np.float32) for i in tr_idx])
        y_tr = np.concatenate([groups[i][2].astype(np.float32) for i in tr_idx])
        grp_tr = [len(groups[i][2]) for i in tr_idx]

        m_rk = lgb.train(
            {
                "objective": "lambdarank",
                "metric": "ndcg",
                "ndcg_eval_at": [1, 5],
                "learning_rate": 0.03,
                "num_leaves": 15,
                "min_data_in_leaf": 30,
                "feature_fraction": 0.7,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "lambda_l2": 20.0,
                "verbose": -1,
                "seed": 42 + fold,
            },
            lgb.Dataset(X_tr, label=y_tr, group=grp_tr, feature_name=STRICT_PURE_SPEC_V15),
            num_boost_round=180,
        )
        m_bn = lgb.train(
            {
                "objective": "binary",
                "learning_rate": 0.03,
                "num_leaves": 15,
                "min_data_in_leaf": 30,
                "feature_fraction": 0.7,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "lambda_l2": 20.0,
                "verbose": -1,
                "seed": 142 + fold,
            },
            lgb.Dataset(X_tr, label=y_tr, feature_name=STRICT_PURE_SPEC_V15),
            num_boost_round=180,
        )
        rk_name = f"purespec_v15_rank_f{fold}.txt"
        bn_name = f"purespec_v15_bin_f{fold}.txt"
        m_rk.save_model(str(OUT_DIR / rk_name))
        m_bn.save_model(str(OUT_DIR / bn_name))
        booster_files.extend([rk_name, bn_name])

        gain_acc += np.asarray(m_rk.feature_importance(importance_type="gain"), dtype=np.float64)
        gain_acc += np.asarray(m_bn.feature_importance(importance_type="gain"), dtype=np.float64)

        reg = Ridge(alpha=500.0).fit(X_tr, y_tr)
        ridge_coefs.append(reg.coef_.astype(np.float64))
        ridge_intercepts.append(float(reg.intercept_))

        for i in va_idx:
            X_va = groups[i][1][STRICT_PURE_SPEC_V15].fillna(0.0).to_numpy(dtype=np.float32)
            rk_p = m_rk.predict(X_va)
            bn_p = np.clip(m_bn.predict(X_va), 1e-6, 1.0 - 1e-6)
            oof_lgbm[i] = _z_loc(0.55 * _z_loc(rk_p) + 0.45 * _z_loc(np.log(bn_p / (1.0 - bn_p))))
            oof_ridge[i] = _z_loc(reg.predict(X_va))

    m_lgb, r1_lgb = _eval_mrr(groups, oof_lgbm)
    m_rdg, r1_rdg = _eval_mrr(groups, oof_ridge)
    print(f"[PureSpec v15] 5F Strict Zero-Anchor LGBM : MRR={m_lgb:.4f}, R1={r1_lgb:.4f}")
    print(f"[PureSpec v15] 5F Strict Zero-Anchor Ridge: MRR={m_rdg:.4f}, R1={r1_rdg:.4f}")

    tot_gain = float(np.sum(gain_acc)) + 1e-9
    top10 = sorted(
        [{"feature": f, "gain_share": round(float(g / tot_gain), 4)} for f, g in zip(STRICT_PURE_SPEC_V15, gain_acc)],
        key=lambda x: -x["gain_share"],
    )[:10]
    print("[PureSpec v15] Top-10 gain shares:", top10)

    meta = {
        "version": "v15_purespec_quad_cleanroom_zero_doc_bio_anchor",
        "mode": "quad_v15",
        "feature_names": STRICT_PURE_SPEC_V15,
        "booster_files": booster_files,
        "ridge_coef": np.mean(ridge_coefs, axis=0).tolist(),
        "ridge_intercept": float(np.mean(ridge_intercepts)),
        "gamma": 0.80,
        "w_rebal": 0.45,
        "w_rrf": 0.30,
        "w_lgbm": 0.15,
        "w_ridge": 0.10,
        "top_n": 60,
        "rrf_k": 6.0,
        "exact_lock_cos": 0.92,
        "exact_lock_peaks": 8,
        "top10_gain": top10,
    }
    meta_path = OUT_DIR / "purespec_v15_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[PureSpec v15] Saved {meta_path} + {len(booster_files)} pure-text boosters.")


if __name__ == "__main__":
    main()
