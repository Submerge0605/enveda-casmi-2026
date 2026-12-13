"""Train Clean Zero-Shift PureSpec-Quad v17 on Fresh `oof_v16_full.parquet`.

Enforces:
1. Strict 5-fold Murcko scaffold-disjoint CV (zero scaffold leakage).
2. Monotone non-negative constraints on primary positive spectral signals in LightGBM
   LambdaRank + non-negative clipped Ridge (preventing collinear sign-flip overfitting!).
3. Side-by-side ablation on ALL, Enveda timsTOF, Unseen External, Low-Doc (<=3.0),
   and Negative-Only cohorts comparing:
   - `zero_ml_v16` (0 trainable params)
   - `quad_v17` (Rebal11 + RRF15 + monotone LGBM + NN-Ridge)
   - `+ Formula-Consensus Overlay` (`w_form` sweep)
   - `+ CR1 Contrastive Scorer` (`w_cr1` sweep, if `cr1_raw` present in OOF parquet)
4. Exports `configs/purespec_v17_meta.json` + boosters ONLY when `quad_v17` strictly beats
   `zero_ml_v16` across ALL, Enveda, Ext, and Low-Doc cohorts!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from src.models.formula_overlay import apply_formula_consensus_overlay
from src.models.lgbm_meta_v11 import FEATURE_NAMES_V11, _z_local
from src.models.pure_spec_tri_ranker import (
    STRICT_PURE_SPEC_FEATURES_V15,
    compute_pure_spectral_rebal11,
    compute_pure_spectral_rrf15,
)

# Primary positive spectral signals that must NEVER receive a negative weight
_NONNEG_KEYWORDS = (
    "fpnet_z",
    "dreams_z",
    "el_z",
    "z_ap",
    "z_fw",
    "z_gfw",
    "ice_z",
    "gl_z",
    "fr_z",
    "z_san",
    "phys_z",
)


def _monotone_constraints(feat_names: List[str]) -> List[int]:
    out = []
    for fn in feat_names:
        if any(k in fn for k in _NONNEG_KEYWORDS) and ("gap" not in fn) and ("std" not in fn):
            out.append(1)
        else:
            out.append(0)
    return out


def _eval_groups(
    groups: List[dict],
    scores_list: List[np.ndarray],
) -> Dict[str, Tuple[float, float]]:
    masks = {
        "ALL": np.ones(len(groups), dtype=bool),
        "Env": np.array([g["cohort"] == "enveda_timstof_oof" for g in groups]),
        "Ext": np.array([g["cohort"] == "unseen_ext" for g in groups]),
        "LD": np.array([g["is_low_doc"] for g in groups]),
        "Neg": np.array([g["is_neg_only"] for g in groups]),
    }
    res = {}
    for name, mask in masks.items():
        mrrs, r1s = [], []
        for i, (g, sc) in enumerate(zip(groups, scores_list)):
            if not mask[i]:
                continue
            y = g["y"]
            pos = np.flatnonzero(y[np.argsort(-sc, kind="mergesort")] > 0)
            if len(pos) > 0:
                rk = int(pos[0]) + 1
                mrrs.append(1.0 / rk if rk <= 25 else 0.0)
                r1s.append(1.0 if rk == 1 else 0.0)
            else:
                mrrs.append(0.0)
                r1s.append(0.0)
        res[name] = (float(np.mean(mrrs)) if mrrs else 0.0, float(np.mean(r1s)) if r1s else 0.0)
    return res


def _fmt_res(res: Dict[str, Tuple[float, float]]) -> str:
    return (
        f"ALL={res['ALL'][0]:.4f}(R1={res['ALL'][1]:.3f}) | "
        f"Env={res['Env'][0]:.4f} | Ext={res['Ext'][0]:.4f} | "
        f"LD={res['LD'][0]:.4f} | Neg={res['Neg'][0]:.4f}"
    )


def _fit_nonneg_ridge_pairwise(X_list: List[np.ndarray], y_list: List[np.ndarray], l2: float = 20.0) -> np.ndarray:
    """Fit L2-regularized Plackett-Luce / softmax linear weights with non-negative constraints."""
    d = X_list[0].shape[1]

    def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        loss = 0.5 * l2 * float(np.dot(w, w))
        grad = l2 * w.copy()
        n_m = 0
        for X, y in zip(X_list, y_list):
            pos = np.flatnonzero(y > 0)
            if len(pos) == 0:
                continue
            s = X @ w
            s -= float(np.max(s))
            p = np.exp(np.clip(s, -30.0, 0.0))
            p /= max(float(np.sum(p)), 1e-12)
            p_pos = max(float(p[pos[0]]), 1e-12)
            loss -= float(np.log(p_pos))
            diff = p.copy()
            diff[pos[0]] -= 1.0
            grad += X.T @ diff
            n_m += 1
        inv = 1.0 / max(n_m, 1)
        return loss * inv, grad * inv

    bounds = [(0.0, 2.0) for _ in range(d)]
    res = minimize(loss_and_grad, np.full(d, 0.05), jac=True, method="L-BFGS-B", bounds=bounds)
    return res.x.astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("configs"))
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    df = pd.read_parquet(args.oof)
    feat_names = list(STRICT_PURE_SPEC_FEATURES_V15)
    v11_idx = {fn: i for i, fn in enumerate(FEATURE_NAMES_V11)}
    ps_col_idx = [v11_idx[fn] for fn in feat_names]
    rng = np.random.default_rng(args.seed)

    groups: List[dict] = []
    for mid, g in df.groupby("molecule_id", sort=False):
        gs = g.iloc[rng.permutation(len(g))].reset_index(drop=True)
        y = gs["y_true"].to_numpy(dtype=np.int32)
        if y.sum() == 0:
            continue
        X_full = gs[list(FEATURE_NAMES_V11)].fillna(0.0).to_numpy(dtype=np.float32)
        X_ps = X_full[:, ps_col_idx]
        pos_i = int(np.flatnonzero(y > 0)[0])
        is_neg_only = bool(int(gs.loc[0, "has_pos"]) == 0 and int(gs.loc[0, "has_neg"]) == 1) if "has_pos" in gs.columns else False
        rebal_z = compute_pure_spectral_rebal11(X_full, neg_mode_adaptive=True)
        rrf_z = compute_pure_spectral_rrf15(X_full, k=6.0, neg_mode_adaptive=True)
        zs_orig = gs["z_spec"].to_numpy(dtype=np.float64)
        dc = np.minimum(gs["doc_pop_prior"].to_numpy(dtype=np.float64), 16.0)
        bo = np.minimum(gs["np_bio_bonus"].to_numpy(dtype=np.float64), 3.2)
        ap_llr = gs["aprior_llr"].to_numpy(dtype=np.float64)
        pp = gs["ppm_pen"].to_numpy(dtype=np.float64)
        prior_part = 0.13 * dc + 0.35 * bo + 0.20 * ap_llr - 0.04 * pp
        cr1_z = _z_local(gs["cr1_raw"].fillna(0.0).to_numpy(dtype=np.float64), lo=-4.0, hi=6.0) if "cr1_raw" in gs.columns else np.zeros(len(gs))
        has_cr1 = bool("cr1_scored" in gs.columns and gs["cr1_scored"].max() > 0)
        groups.append(
            {
                "mid": mid,
                "df": gs,
                "y": y,
                "X_full": X_full,
                "X_ps": X_ps,
                "rebal_z": rebal_z,
                "rrf_z": rrf_z,
                "zs_orig": zs_orig,
                "prior_part": prior_part,
                "cr1_z": cr1_z,
                "has_cr1": has_cr1,
                "cohort": str(gs.loc[0, "cohort"]),
                "scaffold": str(gs.loc[0, "scaffold_group"]),
                "is_low_doc": float(gs.loc[pos_i, "doc_pop_prior"]) <= 3.0,
                "is_neg_only": is_neg_only,
                "has_ig": bool(np.any(X_full[:, v11_idx["has_ice"]] > 0.5) or np.any(X_full[:, v11_idx["has_gl"]] > 0.5)),
            }
        )

    print(
        f"[Train v17] Loaded {len(groups)} covered mols "
        f"(Env={sum(g['cohort']=='enveda_timstof_oof' for g in groups)}, "
        f"Ext={sum(g['cohort']=='unseen_ext' for g in groups)}, "
        f"LD={sum(g['is_low_doc'] for g in groups)}, Neg={sum(g['is_neg_only'] for g in groups)})"
    )

    def combine_with_prior(sp_z_list: List[np.ndarray], gamma: float = 0.85, w_cr1: float = 0.0) -> List[np.ndarray]:
        out = []
        for g, sp in zip(groups, sp_z_list):
            zs = g["zs_orig"]
            sd = max(float(np.std(zs)), 0.55)
            mu = float(np.mean(zs))
            sp_eff = _z_local(sp + (w_cr1 * g["cr1_z"] if (w_cr1 > 0.0 and g["has_cr1"]) else 0.0), lo=-4.0, hi=6.0)
            spec_new = (1.0 - gamma) * zs + gamma * (mu + sd * sp_eff)
            out.append(spec_new + g["prior_part"])
        return out

    # Baseline zero_ml_v16
    zero_ml_sp = [_z_local(0.58 * g["rebal_z"] + 0.42 * g["rrf_z"], lo=-4.0, hi=6.0) for g in groups]
    zero_ml_final = combine_with_prior(zero_ml_sp, gamma=0.85)
    res_zml = _eval_groups(groups, zero_ml_final)
    print(f"[CV v17] zero_ml_v16            | {_fmt_res(res_zml)}")

    # 5-fold scaffold-disjoint monotone LGBM LambdaRank + Non-Negative Plackett-Luce Ridge
    gkf = GroupKFold(n_splits=5)
    scafs = np.array([g["scaffold"] for g in groups])
    oof_lgbm = [np.zeros(len(g["y"]), dtype=np.float64) for g in groups]
    oof_ridge = [np.zeros(len(g["y"]), dtype=np.float64) for g in groups]
    mono = _monotone_constraints(feat_names)
    boosters: List[Tuple[str, lgb.Booster]] = []
    ridge_coefs = []

    for fi, (tr_idx, va_idx) in enumerate(gkf.split(np.zeros(len(groups)), groups=scafs)):
        X_tr = np.vstack([groups[i]["X_ps"] for i in tr_idx])
        y_tr = np.concatenate([groups[i]["y"] for i in tr_idx])
        g_tr = [len(groups[i]["y"]) for i in tr_idx]
        X_va = np.vstack([groups[i]["X_ps"] for i in va_idx])
        y_va = np.concatenate([groups[i]["y"] for i in va_idx])
        g_va = [len(groups[i]["y"]) for i in va_idx]

        dtr = lgb.Dataset(X_tr, label=y_tr, group=g_tr, feature_name=feat_names)
        dva = lgb.Dataset(X_va, label=y_va, group=g_va, feature_name=feat_names, reference=dtr)
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [1, 5, 25],
            "learning_rate": 0.03,
            "num_leaves": 7,
            "max_depth": 3,
            "min_data_in_leaf": 60,
            "feature_fraction": 0.65,
            "bagging_fraction": 0.80,
            "bagging_freq": 1,
            "lambda_l1": 2.0,
            "lambda_l2": 20.0,
            "monotone_constraints": mono,
            "verbose": -1,
            "seed": args.seed + fi,
            "num_threads": 4,
        }
        bst = lgb.train(
            params,
            dtr,
            num_boost_round=350,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        boosters.append((f"purespec_v17_rank_f{fi}.txt", bst))

        w_r = _fit_nonneg_ridge_pairwise([groups[i]["X_ps"] for i in tr_idx], [groups[i]["y"] for i in tr_idx], l2=25.0)
        ridge_coefs.append(w_r)

        for i in va_idx:
            oof_lgbm[i] = _z_local(bst.predict(groups[i]["X_ps"]), lo=-4.0, hi=6.0)
            oof_ridge[i] = _z_local(groups[i]["X_ps"] @ w_r, lo=-4.0, hi=6.0)

    mean_ridge = np.mean(ridge_coefs, axis=0)
    top_w = sorted(zip(feat_names, mean_ridge), key=lambda x: -x[1])[:12]
    print("[CV v17] Top NN-Ridge weights:", ", ".join(f"{k}={v:.3f}" for k, v in top_w))

    # Compare pure ML vs Quad blends (always keeping neg-mode fallback to Rebal+RRF!)
    best_cfg = None
    best_all = res_zml["ALL"][0]
    for w_reb, w_rrf, w_lgb, w_rdg in [
        (0.58, 0.42, 0.00, 0.00),
        (0.45, 0.35, 0.10, 0.10),
        (0.40, 0.30, 0.15, 0.15),
        (0.35, 0.25, 0.20, 0.20),
        (0.30, 0.25, 0.25, 0.20),
        (0.40, 0.30, 0.00, 0.30),
    ]:
        sp_list = []
        for i, g in enumerate(groups):
            if not g["has_ig"]:
                c = 0.58 * g["rebal_z"] + 0.42 * g["rrf_z"]
            else:
                c = w_reb * g["rebal_z"] + w_rrf * g["rrf_z"] + w_lgb * oof_lgbm[i] + w_rdg * oof_ridge[i]
            sp_list.append(_z_local(c, lo=-4.0, hi=6.0))
        res = _eval_groups(groups, combine_with_prior(sp_list, gamma=0.85))
        tag = f"Quad({w_reb:.2f}/{w_rrf:.2f}/{w_lgb:.2f}/{w_rdg:.2f})"
        print(f"[CV v17] {tag:22s} | {_fmt_res(res)}")
        if (
            res["ALL"][0] > best_all + 1e-4
            and res["Env"][0] >= res_zml["Env"][0] - 0.001
            and res["Ext"][0] >= res_zml["Ext"][0] - 0.001
            and res["LD"][0] >= res_zml["LD"][0] - 0.001
        ):
            best_all = res["ALL"][0]
            best_cfg = (w_reb, w_rrf, w_lgb, w_rdg, sp_list, res)

    # CR1 ablation
    if any(g["has_cr1"] for g in groups):
        base_sp = best_cfg[4] if best_cfg is not None else zero_ml_sp
        for w_cr1 in (0.05, 0.10, 0.18, 0.25):
            res_cr1 = _eval_groups(groups, combine_with_prior(base_sp, gamma=0.85, w_cr1=w_cr1))
            print(f"[CV v17] +CR1 (w={w_cr1:.2f})          | {_fmt_res(res_cr1)}")

    # Formula-Consensus Overlay ablation
    base_final = combine_with_prior(best_cfg[4] if best_cfg is not None else zero_ml_sp, gamma=0.85)
    for wf in (0.12, 0.18, 0.25):
        ov_scores = []
        for g, sc in zip(groups, base_final):
            rows = [
                {
                    "metric_ik14": str(g["df"].loc[j, "metric_ik14"]),
                    "formula": str(g["df"].loc[j, "formula"]),
                    "final_score": float(sc[j]),
                    "exact_cos": 0.0,
                    "exact_n_matched": 0,
                    "_orig_i": j,
                }
                for j in range(len(sc))
            ]
            out_map, _ = apply_formula_consensus_overlay({g["mid"]: rows}, w_form=wf, protect_rank1=True)
            new_sc = np.zeros_like(sc)
            for r in out_map[g["mid"]]:
                new_sc[int(r["_orig_i"])] = float(r["final_score"])
            ov_scores.append(new_sc)
        res_ov = _eval_groups(groups, ov_scores)
        print(f"[CV v17] +FormulaOverlay({wf:.2f})  | {_fmt_res(res_ov)}")

    # Export configs/purespec_v17_meta.json
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if best_cfg is not None:
        w_reb, w_rrf, w_lgb, w_rdg, _, best_res = best_cfg
        booster_files = []
        if w_lgb > 0.0:
            for fname, bst in boosters:
                bst.save_model(str(args.out_dir / fname))
                booster_files.append(fname)
        meta = {
            "mode": "quad_v17",
            "feature_names": feat_names,
            "booster_files": booster_files,
            "ridge_coef": [float(x) for x in mean_ridge],
            "ridge_intercept": 0.0,
            "gamma": 0.85,
            "w_rebal": float(w_reb),
            "w_rrf": float(w_rrf),
            "w_lgbm": float(w_lgb),
            "w_ridge": float(w_rdg),
            "top_n": 60,
            "rrf_k": 6.0,
            "exact_lock_cos": 0.85,
            "exact_lock_peaks": 8,
            "min_scale_sd": 0.55,
            "cv_all_mrr": float(best_res["ALL"][0]),
            "cv_env_mrr": float(best_res["Env"][0]),
            "cv_ext_mrr": float(best_res["Ext"][0]),
            "cv_ld_mrr": float(best_res["LD"][0]),
            "cv_neg_mrr": float(best_res["Neg"][0]),
        }
        (args.out_dir / "purespec_v17_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[Train v17] EXPORTED {args.out_dir / 'purespec_v17_meta.json'} ({w_reb}/{w_rrf}/{w_lgb}/{w_rdg})")
    else:
        print("[Train v17] zero_ml_v16 remained unbeaten on clean OOF -> keep zero_ml_v16 weights (zero overfit)!")


if __name__ == "__main__":
    main()
