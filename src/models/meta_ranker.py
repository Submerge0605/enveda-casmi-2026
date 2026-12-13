"""OOF-calibrated global Meta-Ranker (LightGBM LambdaRank + Regularized Linear Ensemble).

Hardened per EGM audit:
- `LGBMMetaRanker.fit_oof` resets DataFrame index before slicing (fixes P0-7).
- `RegularizedLinearRanker` uses numerically exact `scipy.special.logsumexp`, internal feature
  standardization, and finite-value guards (fixes P1-7).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp


def add_group_normalized_features(
    df: pd.DataFrame,
    group_col: str,
    score_cols: Sequence[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """Compute per-molecule z-score, max-gap, and rank-percentile features for candidate reranking."""
    out = df.copy()
    new_cols: List[str] = []
    grp = out.groupby(group_col, sort=False)

    for col in score_cols:
        mean = grp[col].transform("mean")
        std = grp[col].transform("std").fillna(0.0).replace(0.0, 1.0)
        mx = grp[col].transform("max")

        z_col = f"{col}__z"
        gap_col = f"{col}__gap"
        pct_col = f"{col}__pct"

        out[z_col] = ((out[col] - mean) / (std + 1e-6)).astype(np.float32)
        out[gap_col] = (out[col] - mx).astype(np.float32)
        out[pct_col] = grp[col].rank(pct=True, method="average").astype(np.float32)
        new_cols.extend([z_col, gap_col, pct_col])

    return out, new_cols


class RegularizedLinearRanker:
    """Submission-A friendly smooth linear/softmax ranker optimized via exact logsumexp listwise loss."""

    def __init__(self, l2_reg: float = 0.05) -> None:
        self.l2_reg = l2_reg
        self.weights_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.feature_cols_: List[str] = []

    def fit(
        self,
        df: pd.DataFrame,
        feature_cols: Sequence[str],
        group_col: str = "molecule_id",
        label_col: str = "is_correct",
    ) -> "RegularizedLinearRanker":
        df_w = df.reset_index(drop=True)
        self.feature_cols_ = list(feature_cols)
        X_raw = np.nan_to_num(df_w[self.feature_cols_].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        self.mean_ = X_raw.mean(axis=0)
        self.std_ = np.where(X_raw.std(axis=0) > 1e-8, X_raw.std(axis=0), 1.0)
        X = (X_raw - self.mean_) / self.std_
        y = df_w[label_col].to_numpy(dtype=np.float64)

        groups = []
        for _, idx in df_w.groupby(group_col, sort=False).indices.items():
            if np.any(y[idx] > 0) and len(idx) >= 2:
                groups.append(idx)

        if not groups:
            self.weights_ = np.zeros(len(self.feature_cols_), dtype=np.float64)
            return self

        def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
            scores = X @ w
            loss = 0.5 * self.l2_reg * float(np.dot(w, w))
            grad = self.l2_reg * w
            n_g = float(len(groups))
            for idx in groups:
                s = scores[idx]
                pos_mask = y[idx] > 0
                log_z = float(logsumexp(s))
                log_pos = float(logsumexp(s[pos_mask]))
                loss += (log_z - log_pos) / n_g
                probs = np.exp(s - log_z)
                q = np.zeros_like(probs)
                q[pos_mask] = np.exp(s[pos_mask] - log_pos)
                grad += (X[idx].T @ (probs - q)) / n_g
            return loss, grad

        w0 = np.zeros(len(self.feature_cols_), dtype=np.float64)
        res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 300})
        self.weights_ = res.x
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.weights_ is not None and self.mean_ is not None and self.std_ is not None
        X_raw = np.nan_to_num(df[self.feature_cols_].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        X = (X_raw - self.mean_) / self.std_
        return (X @ self.weights_).astype(np.float32)


class LGBMMetaRanker:
    """Conservative LightGBM LambdaRanker tuned for small-test stability (shallow trees, strong reg)."""

    def __init__(self, params: Optional[Dict] = None, num_boost_round: int = 600) -> None:
        self.params = params or {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [1, 3, 5, 25],
            "boosting_type": "gbdt",
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 2.0,
            "reg_lambda": 5.0,
            "verbosity": -1,
            "seed": 42,
        }
        self.num_boost_round = num_boost_round
        self.models_: List[lgb.Booster] = []
        self.feature_cols_: List[str] = []

    def fit_oof(
        self,
        df: pd.DataFrame,
        feature_cols: Sequence[str],
        fold_col: str = "fold",
        group_col: str = "molecule_id",
        label_col: str = "is_correct",
    ) -> np.ndarray:
        df_w = df.reset_index(drop=True)
        self.feature_cols_ = list(feature_cols)
        self.models_ = []
        oof = np.zeros(len(df_w), dtype=np.float32)
        folds = sorted(df_w[fold_col].unique())

        for f in folds:
            tr_df = df_w[df_w[fold_col] != f].sort_values(group_col, kind="mergesort")
            va_df = df_w[df_w[fold_col] == f].sort_values(group_col, kind="mergesort")

            tr_groups = tr_df.groupby(group_col, sort=False).size().to_numpy()
            va_groups = va_df.groupby(group_col, sort=False).size().to_numpy()

            dtrain = lgb.Dataset(
                tr_df[self.feature_cols_],
                label=tr_df[label_col].astype(int),
                group=tr_groups,
            )
            dval = lgb.Dataset(
                va_df[self.feature_cols_],
                label=va_df[label_col].astype(int),
                group=va_groups,
                reference=dtrain,
            )
            model = lgb.train(
                self.params,
                dtrain,
                num_boost_round=self.num_boost_round,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            self.models_.append(model)
            oof[va_df.index.to_numpy()] = model.predict(
                va_df[self.feature_cols_], num_iteration=model.best_iteration
            )

        return oof

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.models_, "Model not fitted"
        preds = np.zeros(len(df), dtype=np.float64)
        X = df[self.feature_cols_]
        for m in self.models_:
            preds += m.predict(X, num_iteration=m.best_iteration) / len(self.models_)
        return preds.astype(np.float32)
