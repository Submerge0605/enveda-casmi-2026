"""Clean-Room MIT Zero-Doc/Bio/Anchor Pure-Spectral Ranker (v14 Tri / v15 Quad / v16 Zero-ML).

Supports:
- `v14` Tri-Ensemble (`RRF6 + PureSpec-LGBM + PureSpec-Ridge`)
- `v15` Strict Zero-Anchor Quad-Ensemble (`mode="quad_v15"`)
- `v16` Zero-Overfit Parameter-Free Spectral Ensemble (`mode="zero_ml_v16"`):
    1. `58%` Rebal11 (zero trainable params): Berkson-debiased 11-channel pure-spectral linear fusion
       unlocking cross-formula + same-formula `ICEBERG 2.1 + GLACIER + FRNet`, WITH dynamic
       negative-mode reweighting when `not has_ice and not has_gl`!
    2. `42%` RRF15 (zero trainable params): Rebalanced 7-family Pure-Spectral RRF(k=6) with
       proper missing-candidate bottom-rank imputation (`min(valid) - 1.0`, never free median `0.0`!).
    3. Clean scale-matched replacement against `max(std(z_spec), 0.55)` (fixing double compression),
       strictly preserving calibrated domain priors (`doc`, `bio`, `aprior`, `ppm`, `exact_bonus`)
       and harmonized `exact_lock (0.85, nm>=8)` protection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.models.formula_overlay import is_exact_rank1_locked
from src.models.lgbm_meta_v11 import FEATURE_NAMES_V11, _z_local, extract_v11_molecule_features

PURE_SPEC_FEATURES_V14: List[str] = [
    f
    for f in FEATURE_NAMES_V11
    if ("doc" not in f) and ("bio" not in f) and ("exact" not in f) and ("e180" not in f) and ("fp_cos" not in f) and ("fp_tan" not in f)
]
STRICT_PURE_SPEC_FEATURES_V15: List[str] = [
    f
    for f in PURE_SPEC_FEATURES_V14
    if ("anchor" not in f) and ("aprior" not in f) and ("ppm_pen" not in f)
]
_V11_NAME_TO_IDX: Dict[str, int] = {fn: i for i, fn in enumerate(FEATURE_NAMES_V11)}
_PURE_SPEC_COL_IDX: List[int] = [_V11_NAME_TO_IDX[fn] for fn in PURE_SPEC_FEATURES_V14]


def _rrf_rank_vec(vals: np.ndarray, k: float = 6.0) -> np.ndarray:
    """Descending Reciprocal Rank Fusion score `1 / (k + rank)` with average tie handling."""
    n = len(vals)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(-vals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(float(vals[order[j]]) - float(vals[order[i]])) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for t in range(i, j):
            ranks[order[t]] = avg_r
        i = j
    return 1.0 / (k + ranks)


def _impute_missing_bottom(
    vals: np.ndarray,
    valid_mask: np.ndarray,
    multi_isomer_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Impute unscored multi-isomer candidates to `min(valid) - 1.0`, keeping singleton formulas neutral (`0.0`).

    CRITICAL v17 FIX: `ice_candidates()` skips singleton formulas (`same_form_cnt == 1`); previously
    burying them to `min(valid) - 1.0` (~-3.5 sigma) destroyed true singleton hits. Now singletons
    stay at neutral `0.0` while true scoring failures inside scored formula groups still drop cleanly.
    """
    arr = np.asarray(vals, dtype=np.float64).copy()
    if not np.any(valid_mask):
        return arr
    if np.all(valid_mask):
        return arr
    fill_val = float(np.min(arr[valid_mask])) - 1.0
    if multi_isomer_mask is not None:
        fail_mask = (~valid_mask) & multi_isomer_mask
        singleton_mask = (~valid_mask) & (~multi_isomer_mask)
        arr[fail_mask] = fill_val
        arr[singleton_mask] = 0.0
    else:
        arr[~valid_mask] = fill_val
    return arr


def compute_pure_spectral_rrf6(X_full: np.ndarray, k: float = 6.0) -> np.ndarray:
    """Compute v14 7-family Pure-Spectral RRF(k=6) from the v11 60-feature matrix (ZERO doc/bio/exact)."""
    idx = _V11_NAME_TO_IDX
    fam_fp = 0.70 * X_full[:, idx["fpnet_z_loc"]] + 0.30 * X_full[:, idx["dreams_z_loc"]]
    fam_ap = X_full[:, idx["z_ap_loc"]]
    fam_ice = X_full[:, idx["ice_z_all"]]
    has_ice = X_full[:, idx["has_ice"]] > 0.5
    fam_gl = X_full[:, idx["gl_z_all"]]
    has_gl = X_full[:, idx["has_gl"]] > 0.5
    fam_fr = X_full[:, idx["fr_z_all"]]
    has_fr = X_full[:, idx["has_fr"]] > 0.5
    fam_fwd = 0.55 * X_full[:, idx["z_fw_loc"]] + 0.45 * X_full[:, idx["z_gfw_loc"]]
    fam_ctr = (
        0.25 * X_full[:, idx["z_ms_loc"]]
        + 0.35 * X_full[:, idx["z_gms_loc"]]
        + 0.40 * X_full[:, idx["z_san_loc"]]
    )

    rrf = (
        1.5 * _rrf_rank_vec(fam_fp, k=k)
        + 1.4 * _rrf_rank_vec(fam_ap, k=k)
        + (1.3 * _rrf_rank_vec(fam_ice, k=k) if np.any(has_ice) else 0.0)
        + (1.3 * _rrf_rank_vec(fam_gl, k=k) if np.any(has_gl) else 0.0)
        + (1.0 * _rrf_rank_vec(fam_fr, k=k) if np.any(has_fr) else 0.0)
        + 0.9 * _rrf_rank_vec(fam_fwd, k=k)
        + 0.7 * _rrf_rank_vec(fam_ctr, k=k)
    )
    return _z_local(rrf, lo=-4.0, hi=6.0).astype(np.float64)


def compute_pure_spectral_rebal11(X_full: np.ndarray, neg_mode_adaptive: bool = True) -> np.ndarray:
    """Compute zero-trainable-parameter Berkson-debiased 11-channel Pure-Spectral fusion (ZERO doc/bio/exact/anchor).

    Unlocks BOTH cross-formula (`*_z_all`) and same-formula (`*_z_form`) ICEBERG 2.1, GLACIER, and FRNet.
    When `not has_ice and not has_gl` (negative-mode-only blind spot), dynamically reweights toward strong
    negative-mode channels (`fpnet_z`, `dreams_z`, `el_z`, `4-FP AP`, `ForwardMS2`, `FRNet`) and suppresses
    weak contrastive models (`ms`, `gms`, `san`).
    """
    idx = _V11_NAME_TO_IDX
    ice_m = X_full[:, idx["has_ice"]] > 0.5
    gl_m = X_full[:, idx["has_gl"]] > 0.5
    fr_m = X_full[:, idx["has_fr"]] > 0.5
    # same_form_cnt_log = log1p(cnt): cnt >= 2 <=> log1p(2) = 1.0986 > 0.90
    multi_iso = X_full[:, idx["same_form_cnt_log"]] > 0.90
    has_ice = bool(np.any(ice_m))
    has_gl = bool(np.any(gl_m))
    has_fr = bool(np.any(fr_m))

    if neg_mode_adaptive and (not has_ice) and (not has_gl):
        s = (
            0.55 * _z_local(X_full[:, idx["fpnet_z_loc"]], lo=-4.0, hi=6.0)
            + 0.45 * _z_local(X_full[:, idx["dreams_z_loc"]], lo=-4.0, hi=6.0)
            + 0.55 * _z_local(X_full[:, idx["el_z_het"]], lo=-4.0, hi=6.0)
            + 0.05 * _z_local(X_full[:, idx["z_gms_loc"]], lo=-4.0, hi=6.0)
            + 1.05 * _z_local(X_full[:, idx["z_fw_loc"]], lo=-4.0, hi=6.0)
            + 0.60 * _z_local(X_full[:, idx["z_gfw_loc"]], lo=-4.0, hi=6.0)
            + 2.00 * _z_local(X_full[:, idx["z_ap_loc"]], lo=-4.0, hi=6.0)
            + 0.15 * _z_local(X_full[:, idx["z_san_loc"]], lo=-4.0, hi=6.0)
            + 0.30 * _z_local(X_full[:, idx["phys_z"]], lo=-4.0, hi=6.0)
            + (
                1.40 * _z_local(_impute_missing_bottom(X_full[:, idx["fr_z_all"]], fr_m), lo=-4.0, hi=6.0)
                + 0.25 * _z_local(X_full[:, idx["fr_z_form"]], lo=-4.0, hi=6.0)
                if has_fr
                else 0.0
            )
        )
        return _z_local(s, lo=-4.0, hi=6.0).astype(np.float64)

    s = (
        0.60 * _z_local(X_full[:, idx["fpnet_z_loc"]], lo=-4.0, hi=6.0)
        + 0.50 * _z_local(X_full[:, idx["dreams_z_loc"]], lo=-4.0, hi=6.0)
        + 0.45 * _z_local(X_full[:, idx["el_z_het"]], lo=-4.0, hi=6.0)
        + 0.05 * _z_local(X_full[:, idx["z_gms_loc"]], lo=-4.0, hi=6.0)
        + 0.70 * _z_local(X_full[:, idx["z_fw_loc"]], lo=-4.0, hi=6.0)
        + 0.45 * _z_local(X_full[:, idx["z_gfw_loc"]], lo=-4.0, hi=6.0)
        + 1.50 * _z_local(X_full[:, idx["z_ap_loc"]], lo=-4.0, hi=6.0)
        + 0.25 * _z_local(X_full[:, idx["z_san_loc"]], lo=-4.0, hi=6.0)
        + 0.25 * _z_local(X_full[:, idx["phys_z"]], lo=-4.0, hi=6.0)
        + (
            1.35 * _z_local(_impute_missing_bottom(X_full[:, idx["ice_z_all"]], ice_m, multi_iso), lo=-4.0, hi=6.0)
            + 0.50 * _z_local(X_full[:, idx["ice_z_form"]], lo=-4.0, hi=6.0)
            if has_ice
            else 0.0
        )
        + (
            1.45 * _z_local(_impute_missing_bottom(X_full[:, idx["gl_z_all"]], gl_m, multi_iso), lo=-4.0, hi=6.0)
            + 0.50 * _z_local(X_full[:, idx["gl_z_form"]], lo=-4.0, hi=6.0)
            if has_gl
            else 0.0
        )
        + (
            0.90 * _z_local(_impute_missing_bottom(X_full[:, idx["fr_z_all"]], fr_m), lo=-4.0, hi=6.0)
            + 0.20 * _z_local(X_full[:, idx["fr_z_form"]], lo=-4.0, hi=6.0)
            if has_fr
            else 0.0
        )
    )
    return _z_local(s, lo=-4.0, hi=6.0).astype(np.float64)


def compute_pure_spectral_rrf15(X_full: np.ndarray, k: float = 6.0, neg_mode_adaptive: bool = True) -> np.ndarray:
    """Compute Berkson-debiased 7-family Pure-Spectral RRF(k=6) with singleton-safe IG imputation & neg-mode boost."""
    idx = _V11_NAME_TO_IDX
    ice_m = X_full[:, idx["has_ice"]] > 0.5
    gl_m = X_full[:, idx["has_gl"]] > 0.5
    fr_m = X_full[:, idx["has_fr"]] > 0.5
    multi_iso = X_full[:, idx["same_form_cnt_log"]] > 0.90
    has_ice = bool(np.any(ice_m))
    has_gl = bool(np.any(gl_m))
    has_fr = bool(np.any(fr_m))

    fam_fp = 0.55 * X_full[:, idx["fpnet_z_loc"]] + 0.35 * X_full[:, idx["dreams_z_loc"]] + 0.10 * X_full[:, idx["el_z_het"]]
    fam_ap = X_full[:, idx["z_ap_loc"]]
    fam_ice = _impute_missing_bottom(0.70 * X_full[:, idx["ice_z_all"]] + 0.30 * X_full[:, idx["ice_z_form"]], ice_m, multi_iso)
    fam_gl = _impute_missing_bottom(0.70 * X_full[:, idx["gl_z_all"]] + 0.30 * X_full[:, idx["gl_z_form"]], gl_m, multi_iso)
    fam_fr = _impute_missing_bottom(0.75 * X_full[:, idx["fr_z_all"]] + 0.25 * X_full[:, idx["fr_z_form"]], fr_m)
    fam_fwd = 0.65 * X_full[:, idx["z_fw_loc"]] + 0.35 * X_full[:, idx["z_gfw_loc"]]
    fam_ctr = 0.25 * X_full[:, idx["z_gms_loc"]] + 0.75 * X_full[:, idx["z_san_loc"]]

    if neg_mode_adaptive and (not has_ice) and (not has_gl):
        rrf = (
            1.0 * _rrf_rank_vec(fam_fp, k=k)
            + 2.2 * _rrf_rank_vec(fam_ap, k=k)
            + (1.8 * _rrf_rank_vec(fam_fr, k=k) if has_fr else 0.0)
            + 1.7 * _rrf_rank_vec(fam_fwd, k=k)
            + 0.3 * _rrf_rank_vec(fam_ctr, k=k)
        )
        return _z_local(rrf, lo=-4.0, hi=6.0).astype(np.float64)

    rrf = (
        0.9 * _rrf_rank_vec(fam_fp, k=k)
        + 1.8 * _rrf_rank_vec(fam_ap, k=k)
        + (1.8 * _rrf_rank_vec(fam_ice, k=k) if has_ice else 0.0)
        + (1.9 * _rrf_rank_vec(fam_gl, k=k) if has_gl else 0.0)
        + (1.3 * _rrf_rank_vec(fam_fr, k=k) if has_fr else 0.0)
        + 1.3 * _rrf_rank_vec(fam_fwd, k=k)
        + 0.5 * _rrf_rank_vec(fam_ctr, k=k)
    )
    return _z_local(rrf, lo=-4.0, hi=6.0).astype(np.float64)


class CleanRoomPureSpecTriRanker:
    """Zero-Doc/Bio Pure-Spectral Ensemble (supports v14 Tri, v15 Quad, and v16 Zero-ML modes)."""

    def __init__(
        self,
        boosters: List[Tuple[str, object]],
        feature_names: Sequence[str],
        ridge_coef: np.ndarray,
        ridge_intercept: float,
        gamma: float = 0.35,
        w_rrf: float = 0.40,
        w_lgbm: float = 0.35,
        w_ridge: float = 0.25,
        top_n: int = 40,
        rrf_k: float = 6.0,
        mode: str = "tri_v14",
        w_rebal: float = 0.0,
        exact_lock_cos: float = 0.85,
        exact_lock_peaks: int = 8,
        min_scale_sd: float = 0.55,
    ) -> None:
        self.boosters = boosters
        self.feature_names = list(feature_names)
        self.ridge_coef = np.asarray(ridge_coef, dtype=np.float64)
        self.ridge_intercept = float(ridge_intercept)
        self.gamma = float(gamma)
        self.w_rebal = float(w_rebal)
        self.w_rrf = float(w_rrf)
        self.w_lgbm = float(w_lgbm)
        self.w_ridge = float(w_ridge)
        self.top_n = int(top_n)
        self.rrf_k = float(rrf_k)
        self.mode = str(mode)
        self.exact_lock_cos = float(exact_lock_cos)
        self.exact_lock_peaks = int(exact_lock_peaks)
        self.min_scale_sd = float(min_scale_sd)
        self._col_indices = [_V11_NAME_TO_IDX[fn] for fn in self.feature_names if fn in _V11_NAME_TO_IDX]
        # Hard runtime anti-shortcut compliance guard: refuse any doc/bio/exact/e180 (and anchor/aprior in v15/v16/v17)!
        banned = (
            ("doc", "bio", "exact", "e180", "anchor", "aprior")
            if self.mode in ("quad_v15", "zero_ml_v16", "quad_v17")
            else ("doc", "bio", "exact", "e180")
        )
        for fn in self.feature_names:
            low = fn.lower()
            if any(bad in low for bad in banned):
                raise ValueError(f"Pure-Spectral Ranker ({self.mode}) refuses non-spectral feature: {fn}")

    @classmethod
    def load(cls, meta_json: Path) -> Optional["CleanRoomPureSpecTriRanker"]:
        if not meta_json.exists():
            return None
        with open(meta_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        mode = str(meta.get("mode", "tri_v14"))
        default_feats = STRICT_PURE_SPEC_FEATURES_V15 if mode in ("quad_v15", "zero_ml_v16", "quad_v17") else PURE_SPEC_FEATURES_V14
        feat_names = list(meta.get("feature_names", default_feats))
        base_dir = meta_json.parent
        boosters: List[Tuple[str, object]] = []
        booster_files = list(meta.get("booster_files", []))
        if booster_files:
            try:
                import lightgbm as lgb
            except ImportError:
                return None
            for rel_name in booster_files:
                p = base_dir / rel_name
                if p.exists():
                    kind = "bin" if "_bin_" in rel_name else "rank"
                    boosters.append((kind, lgb.Booster(model_file=str(p))))
        if not boosters and mode not in ("zero_ml_v16", "quad_v17"):
            return None
        ridge_coef = np.asarray(meta.get("ridge_coef", np.zeros(len(feat_names))), dtype=np.float64)
        return cls(
            boosters=boosters,
            feature_names=feat_names,
            ridge_coef=ridge_coef,
            ridge_intercept=float(meta.get("ridge_intercept", 0.0)),
            gamma=float(meta.get("gamma", 0.85 if mode in ("zero_ml_v16", "quad_v17") else (0.80 if mode == "quad_v15" else 0.35))),
            w_rebal=float(meta.get("w_rebal", 0.58 if mode == "zero_ml_v16" else (0.45 if mode in ("quad_v15", "quad_v17") else 0.0))),
            w_rrf=float(meta.get("w_rrf", 0.42 if mode == "zero_ml_v16" else (0.30 if mode in ("quad_v15", "quad_v17") else 0.40))),
            w_lgbm=float(meta.get("w_lgbm", 0.0 if mode == "zero_ml_v16" else (0.15 if mode in ("quad_v15", "quad_v17") else 0.35))),
            w_ridge=float(meta.get("w_ridge", 0.0 if mode == "zero_ml_v16" else (0.10 if mode in ("quad_v15", "quad_v17") else 0.25))),
            top_n=int(meta.get("top_n", 60 if mode in ("quad_v15", "zero_ml_v16", "quad_v17") else 40)),
            rrf_k=float(meta.get("rrf_k", 6.0)),
            mode=mode,
            exact_lock_cos=float(meta.get("exact_lock_cos", 0.85 if mode != "quad_v15" else 0.92)),
            exact_lock_peaks=int(meta.get("exact_lock_peaks", 8)),
            min_scale_sd=float(meta.get("min_scale_sd", 0.55)),
        )

    def predict_tri_z(self, X_full: np.ndarray) -> np.ndarray:
        """Return per-molecule standardized pure-spectral Tri/Quad/Zero-ML ensemble score."""
        if len(X_full) == 0:
            return np.zeros(0, dtype=np.float64)

        # 1. Zero-trainable-parameter Pure-Spectral Rebal11 + RRF15
        if self.mode in ("quad_v15", "zero_ml_v16", "quad_v17"):
            neg_adapt = self.mode in ("zero_ml_v16", "quad_v17")
            rebal_z = compute_pure_spectral_rebal11(X_full, neg_mode_adaptive=neg_adapt)
            rrf_z = compute_pure_spectral_rrf15(X_full, k=self.rrf_k, neg_mode_adaptive=neg_adapt)
        else:
            rebal_z = np.zeros(len(X_full), dtype=np.float64)
            rrf_z = compute_pure_spectral_rrf6(X_full, k=self.rrf_k)

        if self.mode == "zero_ml_v16" or (self.w_lgbm <= 0.0 and self.w_ridge <= 0.0):
            comb = self.w_rebal * rebal_z + self.w_rrf * rrf_z
            return _z_local(comb, lo=-4.0, hi=6.0).astype(np.float64)

        # On negative-mode molecules lacking ICEBERG/GLACIER in quad_v17, fall back safely to neg-adaptive Rebal+RRF
        if self.mode == "quad_v17":
            idx = _V11_NAME_TO_IDX
            if (not np.any(X_full[:, idx["has_ice"]] > 0.5)) and (not np.any(X_full[:, idx["has_gl"]] > 0.5)):
                comb = 0.58 * rebal_z + 0.42 * rrf_z
                return _z_local(comb, lo=-4.0, hi=6.0).astype(np.float64)

        X_ps = X_full[:, self._col_indices].astype(np.float32)

        # 2. Pure-Spectral LightGBM (LambdaRank + Binary logit)
        lgbm_z = np.zeros(len(X_full), dtype=np.float64)
        if self.boosters and self.w_lgbm > 0.0:
            rank_acc = np.zeros(len(X_ps), dtype=np.float64)
            bin_acc = np.zeros(len(X_ps), dtype=np.float64)
            n_r = 0
            n_b = 0
            for kind, b in self.boosters:
                raw = np.asarray(b.predict(X_ps), dtype=np.float64)
                if kind == "bin":
                    p = np.clip(raw, 1e-6, 1.0 - 1e-6)
                    bin_acc += np.log(p / (1.0 - p))
                    n_b += 1
                else:
                    rank_acc += raw
                    n_r += 1
            if n_r > 0 and n_b > 0:
                lgbm_z = 0.55 * _z_local(rank_acc / n_r, lo=-4.0, hi=6.0) + 0.45 * _z_local(bin_acc / n_b, lo=-4.0, hi=6.0)
            elif n_r > 0:
                lgbm_z = _z_local(rank_acc / n_r, lo=-4.0, hi=6.0)
            else:
                lgbm_z = _z_local(bin_acc / max(n_b, 1), lo=-4.0, hi=6.0)

        # 3. Pure-Spectral L2 Ridge
        ridge_z = np.zeros(len(X_full), dtype=np.float64)
        if self.w_ridge > 0.0 and len(self.ridge_coef) == X_ps.shape[1]:
            ridge_raw = np.nan_to_num(X_ps, nan=0.0) @ self.ridge_coef + self.ridge_intercept
            ridge_z = _z_local(ridge_raw, lo=-4.0, hi=6.0)

        comb = self.w_rebal * rebal_z + self.w_rrf * rrf_z + self.w_lgbm * lgbm_z + self.w_ridge * ridge_z
        return _z_local(comb, lo=-4.0, hi=6.0).astype(np.float64)

    def rerank_candidates(
        self,
        mol_candidates: Dict[str, List[dict]],
        gamma: Optional[float] = None,
        exact_lock_cos: Optional[float] = None,
        exact_lock_peaks: Optional[int] = None,
    ) -> Dict[str, List[dict]]:
        """Scale-matched replacement strictly inside the spectral term, preserving priors & exact locks."""
        eff_gamma = self.gamma if gamma is None else float(gamma)
        eff_lock_cos = self.exact_lock_cos if exact_lock_cos is None else float(exact_lock_cos)
        eff_lock_peaks = self.exact_lock_peaks if exact_lock_peaks is None else int(exact_lock_peaks)
        out: Dict[str, List[dict]] = {}
        for mid, rows in mol_candidates.items():
            if len(rows) < 2:
                out[mid] = rows
                continue
            cut = min(self.top_n, len(rows))
            head = [dict(r) for r in rows[:cut]]
            tail = rows[cut:]
            lock_r1 = is_exact_rank1_locked(head, lock_cos=eff_lock_cos, lock_peaks=eff_lock_peaks, min_gap=0.08)
            X_full = extract_v11_molecule_features(head)
            tri_z = self.predict_tri_z(X_full)

            # Recover exact spectral vs prior+exact decomposition
            final_arr = np.array([float(r.get("final_score", 0.0)) for r in head], dtype=np.float64)
            offset_arr = np.array(
                [
                    float(r["prior_exact_offset"])
                    if "prior_exact_offset" in r
                    else float(r.get("final_score", 0.0)) - float(r.get("z_spec", 0.0))
                    for r in head
                ],
                dtype=np.float64,
            )
            has_clean_zspec = all("z_spec" in r for r in head)
            if self.mode in ("quad_v15", "zero_ml_v16", "quad_v17") and has_clean_zspec:
                spec_base = np.array([float(r["z_spec"]) for r in head], dtype=np.float64)
            else:
                spec_base = final_arr - offset_arr

            sp_sd = float(np.std(spec_base))
            t_sd = float(np.std(tri_z))
            if sp_sd > 1e-6 and t_sd > 1e-6:
                sp_mu = float(np.mean(spec_base))
                t_mu = float(np.mean(tri_z))
                # Prevent double scale compression below min_scale_sd (0.55) in zero_ml_v16 / quad_v17!
                eff_sd = max(sp_sd, self.min_scale_sd) if self.mode in ("zero_ml_v16", "quad_v17") else sp_sd
                tri_aligned = sp_mu + eff_sd * ((tri_z - t_mu) / t_sd)
                spec_new = (1.0 - eff_gamma) * spec_base + eff_gamma * tri_aligned
                blended_final = spec_new + offset_arr
                for i, r in enumerate(head):
                    r["purespec_tri_z"] = float(tri_z[i])
                    r["z_spec"] = float(spec_new[i])
                    if lock_r1 and i == 0:
                        r["final_score"] = max(float(final_arr[0]), float(np.max(blended_final)) + 0.05)
                    else:
                        r["final_score"] = float(blended_final[i])
                head.sort(key=lambda x: x["final_score"], reverse=True)
            out[mid] = head + tail
        return out
