"""Clean-Room MIT v11 Full-11-Channel LightGBM LambdaRank + Binary Meta-Ranker.

Zero pickle serialization: stores boosters strictly as pure-text LightGBM model files
(`lgbm_meta_v11_*.txt`) + pure-JSON metadata (`lgbm_meta_v11_meta.json`).

Designed to run AFTER `ICEBERG 2.1 + GLACIER` and `FR3to25` feature scoring so the 2nd-stage
tree ensemble jointly sees ALL 11 zero-NIST channels on the Top-40 candidates per molecule:
- Stage-1 full-window PubChem discriminators: `fpnet_z`, `dreams_z`, `fp_cos`, `fp_tan`, `fz_gap`, `fz_grp_ent`, `el_z_het`
- 4 custom GPU neural architectures: `MultiSpec`, `GraphMultiSpec`, `ForwardMS2`, `GraphForwardMS2 v2`
- External train-only scorers: `Sanpier v1 + x1full (210-ep)`
- Physical fragmentation DAG verifiers: `ICEBERG 2.1` + `GLACIER` (raw, global-z, and same-formula-z!)
- Fragment-annotated graph reranker: `FR3to25` (raw, global-z, and same-formula-z!)
- Domain priors & physics: `doc_pop_prior`, `np_bio_bonus`, `aprior_llr`, `E180X`, `ppm_pen`, `phys_*`, `analog_prop`, `exact_cos`
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

FEATURE_NAMES_V11: Tuple[str, ...] = (
    # Anchor & list context (4)
    "z_anchor_loc",
    "z_anchor_gap",
    "z_anchor_rank",
    "z_anchor_ent",
    # Stage-1 105.9M PubChem full-window discriminators (9)
    "fpnet_z_raw",
    "fpnet_z_loc",
    "dreams_z_raw",
    "dreams_z_loc",
    "fp_cos",
    "fp_tan",
    "fz_gap",
    "fz_grp_ent",
    "el_z_het",
    # 4 custom neural architectures + agreement diagnostics (8)
    "z_ms_loc",
    "z_gms_loc",
    "z_fw_loc",
    "z_gfw_loc",
    "graph_minus_morgan",
    "fwd_minus_ctr",
    "spec_agree_min",
    "spec_spread_std",
    # External train-only scorer (Sanpier + x1full) (2)
    "z_san_loc",
    "has_san",
    # Physical DAG verifiers: ICEBERG 2.1 + GLACIER (9)
    "ice_raw",
    "ice_z_all",
    "ice_z_form",
    "gl_raw",
    "gl_z_all",
    "gl_z_form",
    "ig_agree_form",
    "has_ice",
    "has_gl",
    # Fragment-annotated GNN reranker: FR3to25 (4)
    "fr_raw",
    "fr_z_all",
    "fr_z_form",
    "has_fr",
    # Spectral library exact & analog retrieval (5)
    "z_ap_loc",
    "analog_prop",
    "exact_cos",
    "exact_match_log",
    "has_strong_exact",
    # Priors, ionization, mass error, physics (11)
    "aprior_llr",
    "aprior_z",
    "doc_pop_prior",
    "doc_pop_z",
    "np_bio_bonus",
    "np_bio_z",
    "e180_pen_flag",
    "ppm_pen",
    "phys_z",
    "same_form_cnt_log",
    "cand_count_log",
    # High-value non-linear interactions (8)
    "fp_x_doc",
    "fp_x_bio",
    "ig_x_fp",
    "ig_x_doc",
    "ig_x_bio",
    "ent_x_doc",
    "ent_x_bio",
    "anchor_x_aprior",
)


def _z_local(vals: np.ndarray, mask: Optional[np.ndarray] = None, lo: float = -3.0, hi: float = 8.0) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    valid = np.isfinite(arr) if mask is None else (np.asarray(mask, dtype=bool) & np.isfinite(arr))
    if int(valid.sum()) < 2:
        return np.zeros(len(arr), dtype=np.float64)
    sd = float(np.std(arr[valid]))
    if sd < 1e-8:
        return np.zeros(len(arr), dtype=np.float64)
    mu = float(np.mean(arr[valid]))
    out = np.zeros(len(arr), dtype=np.float64)
    out[valid] = np.clip((arr[valid] - mu) / sd, lo, hi)
    return out


def _z_by_formula(vals: np.ndarray, mask: np.ndarray, formulas: Sequence[str], lo: float = -3.0, hi: float = 6.0) -> np.ndarray:
    out = np.zeros(len(vals), dtype=np.float64)
    by_f: Dict[str, List[int]] = defaultdict(list)
    for i, f in enumerate(formulas):
        if f and bool(mask[i]) and np.isfinite(vals[i]):
            by_f[f].append(i)
    for idxs in by_f.values():
        if len(idxs) < 2:
            continue
        sub = vals[idxs]
        sd = float(np.std(sub))
        if sd < 1e-8:
            continue
        mu = float(np.mean(sub))
        out[idxs] = np.clip((sub - mu) / sd, lo, hi)
    return out


def extract_v11_molecule_features(rows: Sequence[dict]) -> np.ndarray:
    """Build `(N, len(FEATURE_NAMES_V11))` float32 feature matrix for one molecule's candidates."""
    n = len(rows)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES_V11)), dtype=np.float32)

    formulas = [str(r.get("formula", "") or "").strip() for r in rows]
    form_counts: Dict[str, int] = defaultdict(int)
    for f in formulas:
        if f:
            form_counts[f] += 1
    same_form_cnt_log = np.array([np.log1p(form_counts.get(f, 1)) if f else 0.0 for f in formulas], dtype=np.float64)

    # Anchor from pre-LGBM `final_score` (or `z_spec`)
    anchor_raw = np.array([float(r.get("z_spec", r.get("final_score", 0.0))) for r in rows], dtype=np.float64)
    z_anchor_loc = _z_local(anchor_raw, lo=-3.5, hi=8.0)
    z_anchor_gap = z_anchor_loc - float(np.max(z_anchor_loc))
    order = np.argsort(z_anchor_loc)[::-1]
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    z_anchor_rank = 1.0 - ranks / max(float(n - 1), 1.0)
    top_v = np.sort(z_anchor_loc)[-min(n, 30) :]
    ex = np.exp(np.clip((top_v - float(np.max(top_v))) / 1.0, -20.0, 0.0))
    pr = ex / max(float(np.sum(ex)), 1e-12)
    z_anchor_ent = float(-np.sum(pr * np.log(np.maximum(pr, 1e-12))))
    ent_vec = np.full(n, z_anchor_ent, dtype=np.float64)

    # Stage-1 PubChem discriminators
    fpnet_z_raw = np.array([float(r.get("fpnet_z", 0.0)) for r in rows], dtype=np.float64)
    fp_mask = np.array([bool(r.get("has_fpnet", False)) or abs(float(r.get("fpnet_z", 0.0))) > 1e-6 for r in rows], dtype=bool)
    fpnet_z_loc = _z_local(fpnet_z_raw, mask=fp_mask)

    dreams_z_raw = np.array([float(r.get("dreams_z", 0.0)) for r in rows], dtype=np.float64)
    dreams_mask = np.array([bool(r.get("has_dreams", False)) or abs(float(r.get("dreams_z", 0.0))) > 1e-6 for r in rows], dtype=bool)
    dreams_z_loc = _z_local(dreams_z_raw, mask=dreams_mask)

    fp_cos = np.array([float(r.get("fp_cos", 0.0)) for r in rows], dtype=np.float64)
    fp_tan = np.array([float(r.get("fp_tan", 0.0)) for r in rows], dtype=np.float64)
    fz_gap = np.array([float(r.get("fz_gap", 0.0)) for r in rows], dtype=np.float64)
    fz_grp_ent = np.array([float(r.get("fz_grp_ent", 0.0)) for r in rows], dtype=np.float64)
    el_z_het = np.array([float(r.get("el_z_het", 0.0)) for r in rows], dtype=np.float64)

    # 4 custom neural architectures
    ms_raw = np.array([float(r.get("multispec_raw", 0.0)) for r in rows], dtype=np.float64)
    z_ms_loc = _z_local(ms_raw, mask=np.abs(ms_raw) > 1e-7)

    gms_raw = np.array([float(r.get("graph_ms_raw", 0.0)) for r in rows], dtype=np.float64)
    gms_mask = np.array([bool(r.get("graph_ms_scored", False)) or abs(float(r.get("graph_ms_raw", 0.0))) > 1e-7 for r in rows], dtype=bool)
    z_gms_loc = _z_local(gms_raw, mask=gms_mask)

    fw_raw = np.array([0.75 * float(r.get("forward_cos", 0.0)) + 0.25 * float(r.get("forward_top10", 0.0)) for r in rows], dtype=np.float64)
    fw_mask = np.array([bool(r.get("forward_scored", False)) or abs(float(r.get("forward_cos", 0.0))) > 1e-7 for r in rows], dtype=bool)
    z_fw_loc = _z_local(fw_raw, mask=fw_mask)

    gfw_raw = np.array([0.75 * float(r.get("graph_fwd_cos", 0.0)) + 0.25 * float(r.get("graph_fwd_top10", 0.0)) for r in rows], dtype=np.float64)
    gfw_mask = np.array([bool(r.get("graph_fwd_scored", False)) or abs(float(r.get("graph_fwd_cos", 0.0))) > 1e-7 for r in rows], dtype=bool)
    z_gfw_loc = _z_local(gfw_raw, mask=gfw_mask)

    graph_minus_morgan = 0.5 * (z_gms_loc + z_gfw_loc) - 0.5 * (z_ms_loc + z_fw_loc)
    fwd_minus_ctr = 0.5 * (z_fw_loc + z_gfw_loc) - 0.5 * (z_ms_loc + z_gms_loc)
    stack4 = np.stack([z_ms_loc, z_gms_loc, z_fw_loc, z_gfw_loc], axis=1)
    spec_agree_min = np.min(stack4, axis=1)
    spec_spread_std = np.std(stack4, axis=1)

    # Sanpier + x1full
    san_raw = np.array([float(r.get("sanpier_raw", 0.0)) for r in rows], dtype=np.float64)
    san_mask = np.array([bool(r.get("sanpier_scored", False)) for r in rows], dtype=bool)
    z_san_loc = _z_local(san_raw, mask=san_mask)
    has_san = san_mask.astype(np.float64)

    # ICEBERG 2.1 + GLACIER
    ice_mask = np.array([bool(r.get("has_ice", False)) for r in rows], dtype=bool)
    ice_raw = np.array([float(r.get("ice_score", 0.0)) if bool(r.get("has_ice", False)) else 0.0 for r in rows], dtype=np.float64)
    ice_z_all = _z_local(ice_raw, mask=ice_mask, lo=-3.0, hi=6.0)
    ice_z_form = _z_by_formula(ice_raw, ice_mask, formulas, lo=-3.0, hi=6.0)

    gl_mask = np.array([bool(r.get("has_gl", False)) for r in rows], dtype=bool)
    gl_raw = np.array([float(r.get("gl_score", 0.0)) if bool(r.get("has_gl", False)) else 0.0 for r in rows], dtype=np.float64)
    gl_z_all = _z_local(gl_raw, mask=gl_mask, lo=-3.0, hi=6.0)
    gl_z_form = _z_by_formula(gl_raw, gl_mask, formulas, lo=-3.0, hi=6.0)

    ig_agree_form = 0.5 * (ice_z_form + gl_z_form)
    has_ice = ice_mask.astype(np.float64)
    has_gl = gl_mask.astype(np.float64)

    # FR3to25
    fr_mask = np.array([bool(r.get("has_fr", False)) or abs(float(r.get("fr3to25_z", 0.0))) > 1e-7 for r in rows], dtype=bool)
    fr_raw = np.array([float(r.get("fr3to25_raw", r.get("fr3to25_z", 0.0))) for r in rows], dtype=np.float64)
    fr_z_all = _z_local(fr_raw, mask=fr_mask, lo=-3.0, hi=5.0)
    fr_z_form = _z_by_formula(fr_raw, fr_mask, formulas, lo=-3.0, hi=5.0)
    has_fr = fr_mask.astype(np.float64)

    # Exact & analog
    ap_raw = np.array([float(r.get("analog_prop", 0.0)) for r in rows], dtype=np.float64)
    ap_active = bool(n >= 2 and float(np.max(ap_raw)) >= 0.12 and float(np.std(ap_raw)) > 1e-5)
    z_ap_loc = _z_local(ap_raw, lo=-2.0, hi=6.0) if ap_active else np.zeros(n, dtype=np.float64)
    exact_cos = np.array([float(r.get("exact_cos", 0.0)) for r in rows], dtype=np.float64)
    exact_match = np.array([float(r.get("exact_match", 0)) for r in rows], dtype=np.float64)
    exact_match_log = np.log1p(np.maximum(exact_match, 0.0))
    has_strong_exact = ((exact_cos >= 0.72) & (exact_match >= 6)).astype(np.float64)

    # Priors & physics
    aprior_llr = np.array([float(r.get("aprior_llr", 0.0)) for r in rows], dtype=np.float64)
    aprior_z = _z_local(aprior_llr, lo=-3.0, hi=4.0)
    doc_pop = np.array([min(max(float(r.get("doc_pop_prior", r.get("doc_score", 0.0))), 0.0), 16.0) for r in rows], dtype=np.float64)
    doc_pop_z = _z_local(doc_pop, lo=-3.0, hi=5.0)
    np_bio = np.array([min(max(float(r.get("np_bio_bonus", 0.0)), 0.0), 3.2) for r in rows], dtype=np.float64)
    np_bio_z = _z_local(np_bio, lo=-2.0, hi=4.0)
    is_e180 = np.array([float(r.get("is_enveda180_only", 0.0)) for r in rows], dtype=np.float64)
    e180_pen_flag = ((is_e180 > 0.5) & (np_bio < 0.25) & (doc_pop < 2.0)).astype(np.float64)
    ppm_pen = np.array([float(r.get("ppm_pen", 0.0)) for r in rows], dtype=np.float64)

    phys_cov = np.array([float(r.get("phys_cov_int", 0.0)) for r in rows], dtype=np.float64)
    phys_t10 = np.array([float(r.get("phys_top10", 0.0)) for r in rows], dtype=np.float64)
    phys_nl = np.array([float(r.get("phys_nl", 0.0)) for r in rows], dtype=np.float64)
    phys_un = np.array([float(r.get("phys_unexp_major", 0.0)) for r in rows], dtype=np.float64)
    phys_mask = np.array([bool(r.get("phys_scored", False)) or abs(float(r.get("phys_cov_int", 0.0))) > 1e-7 for r in rows], dtype=bool)
    phys_z = _z_local(0.50 * phys_cov + 0.30 * phys_t10 + 0.20 * phys_nl - 0.30 * phys_un, mask=phys_mask, lo=-3.0, hi=5.0)
    cand_cnt_log = np.full(n, float(np.log1p(n)), dtype=np.float64)

    log_doc = np.log1p(doc_pop)
    feats = np.column_stack(
        [
            z_anchor_loc,
            z_anchor_gap,
            z_anchor_rank,
            ent_vec,
            fpnet_z_raw,
            fpnet_z_loc,
            dreams_z_raw,
            dreams_z_loc,
            fp_cos,
            fp_tan,
            fz_gap,
            fz_grp_ent,
            el_z_het,
            z_ms_loc,
            z_gms_loc,
            z_fw_loc,
            z_gfw_loc,
            graph_minus_morgan,
            fwd_minus_ctr,
            spec_agree_min,
            spec_spread_std,
            z_san_loc,
            has_san,
            ice_raw,
            ice_z_all,
            ice_z_form,
            gl_raw,
            gl_z_all,
            gl_z_form,
            ig_agree_form,
            has_ice,
            has_gl,
            fr_raw,
            fr_z_all,
            fr_z_form,
            has_fr,
            z_ap_loc,
            ap_raw,
            exact_cos,
            exact_match_log,
            has_strong_exact,
            aprior_llr,
            aprior_z,
            doc_pop,
            doc_pop_z,
            np_bio,
            np_bio_z,
            e180_pen_flag,
            ppm_pen,
            phys_z,
            same_form_cnt_log,
            cand_cnt_log,
            fpnet_z_loc * log_doc,
            fpnet_z_loc * np_bio,
            ig_agree_form * fpnet_z_loc,
            ig_agree_form * log_doc,
            ig_agree_form * np_bio,
            fz_grp_ent * log_doc,
            fz_grp_ent * np_bio,
            z_anchor_loc * aprior_llr,
        ]
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class CleanRoomLGBMV11Ranker:
    """Pure-text 11-channel LightGBM LambdaRank + Binary meta-ranker with exact-match leader protection."""

    def __init__(
        self,
        boosters: List[Tuple[str, object]],
        feature_names: Sequence[str],
        blend_alpha: float = 0.50,
        top_n: int = 40,
        bio_readd_weight: float = 0.22,
    ) -> None:
        self.boosters = boosters
        self.feature_names = list(feature_names)
        self.blend_alpha = float(blend_alpha)
        self.top_n = int(top_n)
        self.bio_readd_weight = float(bio_readd_weight)
        name_to_idx = {fn: i for i, fn in enumerate(FEATURE_NAMES_V11)}
        self._col_indices = [name_to_idx[fn] for fn in self.feature_names if fn in name_to_idx]

    @classmethod
    def load(cls, meta_json: Path) -> Optional["CleanRoomLGBMV11Ranker"]:
        if not meta_json.exists():
            return None
        try:
            import lightgbm as lgb
        except ImportError:
            return None
        with open(meta_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        feat_names = list(meta.get("feature_names", FEATURE_NAMES_V11))
        alpha = float(meta.get("blend_alpha", 0.50))
        top_n = int(meta.get("top_n", 40))
        bio_readd = float(meta.get("bio_readd_weight", 0.22))
        base_dir = meta_json.parent
        boosters: List[Tuple[str, object]] = []
        for rel_name in meta.get("booster_files", []):
            p = base_dir / rel_name
            if p.exists():
                kind = "bin" if "_bin_" in rel_name else "rank"
                boosters.append((kind, lgb.Booster(model_file=str(p))))
        if not boosters:
            return None
        return cls(
            boosters=boosters,
            feature_names=feat_names,
            blend_alpha=alpha,
            top_n=top_n,
            bio_readd_weight=bio_readd,
        )

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0 or not self.boosters:
            return np.zeros(len(X), dtype=np.float32)
        X_in = X[:, self._col_indices] if (X.shape[1] == len(FEATURE_NAMES_V11) and len(self._col_indices) != X.shape[1]) else X
        rank_acc = np.zeros(len(X_in), dtype=np.float64)
        bin_acc = np.zeros(len(X_in), dtype=np.float64)
        n_rank = 0
        n_bin = 0
        for kind, b in self.boosters:
            raw = np.asarray(b.predict(X_in), dtype=np.float64)
            if kind == "bin":
                p = np.clip(raw, 1e-6, 1.0 - 1e-6)
                bin_acc += np.log(p / (1.0 - p))
                n_bin += 1
            else:
                rank_acc += raw
                n_rank += 1
        if n_rank > 0 and n_bin > 0:
            r_z = _z_local(rank_acc / float(n_rank), lo=-4.0, hi=6.0)
            b_z = _z_local(bin_acc / float(n_bin), lo=-4.0, hi=6.0)
            return (0.55 * r_z + 0.45 * b_z).astype(np.float32)
        if n_rank > 0:
            return (rank_acc / float(n_rank)).astype(np.float32)
        return (bin_acc / float(n_bin)).astype(np.float32)

    def rerank_candidates(
        self,
        mol_candidates: Dict[str, List[dict]],
        blend_alpha: Optional[float] = None,
        exact_lock_cos: float = 0.92,
        exact_lock_peaks: int = 8,
    ) -> Dict[str, List[dict]]:
        alpha = self.blend_alpha if blend_alpha is None else float(blend_alpha)
        out: Dict[str, List[dict]] = {}
        for mid, rows in mol_candidates.items():
            if len(rows) < 2:
                out[mid] = rows
                continue
            cut = min(self.top_n, len(rows))
            head = [dict(r) for r in rows[:cut]]
            tail = rows[cut:]
            lock_r1 = (
                float(head[0].get("exact_cos", 0.0)) >= exact_lock_cos
                and int(head[0].get("exact_match", 0)) >= exact_lock_peaks
            )
            X = extract_v11_molecule_features(head)
            pred = self.predict_matrix(X).astype(np.float64)
            base = np.array([float(r.get("final_score", 0.0)) for r in head], dtype=np.float64)
            bio_vec = np.array([min(max(float(r.get("np_bio_bonus", 0.0)), 0.0), 3.2) for r in head], dtype=np.float64)
            b_sd = float(np.std(base))
            p_sd = float(np.std(pred))
            if b_sd > 1e-6 and p_sd > 1e-6:
                b_mu = float(np.mean(base))
                p_mu = float(np.mean(pred))
                p_aligned = b_mu + b_sd * ((pred - p_mu) / p_sd) + self.bio_readd_weight * bio_vec
                blended = (1.0 - alpha) * base + alpha * p_aligned
                for i, r in enumerate(head):
                    r["lgbm_v11_raw"] = float(pred[i])
                    if lock_r1 and i == 0:
                        r["final_score"] = max(float(base[0]), float(np.max(blended)) + 0.05)
                    else:
                        r["final_score"] = float(blended[i])
                head.sort(key=lambda x: x["final_score"], reverse=True)
            out[mid] = head + tail
        return out
