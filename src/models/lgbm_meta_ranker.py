"""Clean-Room MIT 2nd-Stage Anchor-Residual LightGBM LambdaRank Meta-Ranker.

Zero pickle serialization: stores boosters strictly as pure-text LightGBM model files
(`lgbm_meta_v8_fold*.txt`) + pure-JSON metadata (`lgbm_meta_v8_meta.json`).

Uses scale-invariant Anchor-Residual features (`z_anchor_loc`, `z_anchor_gap`, `z_anchor_rank`,
`z_anchor_ent`, orthogonal neural consensus/disagreement, `APRIOR`, `doc_pop_prior`,
`np_bio_bonus`, `E180X`, `exact_cos`, `analog_prop`, `ppm_pen`, `phys_*`, and key non-linear
interactions) so a meta-ranker trained strictly OOF on local neural folds generalizes cleanly
when `FPNet + DreaMS + Sanpier` are additionally absorbed into `z_anchor` on Kaggle.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

FEATURE_NAMES_V8: Tuple[str, ...] = (
    "z_anchor_loc",
    "z_anchor_gap",
    "z_anchor_rank",
    "z_anchor_ent",
    "z_ms_loc",
    "z_gms_loc",
    "z_fw_loc",
    "z_gfw_loc",
    "graph_minus_morgan",
    "fwd_minus_ctr",
    "spec_agree_min",
    "spec_spread_std",
    "z_ap_loc",
    "analog_prop",
    "exact_cos",
    "exact_match_log",
    "has_strong_exact",
    "aprior_llr",
    "aprior_z",
    "doc_pop_prior",
    "doc_pop_z",
    "np_bio_bonus",
    "np_bio_z",
    "is_e180_only",
    "e180_pen_flag",
    "ppm_pen",
    "phys_cov_int",
    "phys_top10",
    "phys_nl",
    "phys_unexp_major",
    "phys_z",
    "anchor_x_bio",
    "anchor_x_doc",
    "anchor_x_aprior",
    "anchor_x_exact",
    "gap_x_bio",
    "ent_x_bio",
    "cand_count_log",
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


def extract_molecule_meta_features(rows: Sequence[dict]) -> np.ndarray:
    """Build `(N, len(FEATURE_NAMES_V8))` float32 feature matrix for one molecule's candidates."""
    n = len(rows)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES_V8)), dtype=np.float32)

    z_spec = np.array([float(r.get("z_spec", r.get("final_score", 0.0))) for r in rows], dtype=np.float64)
    z_anchor_loc = _z_local(z_spec, lo=-3.5, hi=8.0)
    z_anchor_gap = z_anchor_loc - float(np.max(z_anchor_loc))
    order = np.argsort(z_anchor_loc)[::-1]
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    z_anchor_rank = 1.0 - ranks / max(float(n - 1), 1.0)

    top_v = np.sort(z_anchor_loc)[-min(n, 30) :]
    ex = np.exp(np.clip((top_v - float(np.max(top_v))) / 1.0, -20.0, 0.0))
    pr = ex / max(float(np.sum(ex)), 1e-12)
    z_anchor_ent = float(-np.sum(pr * np.log(np.maximum(pr, 1e-12))))

    ms_raw = np.array([float(r.get("multispec_raw", 0.0)) for r in rows], dtype=np.float64)
    ms_mask = np.abs(ms_raw) > 1e-7
    z_ms_loc = _z_local(ms_raw, mask=ms_mask)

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

    ap_raw = np.array([float(r.get("analog_prop", 0.0)) for r in rows], dtype=np.float64)
    ap_active = bool(n >= 2 and float(np.max(ap_raw)) >= 0.12 and float(np.std(ap_raw)) > 1e-5)
    z_ap_loc = _z_local(ap_raw, lo=-2.0, hi=6.0) if ap_active else np.zeros(n, dtype=np.float64)

    exact_cos = np.array([float(r.get("exact_cos", 0.0)) for r in rows], dtype=np.float64)
    exact_match = np.array([float(r.get("exact_match", 0)) for r in rows], dtype=np.float64)
    exact_match_log = np.log1p(np.maximum(exact_match, 0.0))
    has_strong_exact = ((exact_cos >= 0.72) & (exact_match >= 6)).astype(np.float64)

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
    phys_comb = 0.50 * phys_cov + 0.30 * phys_t10 + 0.20 * phys_nl - 0.30 * phys_un
    phys_z = _z_local(phys_comb, mask=phys_mask, lo=-3.0, hi=5.0)

    cand_cnt_log = np.full(n, float(np.log1p(n)), dtype=np.float64)
    ent_vec = np.full(n, z_anchor_ent, dtype=np.float64)

    feats = np.column_stack(
        [
            z_anchor_loc,
            z_anchor_gap,
            z_anchor_rank,
            ent_vec,
            z_ms_loc,
            z_gms_loc,
            z_fw_loc,
            z_gfw_loc,
            graph_minus_morgan,
            fwd_minus_ctr,
            spec_agree_min,
            spec_spread_std,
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
            is_e180,
            e180_pen_flag,
            ppm_pen,
            phys_cov,
            phys_t10,
            phys_nl,
            phys_un,
            phys_z,
            z_anchor_loc * np_bio,
            z_anchor_loc * np.log1p(doc_pop),
            z_anchor_loc * aprior_llr,
            z_anchor_loc * exact_cos,
            z_anchor_gap * np_bio,
            ent_vec * np_bio,
            cand_cnt_log,
        ]
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class CleanRoomLGBMMetaRanker:
    """Ensemble of pure-text LightGBM ranker/binary boosters with conservative linear-anchor blend."""

    def __init__(
        self,
        boosters: List[Tuple[str, object]],
        feature_names: Sequence[str],
        blend_alpha: float = 0.35,
    ) -> None:
        self.boosters = boosters
        self.feature_names = list(feature_names)
        self.blend_alpha = float(blend_alpha)

    @classmethod
    def load(cls, meta_json: Path) -> Optional["CleanRoomLGBMMetaRanker"]:
        if not meta_json.exists():
            return None
        try:
            import lightgbm as lgb
        except ImportError:
            return None
        with open(meta_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        feat_names = list(meta.get("feature_names", FEATURE_NAMES_V8))
        alpha = float(meta.get("blend_alpha", 0.35))
        base_dir = meta_json.parent
        boosters: List[Tuple[str, object]] = []
        for rel_name in meta.get("booster_files", []):
            p = base_dir / rel_name
            if p.exists():
                kind = "bin" if "_bin_" in rel_name else "rank"
                boosters.append((kind, lgb.Booster(model_file=str(p))))
        if not boosters:
            return None
        return cls(boosters=boosters, feature_names=feat_names, blend_alpha=alpha)

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0 or not self.boosters:
            return np.zeros(len(X), dtype=np.float32)
        rank_acc = np.zeros(len(X), dtype=np.float64)
        bin_acc = np.zeros(len(X), dtype=np.float64)
        n_rank = 0
        n_bin = 0
        for kind, b in self.boosters:
            raw = np.asarray(b.predict(X), dtype=np.float64)
            if kind == "bin":
                p = np.clip(raw, 1e-6, 1.0 - 1e-6)
                bin_acc += np.log(p / (1.0 - p))
                n_bin += 1
            else:
                rank_acc += raw
                n_rank += 1
        if n_rank > 0 and n_bin > 0:
            r_m = rank_acc / float(n_rank)
            b_m = bin_acc / float(n_bin)
            r_z = (r_m - float(np.mean(r_m))) / (float(np.std(r_m)) + 1e-6)
            b_z = (b_m - float(np.mean(b_m))) / (float(np.std(b_m)) + 1e-6)
            return (0.55 * r_z + 0.45 * b_z).astype(np.float32)
        if n_rank > 0:
            return (rank_acc / float(n_rank)).astype(np.float32)
        return (bin_acc / float(n_bin)).astype(np.float32)

    def rerank_candidates(
        self,
        mol_candidates: Dict[str, List[dict]],
        blend_alpha: Optional[float] = None,
    ) -> Dict[str, List[dict]]:
        """Conservatively blend LightGBM meta-ranker z-score onto the Full-Window-Anchored linear score."""
        alpha = self.blend_alpha if blend_alpha is None else float(blend_alpha)
        out: Dict[str, List[dict]] = {}
        for mid, rows in mol_candidates.items():
            if len(rows) < 2:
                out[mid] = rows
                continue
            X = extract_molecule_meta_features(rows)
            raw_lgb = self.predict_matrix(X)
            base_s = np.array([float(r.get("final_score", 0.0)) for r in rows], dtype=np.float64)
            sd_base = max(float(np.std(base_s)), 0.50)
            mu_base = float(np.mean(base_s))
            sd_lgb = float(np.std(raw_lgb))
            if sd_lgb < 1e-6:
                out[mid] = rows
                continue
            lgb_on_base = mu_base + sd_base * ((raw_lgb - float(np.mean(raw_lgb))) / sd_lgb)

            new_rows: List[dict] = []
            for i, r in enumerate(rows):
                d = dict(r)
                d["lgbm_raw"] = float(raw_lgb[i])
                # Preserve hard verified exact-match leaders intact
                if float(d.get("exact_cos", 0.0)) >= 0.75 and int(d.get("exact_match", 0)) >= 6:
                    d["final_score"] = float(base_s[i])
                else:
                    d["final_score"] = float((1.0 - alpha) * base_s[i] + alpha * lgb_on_base[i])
                new_rows.append(d)
            new_rows.sort(key=lambda x: x["final_score"], reverse=True)
            out[mid] = new_rows
        return out
