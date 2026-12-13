"""Unit tests for v17 breakthrough fixes: gap-guarded exact lock, singleton IG non-burial,
outsider-safe v4b Two-Engine blend, ppm_pen clipping, and purespec_v17_meta.json loading.
"""

from pathlib import Path
import numpy as np

from notebooks.kaggle_optionA_cleanroom import blend_v4b_post_purespec
from src.models.formula_overlay import is_exact_rank1_locked
from src.models.pure_spec_tri_ranker import CleanRoomPureSpecTriRanker, _impute_missing_bottom
from src.pipeline.inference import compute_timstof_mass_penalty


def test_gap_guarded_exact_lock_blocks_ambiguous_isomer_ties() -> None:
    # Unique high-precision Class-1 hit -> locked
    uniq = [
        {"exact_cos": 0.96, "exact_match": 12},
        {"exact_cos": 0.60, "exact_match": 8},
    ]
    assert is_exact_rank1_locked(uniq) is True

    # Ambiguous Class-2 positional-isomer tie (0.95 vs 0.92, gap=0.03 < 0.08) -> NOT locked!
    ambig = [
        {"exact_cos": 0.95, "exact_match": 12},
        {"exact_cos": 0.92, "exact_match": 11},
    ]
    assert is_exact_rank1_locked(ambig) is False

    # Moderate match (0.88 < 0.94) -> NOT locked!
    mod = [
        {"exact_cos": 0.88, "exact_match": 10},
        {"exact_cos": 0.10, "exact_match": 2},
    ]
    assert is_exact_rank1_locked(mod) is False


def test_singleton_formula_not_buried_by_missing_ig_imputation() -> None:
    vals = np.array([1.2, 0.5, 0.0, 0.0], dtype=np.float64)
    valid = np.array([True, True, False, False], dtype=bool)
    # Candidate 2 is multi-isomer (failed scoring -> min-1.0 = -0.5); Candidate 3 is singleton (stays neutral 0.0!)
    multi_iso = np.array([True, True, True, False], dtype=bool)
    imp = _impute_missing_bottom(vals, valid, multi_isomer_mask=multi_iso)
    assert np.isclose(imp[2], -0.5)
    assert np.isclose(imp[3], 0.0)


def test_ppm_penalty_clipped_and_v8_5ppm_free_zone() -> None:
    assert compute_timstof_mass_penalty(-1.5) == 0.0
    assert compute_timstof_mass_penalty(3.4) == 0.0
    assert compute_timstof_mass_penalty(100000.0) == 25.0


def test_two_engine_v4b_blend_preserves_strong_pubchem_outsider() -> None:
    # Candidate 0 is a strong PubChem outsider (has_v4b=False, final_score=6.0);
    # Candidates 1 & 2 are v4b pool candidates (has_v4b=True).
    # Outsider must NOT be buried by missing v4b score, while v4b can reorder pool candidates 1 vs 2!
    rows = [
        {"metric_ik14": "OUT" + "A" * 11, "final_score": 6.0, "has_v4b": False, "exact_cos": 0.0, "exact_match": 0},
        {"metric_ik14": "P01" + "B" * 11, "final_score": 2.5, "has_v4b": True, "v4b_raw": -1.0, "exact_cos": 0.0, "exact_match": 0},
        {"metric_ik14": "P02" + "C" * 11, "final_score": 2.4, "has_v4b": True, "v4b_raw": 4.0, "exact_cos": 0.0, "exact_match": 0},
    ]
    out, stats = blend_v4b_post_purespec({"m1": rows}, w_v4b=0.48, outsider_offset=-0.25)
    assert out["m1"][0]["metric_ik14"].startswith("OUT")
    assert out["m1"][1]["metric_ik14"].startswith("P02")
    assert stats["touched"] == 1


def test_purespec_v17_meta_loads_cleanly_with_gap_guarded_defaults() -> None:
    cfg = Path("configs/purespec_v17_meta.json")
    assert cfg.exists()
    rk = CleanRoomPureSpecTriRanker.load(cfg)
    assert rk is not None
    assert rk.mode == "quad_v17"
    assert rk.top_n == 60
    assert np.isclose(rk.exact_lock_cos, 0.94)
    assert rk.exact_lock_peaks == 10
    assert np.all(rk.ridge_coef >= -1e-9)
