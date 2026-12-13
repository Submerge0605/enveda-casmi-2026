"""Unit tests for Clean-Room v11 full-11-channel LightGBM meta-ranker & FR3to25 feature scoring."""

from __future__ import annotations

import numpy as np

from src.models.lgbm_meta_v11 import (
    FEATURE_NAMES_V11,
    CleanRoomLGBMV11Ranker,
    extract_v11_molecule_features,
)


def test_v11_feature_extraction_shape_and_formula_z():
    rows = [
        {
            "metric_ik14": "A" * 14,
            "smiles": "CCO",
            "formula": "C2H6O",
            "final_score": 2.5,
            "z_spec": 2.0,
            "fpnet_z": 3.1,
            "has_fpnet": True,
            "dreams_z": 2.4,
            "has_dreams": True,
            "fp_cos": 0.72,
            "fp_tan": 0.58,
            "fz_gap": 0.0,
            "fz_grp_ent": 1.1,
            "el_z_het": 0.8,
            "multispec_raw": 1.2,
            "graph_ms_raw": 1.5,
            "graph_ms_scored": True,
            "forward_cos": 0.61,
            "forward_top10": 0.55,
            "forward_scored": True,
            "graph_fwd_cos": 0.67,
            "graph_fwd_top10": 0.62,
            "graph_fwd_scored": True,
            "sanpier_raw": 1.8,
            "sanpier_scored": True,
            "ice_score": 0.85,
            "has_ice": True,
            "gl_score": 0.79,
            "has_gl": True,
            "fr3to25_raw": 0.90,
            "has_fr": True,
            "doc_pop_prior": 8.0,
            "np_bio_bonus": 1.5,
            "aprior_llr": 0.35,
            "exact_cos": 0.0,
            "exact_match": 0,
        },
        {
            "metric_ik14": "B" * 14,
            "smiles": "COC",
            "formula": "C2H6O",
            "final_score": 2.1,
            "z_spec": 1.7,
            "fpnet_z": 2.4,
            "has_fpnet": True,
            "dreams_z": 1.1,
            "has_dreams": True,
            "ice_score": 0.35,
            "has_ice": True,
            "gl_score": 0.41,
            "has_gl": True,
            "fr3to25_raw": 0.10,
            "has_fr": True,
            "doc_pop_prior": 10.0,
            "np_bio_bonus": 0.5,
        },
        {
            "metric_ik14": "C" * 14,
            "smiles": "CCC",
            "formula": "C3H8",
            "final_score": 1.2,
            "z_spec": 1.0,
            "fpnet_z": 1.0,
            "has_fpnet": True,
            "has_ice": False,
            "has_gl": False,
            "has_fr": False,
        },
    ]
    X = extract_v11_molecule_features(rows)
    assert X.shape == (3, len(FEATURE_NAMES_V11))
    assert np.all(np.isfinite(X))
    ice_f_idx = FEATURE_NAMES_V11.index("ice_z_form")
    gl_f_idx = FEATURE_NAMES_V11.index("gl_z_form")
    # Candidate A beats same-formula isomer B on both ICEBERG & GLACIER; single-formula C is 0.0
    assert X[0, ice_f_idx] > 0.5 and X[1, ice_f_idx] < -0.5 and abs(X[2, ice_f_idx]) < 1e-6
    assert X[0, gl_f_idx] > 0.5 and X[1, gl_f_idx] < -0.5 and abs(X[2, gl_f_idx]) < 1e-6


def test_v11_ranker_exact_lock_and_rerank():
    class _StubBooster:
        def predict(self, X):
            # Intentionally prefer candidate 1 over candidate 0
            return np.array([-2.0, 3.0], dtype=np.float64)

    ranker = CleanRoomLGBMV11Ranker([("rank", _StubBooster())], FEATURE_NAMES_V11, blend_alpha=0.80)
    mol_cands = {
        "m_locked": [
            {"metric_ik14": "A" * 14, "smiles": "CCO", "final_score": 4.0, "exact_cos": 0.94, "exact_match": 10},
            {"metric_ik14": "B" * 14, "smiles": "COC", "final_score": 3.5, "exact_cos": 0.0, "exact_match": 0},
        ],
        "m_free": [
            {"metric_ik14": "A" * 14, "smiles": "CCO", "final_score": 4.0, "exact_cos": 0.80, "exact_match": 6},
            {"metric_ik14": "B" * 14, "smiles": "COC", "final_score": 3.5, "exact_cos": 0.0, "exact_match": 0},
        ],
    }
    res = ranker.rerank_candidates(mol_cands)
    assert res["m_locked"][0]["metric_ik14"] == "A" * 14
    assert res["m_free"][0]["metric_ik14"] == "B" * 14


def test_v11_real_saved_boosters_load_and_slice_49_features():
    from pathlib import Path
    meta_p = Path("configs/lgbm_meta_v11_meta.json")
    assert meta_p.exists()
    ranker = CleanRoomLGBMV11Ranker.load(meta_p)
    assert ranker is not None
    assert len(ranker.boosters) == 10
    assert len(ranker.feature_names) == 49
    assert len(ranker._col_indices) == 49
    # Verify exact_cos and np_bio are excluded from tree inputs
    assert all("exact" not in f and "bio" not in f for f in ranker.feature_names)
    mol_cands = {
        "m1": [
            {"metric_ik14": "A" * 14, "smiles": "CCO", "formula": "C2H6O", "final_score": 2.5, "z_spec": 2.0, "fpnet_z": 3.0, "doc_pop_prior": 6.0, "np_bio_bonus": 1.0},
            {"metric_ik14": "B" * 14, "smiles": "COC", "formula": "C2H6O", "final_score": 2.0, "z_spec": 1.5, "fpnet_z": 2.0, "doc_pop_prior": 2.0, "np_bio_bonus": 0.0},
        ]
    }
    out = ranker.rerank_candidates(mol_cands)
    assert len(out["m1"]) == 2
    assert np.isfinite(out["m1"][0]["final_score"])

