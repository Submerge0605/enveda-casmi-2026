"""Unit tests for v12 100%-coverage Inverted Peak Index analog search & calibrated exact lock."""

from __future__ import annotations

import numpy as np

from src.data.candidate_pool import FastSpectralLibraryIndex
from src.data.spectrum_utils import AdductConverter
from src.models.iceberg_glacier_channel import rerank_same_formula_isomers_cleanroom


def test_inverted_peak_index_finds_hidden_analog_and_blocks_self_echo() -> None:
    conv = AdductConverter()
    q_mzs = np.array([105.034, 133.065, 161.060, 189.055, 217.050, 245.081], dtype=np.float64)
    q_ints = np.array([0.45, 0.50, 0.45, 0.40, 0.30, 0.30], dtype=np.float32)
    q_ints = q_ints / np.linalg.norm(q_ints)
    q_pre = 301.107

    rng = np.random.default_rng(7)
    recs = []
    # 5,000 random distractors in +/-180 Da (old 1%-stride would miss the single true analog!)
    for i in range(5000):
        dm = float(rng.uniform(-150.0, 150.0))
        if abs(dm) < 1.0:
            dm = 25.0
        pmz = q_pre + dm
        mzs = np.sort(rng.uniform(70.0, max(90.0, pmz - 5.0), size=12))
        ints = np.full(12, 1.0 / np.sqrt(12.0), dtype=np.float32)
        recs.append(
            {
                "precursor_mz": pmz,
                "metric_ik14": f"DISTRACTOR{i:04d}",
                "smiles": "CCCCCC",
                "mzs": mzs,
                "ints": ints,
                "is_np": False,
            }
        )

    # One genuine mass-shifted analog (+14.01565 Da CH2 shift, sharing fragments + shifted NL peaks)
    analog_pre = q_pre + 14.01565
    analog_mzs = np.array([105.034, 133.065, 161.060, 189.055 + 14.01565, 217.050 + 14.01565, 245.081 + 14.01565])
    recs.append(
        {
            "precursor_mz": analog_pre,
            "metric_ik14": "TRUEANALOG0001",
            "smiles": "COc1ccccc1O",
            "mzs": analog_mzs,
            "ints": q_ints.copy(),
            "is_np": True,
        }
    )

    # One exact-mass isomer at same precursor_mz (must NOT enter analog_hits to prevent Tanimoto=1.0 self-echo!)
    recs.append(
        {
            "precursor_mz": q_pre + 0.0005,
            "metric_ik14": "SAME_MASS_ISOM",
            "smiles": "Oc1ccccc1O",
            "mzs": q_mzs.copy(),
            "ints": q_ints.copy(),
            "is_np": True,
        }
    )

    idx = FastSpectralLibraryIndex(conv)
    idx.build_from_records({"[M+H]+": recs})

    exact_hits, analog_hits = idx.search_exact_and_analog(q_mzs, q_ints, q_pre, "[M+H]+")
    assert "SAME_MASS_ISOM" in exact_hits
    an_smis = [s for s, _, _ in analog_hits]
    assert "COc1ccccc1O" in an_smis, "100%-coverage inverted index must find shifted analog among 5,000 distractors"
    assert "Oc1ccccc1O" not in an_smis, "Same-mass isomer must be excluded from analog_hits to prevent self-echo"


def test_iceberg_glacier_exact_lock_085_calibration() -> None:
    # At exact_cos=0.78 (< 0.85), Rank 1 is unlocked so ICEBERG+GLACIER can resolve isomers
    cands_unlocked = {
        "m1": [
            {"smiles": "CCO", "metric_ik14": "IK1", "formula": "C2H6O", "final_score": 2.0, "exact_cos": 0.78, "exact_match": 8},
            {"smiles": "COC", "metric_ik14": "IK2", "formula": "C2H6O", "final_score": 1.8, "exact_cos": 0.0, "exact_match": 0},
        ]
    }
    ice = {"m1": {"CCO": 0.1, "COC": 0.9}}
    gl = {"m1": {"CCO": 0.1, "COC": 0.9}}
    out_u, st_u = rerank_same_formula_isomers_cleanroom(cands_unlocked, ice, gl)
    assert st_u["exact_locked"] == 0
    assert out_u["m1"][0]["metric_ik14"] == "IK2"

    # At exact_cos=0.87 (>= 0.85, nm>=8), Rank 1 stays hard-protected
    cands_locked = {
        "m1": [
            {"smiles": "CCO", "metric_ik14": "IK1", "formula": "C2H6O", "final_score": 2.0, "exact_cos": 0.87, "exact_match": 8},
            {"smiles": "COC", "metric_ik14": "IK2", "formula": "C2H6O", "final_score": 1.8, "exact_cos": 0.0, "exact_match": 0},
        ]
    }
    out_l, st_l = rerank_same_formula_isomers_cleanroom(cands_locked, ice, gl)
    assert st_l["exact_locked"] == 1
    assert out_l["m1"][0]["metric_ik14"] == "IK1"


def test_omni_adduct_within_test_network_and_exact_lock_protection() -> None:
    from src.data.candidate_pool import MoleculeQuery
    from src.pipeline.network_sync import WithinTestMolecularNetwork

    mzs_a = np.array([105.034, 133.065, 161.060, 189.055, 217.050, 245.081], dtype=np.float64)
    ints_a = np.full(6, 1.0 / np.sqrt(6.0), dtype=np.float32)
    # Cross-adduct positive-mode neighbor ([M+NH4]+ shifted by +17.02655 + 14.01565 Da)
    shift = 31.0422
    mzs_b = np.array([105.034, 133.065, 161.060, 189.055 + shift, 217.050 + shift, 245.081 + shift], dtype=np.float64)
    q1 = MoleculeQuery(
        molecule_id="m_anchor",
        spectra=[{"mzs": mzs_a, "ints": ints_a, "precursor_mz": 301.107, "adduct": "[M+H]+", "ion_mode": "positive"}],
        consensus_neutral_mass=300.100,
        mass_spread_ppm=0.0,
        has_both_polarities=False,
    )
    q2 = MoleculeQuery(
        molecule_id="m_target",
        spectra=[{"mzs": mzs_b, "ints": ints_a, "precursor_mz": 301.107 + shift, "adduct": "[M+NH4]+", "ion_mode": "positive"}],
        consensus_neutral_mass=314.115,
        mass_spread_ppm=0.0,
        has_both_polarities=False,
    )
    net = WithinTestMolecularNetwork(min_sim=0.62, min_matched_peaks=6, max_delta_mz=200.0)
    edges = net.build([q1, q2])
    assert "m_target" in edges and len(edges["m_target"]) == 1
    assert "|" in edges["m_target"][0].adduct

    # Verify exact-locked Rank-1 is NEVER displaced by neighbor propagation
    mol_cands = {
        "m_anchor": [
            {"smiles": "COc1ccccc1O", "metric_ik14": "ANC1", "final_score": 5.0, "exact_cos": 0.90, "exact_match": 8},
            {"smiles": "CCCCCC", "metric_ik14": "ANC2", "final_score": 2.0, "exact_cos": 0.0, "exact_match": 0},
        ],
        "m_target": [
            {"smiles": "CCCCCC", "metric_ik14": "LOCKED_R1", "final_score": 2.0, "exact_cos": 0.94, "exact_match": 10},
            {"smiles": "COc1ccccc1O", "metric_ik14": "NEIGHBOR_MATCH", "final_score": 1.9, "exact_cos": 0.0, "exact_match": 0},
        ],
    }
    updated = net.propagate_scores(mol_cands, prop_weight=0.50)
    assert updated["m_target"][0]["metric_ik14"] == "LOCKED_R1"


def test_purespec_v14_tri_ranker_zero_doc_bio_and_exact_lock() -> None:
    from pathlib import Path
    from src.models.pure_spec_tri_ranker import CleanRoomPureSpecTriRanker

    meta_p = Path("configs/purespec_v14_meta.json")
    assert meta_p.exists()
    ranker = CleanRoomPureSpecTriRanker.load(meta_p)
    assert ranker is not None
    assert len(ranker.boosters) == 10
    for fn in ranker.feature_names:
        assert not any(bad in fn.lower() for bad in ("doc", "bio", "exact", "e180"))

    # Verify doc_pop_prior changes do NOT alter pure-spectral tri_z, and exact-locked R1 stays protected
    rows_a = [
        {"smiles": "CCO", "metric_ik14": "A", "formula": "C2H6O", "z_spec": 2.0, "final_score": 4.0, "prior_exact_offset": 2.0, "exact_cos": 0.90, "exact_match": 8, "doc_pop_prior": 15.0, "np_bio_bonus": 3.0, "fpnet_z": 2.5, "analog_prop": 0.1, "ice_score": 0.2, "has_ice": True, "gl_score": 0.2, "has_gl": True, "fr_raw": 0.1, "has_fr": True},
        {"smiles": "COC", "metric_ik14": "B", "formula": "C2H6O", "z_spec": 1.8, "final_score": 2.0, "prior_exact_offset": 0.2, "exact_cos": 0.0, "exact_match": 0, "doc_pop_prior": 0.0, "np_bio_bonus": 0.0, "fpnet_z": 3.0, "analog_prop": 0.9, "ice_score": 0.95, "has_ice": True, "gl_score": 0.95, "has_gl": True, "fr_raw": 0.9, "has_fr": True},
    ]
    rows_b = [dict(r, doc_pop_prior=0.0, np_bio_bonus=0.0) for r in rows_a]
    out_a = ranker.rerank_candidates({"m1": rows_a})
    out_b = ranker.rerank_candidates({"m1": rows_b})
    assert out_a["m1"][0]["metric_ik14"] == "A"  # exact-locked protected
    assert abs(out_a["m1"][0]["purespec_tri_z"] - out_b["m1"][0]["purespec_tri_z"]) < 1e-6  # 100% invariant to doc/bio!


def test_multifp_analog_propagation_distinguishes_regioisomers() -> None:
    from src.pipeline.inference import _compute_analog_tanimoto_prop

    # Para-substituted analog vs ortho/para regioisomer candidates
    analog_hits = {"CCc1ccc(O)cc1": 0.85}
    cands = ["Cc1ccc(O)cc1", "Cc1ccccc1O", "CCCCCC"]
    sc = _compute_analog_tanimoto_prop(cands, analog_hits)
    assert sc.shape == (3,)
    assert sc[0] > sc[1] > sc[2] > 0.0


def test_purespec_v15_quad_ranker_zero_anchor_and_cross_formula_ig() -> None:
    from pathlib import Path
    import pytest
    from src.models.pure_spec_tri_ranker import CleanRoomPureSpecTriRanker

    meta_p = Path("configs/purespec_v15_meta.json")
    assert meta_p.exists()
    ranker = CleanRoomPureSpecTriRanker.load(meta_p)
    assert ranker is not None
    assert ranker.mode == "quad_v15"
    assert ranker.top_n == 60
    assert len(ranker.boosters) == 10
    for fn in ranker.feature_names:
        assert not any(bad in fn.lower() for bad in ("doc", "bio", "exact", "e180", "anchor", "aprior"))

    # Hard anti-shortcut guard refuses z_anchor_loc in quad_v15 mode
    with pytest.raises(ValueError):
        CleanRoomPureSpecTriRanker(
            boosters=ranker.boosters,
            feature_names=["z_anchor_loc"],
            ridge_coef=np.zeros(1),
            ridge_intercept=0.0,
            mode="quad_v15",
        )

    # Cross-formula ICEBERG+GLACIER+FRNet+AP overrides wrong formula when exact_cos < 0.92; invariant to doc/bio!
    rows_a = [
        {"smiles": "CCO", "metric_ik14": "WRONG_F", "formula": "C2H6O", "z_spec": 2.4, "final_score": 2.6, "prior_exact_offset": 0.2, "exact_cos": 0.0, "exact_match": 0, "doc_pop_prior": 10.0, "np_bio_bonus": 2.0, "fpnet_z": 3.0, "analog_prop": 0.1, "ice_score": 0.1, "has_ice": True, "gl_score": 0.1, "has_gl": True, "fr_raw": 0.1, "has_fr": True},
        {"smiles": "CCN", "metric_ik14": "TRUE_F", "formula": "C2H7N", "z_spec": 1.6, "final_score": 1.8, "prior_exact_offset": 0.2, "exact_cos": 0.0, "exact_match": 0, "doc_pop_prior": 1.0, "np_bio_bonus": 0.0, "fpnet_z": 2.6, "analog_prop": 0.9, "ice_score": 0.95, "has_ice": True, "gl_score": 0.95, "has_gl": True, "fr_raw": 0.95, "has_fr": True},
    ]
    rows_b = [dict(r, doc_pop_prior=0.0, np_bio_bonus=0.0) for r in rows_a]
    out_a = ranker.rerank_candidates({"m1": rows_a})
    out_b = ranker.rerank_candidates({"m1": rows_b})
    assert out_a["m1"][0]["metric_ik14"] == "TRUE_F"
    assert abs(out_a["m1"][0]["purespec_tri_z"] - out_b["m1"][0]["purespec_tri_z"]) < 1e-6
