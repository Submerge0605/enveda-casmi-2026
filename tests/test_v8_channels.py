"""Clean-Room unit tests for v8 components (APRIOR, UNIQ 1.1, ICEBERG/GLACIER rerank, LightGBM meta-ranker, DreaMS/E180X fusion)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from notebooks.kaggle_optionA_cleanroom import fuse_standardized_channels
from src.data.candidate_pool import MoleculeQuery
from src.features.adduct_prior import CleanRoomAdductPrior
from src.models.iceberg_glacier_channel import rerank_same_formula_isomers_cleanroom
from src.models.lgbm_meta_ranker import FEATURE_NAMES_V8, CleanRoomLGBMMetaRanker, extract_molecule_meta_features
from src.pipeline.network_sync import resolve_global_uniqueness_v11


def test_aprior_json_and_polarity_direction():
    cfg = Path("configs/aprior_cleanroom.json")
    assert cfg.exists(), "configs/aprior_cleanroom.json should be trained and present"
    model = CleanRoomAdductPrior.from_json(cfg)
    # Acidic carboxylic acid favors negative mode vs basic amine favoring positive mode
    acid = "O=C(O)c1ccccc1O"
    amine = "CCN(CC)CCc1ccccc1"
    q_neg = MoleculeQuery(
        molecule_id="q_neg",
        consensus_neutral_mass=138.0317,
        mass_spread_ppm=0.5,
        has_both_polarities=False,
        spectra=[
            {"adduct": "[M-H]-", "ion_mode": "negative", "precursor_mz": 137.024, "mzs": np.array([93.0]), "ints": np.array([1.0])},
            {"adduct": "[M-H]-", "ion_mode": "negative", "precursor_mz": 137.024, "mzs": np.array([65.0]), "ints": np.array([0.8])},
        ],
    )
    scores = model.score_candidates(q_neg, [acid, amine])
    assert scores.shape == (2,)
    assert float(scores[0]) > float(scores[1])


def test_uniq_v11_resolves_rank1_and_protects_exact_leader():
    # Two distinct molecules both have quercetin at Rank 1; mol_A has exact match, mol_B is ambiguous
    q_smi = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    alt_smi = "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    cands = {
        "mol_A": [
            {"smiles": q_smi, "metric_ik14": "REFJWTPEDVJJIY", "final_score": 5.0, "exact_cos": 0.85, "exact_match": 10},
            {"smiles": alt_smi, "metric_ik14": "IQPNAANSBPBGFQ", "final_score": 2.0, "exact_cos": 0.0, "exact_match": 0},
        ],
        "mol_B": [
            {"smiles": q_smi, "metric_ik14": "REFJWTPEDVJJIY", "final_score": 3.1, "exact_cos": 0.0, "exact_match": 0},
            {"smiles": alt_smi, "metric_ik14": "IQPNAANSBPBGFQ", "final_score": 2.8, "exact_cos": 0.0, "exact_match": 0},
        ],
    }
    preds = resolve_global_uniqueness_v11(cands, max_weak_margin=0.70, top_k_submit=25)
    assert preds["mol_A"][0] == q_smi
    assert preds["mol_B"][0] == alt_smi


def test_iceberg_glacier_slot_preserving_and_exact_lock():
    s1 = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"  # C15H10O7
    s2 = "O=c1c(O)c(-c2cc(O)c(O)cc2)oc2cc(O)cc(O)c12"  # C15H10O7 isomer (distinct connectivity)
    s2 = "O=c1c(O)c(-c2ccc(O)cc2O)oc2cc(O)cc(O)c12"    # morin C15H10O7
    s3 = "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"    # luteolin C15H10O6 (different formula)
    mol_cands = {
        "m1": [
            {"smiles": s1, "metric_ik14": "IK1", "formula": "C15H10O7", "final_score": 4.0, "exact_cos": 0.0, "exact_match": 0},
            {"smiles": s3, "metric_ik14": "IK3", "formula": "C15H10O6", "final_score": 3.5, "exact_cos": 0.0, "exact_match": 0},
            {"smiles": s2, "metric_ik14": "IK2", "formula": "C15H10O7", "final_score": 3.2, "exact_cos": 0.0, "exact_match": 0},
        ],
        "m_exact": [
            {"smiles": s1, "metric_ik14": "IK1", "formula": "C15H10O7", "final_score": 8.0, "exact_cos": 0.94, "exact_match": 9},
            {"smiles": s2, "metric_ik14": "IK2", "formula": "C15H10O7", "final_score": 3.0, "exact_cos": 0.0, "exact_match": 0},
        ],
    }
    ice = {"m1": {s1: 0.10, s2: 0.90, s3: 0.50}, "m_exact": {s1: 0.10, s2: 0.95}}
    gl = {"m1": {s1: 0.15, s2: 0.88, s3: 0.45}, "m_exact": {s1: 0.10, s2: 0.95}}
    reranked, stats = rerank_same_formula_isomers_cleanroom(mol_cands, ice, gl, lam_ice=0.6, lam_gl=0.6)
    # In m1, s2 swaps into s1's slot (index 0), while different-formula s3 stays strictly at slot 1!
    assert reranked["m1"][0]["smiles"] == s2
    assert reranked["m1"][1]["smiles"] == s3
    assert reranked["m1"][2]["smiles"] == s1
    # In m_exact, Rank-1 exact match is protected!
    assert reranked["m_exact"][0]["smiles"] == s1
    assert stats["exact_locked"] == 1


def test_fuse_v8_dreams_aprior_e180x_and_lgbm_feature_matrix():
    rows = [
        {
            "molecule_id": "m1",
            "metric_ik14": "IK_SYN",
            "smiles": "CCCCCC",
            "fpnet_z": 2.0,
            "has_fpnet": True,
            "dreams_z": 1.0,
            "has_dreams": True,
            "fp_cos": 0.40,
            "fp_tan": 0.30,
            "multispec_raw": 0.5,
            "graph_ms_raw": 0.4,
            "graph_ms_scored": True,
            "forward_cos": 0.5,
            "forward_top10": 0.4,
            "forward_scored": True,
            "graph_fwd_cos": 0.5,
            "graph_fwd_top10": 0.4,
            "graph_fwd_scored": True,
            "aprior_llr": -0.5,
            "doc_score": 0.5,
            "np_bio_bonus": 0.0,
            "is_enveda180_only": 1.0,
            "exact_cos": 0.0,
            "exact_match": 0,
            "ppm_pen": 0.0,
        },
        {
            "molecule_id": "m1",
            "metric_ik14": "IK_NP",
            "smiles": "CCCCCO",
            "fpnet_z": 2.0,
            "has_fpnet": True,
            "dreams_z": 3.0,
            "has_dreams": True,
            "fp_cos": 0.70,
            "fp_tan": 0.55,
            "multispec_raw": 0.5,
            "graph_ms_raw": 0.6,
            "graph_ms_scored": True,
            "forward_cos": 0.5,
            "forward_top10": 0.4,
            "forward_scored": True,
            "graph_fwd_cos": 0.6,
            "graph_fwd_top10": 0.5,
            "graph_fwd_scored": True,
            "aprior_llr": 0.8,
            "doc_score": 2.0,
            "np_bio_bonus": 1.5,
            "is_enveda180_only": 0.0,
            "exact_cos": 0.0,
            "exact_match": 0,
            "ppm_pen": 0.0,
        },
    ]
    fused = fuse_standardized_channels({"m1": rows}, w_bio=0.45, w_e180x=0.55, w_aprior=0.22)
    assert fused["m1"][0]["metric_ik14"] == "IK_NP"
    X = extract_molecule_meta_features(fused["m1"])
    assert X.shape == (2, len(FEATURE_NAMES_V8))
    assert np.all(np.isfinite(X))

    meta_p = Path("configs/lgbm_meta_v8_meta.json")
    if meta_p.exists():
        ranker = CleanRoomLGBMMetaRanker.load(meta_p)
        assert ranker is not None and len(ranker.boosters) == 10
        reranked = ranker.rerank_candidates(fused)
        assert reranked["m1"][0]["metric_ik14"] == "IK_NP"
        assert "lgbm_raw" in reranked["m1"][0]


def test_vt0_conservative_slot_gate():
    from src.class3.vt0_channel import gate_vt0_candidates_conservatively

    cands = {
        "m_protect": [
            {"smiles": "CCO", "metric_ik14": "K1", "final_score": 4.0, "exact_cos": 0.0, "source": "primary"},
            {"smiles": "CCCO", "metric_ik14": "K2", "final_score": 2.0, "exact_cos": 0.0, "source": "primary"},
            {"smiles": "CCCCO", "metric_ik14": "V1", "final_score": 4.3, "exact_cos": 0.0, "source": "vt0_class3"},
            {"smiles": "CCCCCO", "metric_ik14": "V2", "final_score": 3.5, "exact_cos": 0.0, "source": "vt0_class3"},
            {"smiles": "CCCCCCO", "metric_ik14": "V3", "final_score": 3.0, "exact_cos": 0.0, "source": "vt0_class3"},
        ],
        "m_override": [
            {"smiles": "CCO", "metric_ik14": "K1", "final_score": 2.0, "exact_cos": 0.0, "source": "primary"},
            {"smiles": "CCCCO", "metric_ik14": "V1", "final_score": 3.5, "exact_cos": 0.0, "source": "vt0_class3"},
        ],
    }
    gated = gate_vt0_candidates_conservatively(cands, max_vt0_per_mol=2, rank1_override_margin=0.85)
    # m_protect: V1 margin is only +0.3 (< 0.85), so K1 stays strictly Rank 1 and at most 2 VT0 kept!
    assert gated["m_protect"][0]["metric_ik14"] == "K1"
    assert sum(1 for r in gated["m_protect"] if r["source"] == "vt0_class3") == 2
    # m_override: V1 wins by +1.5 (>= 0.85) with zero exact match -> allowed at Rank 1!
    assert gated["m_override"][0]["metric_ik14"] == "V1"


def test_sanpier_adapter_skips_decoy_inference_py_and_loads_x1full(tmp_path):
    """Ensure SanpierSpectrumAdapter ignores unrelated inference.py files (e.g. our own src/pipeline/inference.py)."""
    from src.models.external_scorer import SanpierSpectrumAdapter

    # Shorter-path decoy inference.py with no checkpoint (exact bug that blocked Sanpier in v9)
    decoy = tmp_path / "aaa_code" / "inference.py"
    decoy.parent.mkdir(parents=True)
    decoy.write_text("# decoy pipeline inference\n", encoding="utf-8")

    san_dir = tmp_path / "zzz_sanpier_v1"
    san_dir.mkdir(parents=True)
    (san_dir / "final_model.pt").write_bytes(b"stub")
    (san_dir / "inference.py").write_text(
        "class Scorer:\n"
        "    def __init__(self, d, checkpoint='final_model.pt', device='cpu'):\n"
        "        self.d = d\n"
        "    def score_candidates(self, specs, smis):\n"
        "        return [float(i) for i in range(len(smis))]\n",
        encoding="utf-8",
    )

    x1_dir = tmp_path / "casmi-scorer-x1full"
    x1_dir.mkdir(parents=True)
    (x1_dir / "config_used.json").write_text("{}", encoding="utf-8")
    (x1_dir / "final_model.pt").write_bytes(b"stub")

    adapter, audit = SanpierSpectrumAdapter.from_input_root(tmp_path)
    assert adapter is not None
    assert audit is not None
    assert audit.loaded_rows == 2
    assert "sanpier_v1+x1full_210ep" in audit.status

