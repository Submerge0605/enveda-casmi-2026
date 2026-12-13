"""Regression unit tests covering all 10 verified v16 Clean-Room MIT bug fixes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.class3.vt0_channel import gate_vt0_candidates_conservatively
from src.data.candidate_pool import FastSpectralLibraryIndex, MoleculeQuery, _strip_precursor_peaks
from src.data.spectrum_utils import AdductConverter
from src.models.fpnet_channel import PubChemFPNetRetriever
from src.models.pure_spec_tri_ranker import CleanRoomPureSpecTriRanker
from src.pipeline.network_sync import WithinTestMolecularNetwork


def test_v16_multi_adduct_same_polarity_not_merged() -> None:
    """[M-H]- (312.17) and [M+FA-H]- (358.18) MUST stay separate and NEVER produce median prec=335.18."""
    recorded_items = []

    class DummyBank:
        nbits = 16

        def logits_el(self, items, bs=64):
            recorded_items.extend(items)
            return np.zeros((len(items), 16), dtype=np.float32), np.zeros((len(items), 10), dtype=np.float32)

    dummy_fpnet = SimpleNamespace(prep_peaks=lambda m, i, p: (m.astype(np.float32), i.astype(np.float32)))
    dummy_chem = SimpleNamespace(adduct_index=lambda a: 1 if "CH2O2" in a else 0)
    ret = PubChemFPNetRetriever(DummyBank(), dummy_fpnet, dummy_chem, None, None, "cpu", 1)

    q = MoleculeQuery(
        molecule_id="m_multi_neg",
        spectra=[
            {"mzs": np.array([100.0, 150.0, 200.0]), "ints": np.array([0.5, 0.8, 1.0]), "precursor_mz": 312.17, "adduct": "[M-H]-", "ion_mode": "negative"},
            {"mzs": np.array([100.0, 150.0, 250.0]), "ints": np.array([0.6, 0.7, 1.0]), "precursor_mz": 358.18, "adduct": "[M+FA-H]-", "ion_mode": "negative"},
        ],
        consensus_neutral_mass=313.177,
        mass_spread_ppm=0.0,
        has_both_polarities=False,
    )
    ret.predict_query_signals([q])
    precs = [round(it["prec"], 2) for it in recorded_items]
    assert 335.18 not in precs, f"Corrupted midpoint precursor found: {precs}"
    assert precs.count(312.17) == 2 and precs.count(358.18) == 2


def test_v16_ik14_dedup_before_max_return_and_nonbase_rescue() -> None:
    """Duplicate stereoisomers of the same ik14 must NOT waste Stage-1 max_return slots."""
    n_uniq = 40
    n_dup = 5
    n_tot = n_uniq * n_dup + 5
    masses = np.full(n_tot, 300.1, dtype=np.float64)
    origins = np.zeros(n_tot, dtype=np.int8)
    origins[-5:] = 1  # delta_pc / growth_pc non-base records
    src_rows = np.arange(n_tot, dtype=np.int64)
    iks = [f"IKUNIQ{i:08d}".encode("ascii") for i in range(n_uniq) for _ in range(n_dup)] + [
        f"IKNONB{j:08d}".encode("ascii") for j in range(5)
    ]
    smis = ["CCO"] * n_tot
    lsid = np.linspace(10.0, 1.0, n_tot, dtype=np.float32)

    class DummyCandView:
        def window(self, target_mass, ppm=12.0, fields=(), smiles=True):
            return {
                "mass": masses,
                "origin": origins,
                "source_row": src_rows,
                "ik14": iks,
                "smiles": smis,
                "lsid": lsid,
                "lpmid": np.zeros(n_tot, dtype=np.float32),
                "lsynonyms": np.zeros(n_tot, dtype=np.float32),
                "np": np.zeros(n_tot, dtype=np.uint8),
                "lotus_refs": np.zeros(n_tot, dtype=np.float32),
                "src_mask": np.zeros(n_tot, dtype=np.uint16),
            }

    class DummyFPIdx:
        def get(self, rows, view="public"):
            k = len(rows)
            packed = np.zeros((k, 2), dtype=np.uint8)
            packed[:, 0] = 0xFF
            forms = np.array([b"C15H10O7"] * k)
            status = np.zeros(k, dtype=np.int8)
            return packed, forms, status

    dummy_bank = SimpleNamespace(nbits=16)
    ret = PubChemFPNetRetriever(dummy_bank, None, None, DummyCandView(), DummyFPIdx(), "cpu", 1)
    q = MoleculeQuery("m_dedup", [], 300.1, 0.0, False)
    cands, _ = ret.retrieve_and_score_window(q, np.ones(16, dtype=np.float32), max_return=35)
    assert len(cands) == 35, f"Expected 35 unique ik14 candidates, got {len(cands)}"
    assert len({c["metric_ik14"] for c in cands}) == 35
    assert any(c["metric_ik14"].startswith("IKNONB") for c in cands), "Non-base delta_pc/growth_pc entries must be rescued"


def test_v16_precursor_strip_isolated_csr_and_cross_adduct_analog() -> None:
    """Verify symmetric precursor stripping, exact-only CSR isolation, and cross-adduct same-polarity analog search."""
    m_raw = np.array([105.034, 133.065, 161.060, 189.055, 301.107], dtype=np.float64)
    i_raw = np.array([0.2, 0.2, 0.2, 0.2, 0.9], dtype=np.float32)
    m_st, i_st = _strip_precursor_peaks(m_raw, i_raw, 301.107)
    assert len(m_st) == 4 and float(np.max(m_st)) < 299.6
    assert abs(float(np.linalg.norm(i_st)) - 1.0) < 1e-5

    conv = AdductConverter()
    # Query is [M+NH4]+ while library analog is [M+H]+ (cross-adduct same-polarity!)
    q_nm = 300.100
    q_pre = conv.neutral_mass_to_precursor(q_nm, "[M+NH4]+")
    a_nm = q_nm + 14.01565
    a_pre = conv.neutral_mass_to_precursor(a_nm, "[M+H]+")
    shift = a_pre - q_pre
    q_mzs = np.array([105.034, 133.065, 161.060, 189.055, 217.050, 245.081], dtype=np.float64)
    q_ints = np.full(6, 1.0 / np.sqrt(6.0), dtype=np.float32)
    a_mzs = np.array([105.034, 133.065, 161.060, 189.055 + shift, 217.050 + shift, 245.081 + shift], dtype=np.float64)

    recs = {
        "[M+H]+": [
            # Exact-only duplicate record must stay out of analog_by_polarity CSR!
            {"precursor_mz": a_pre + 50.0, "metric_ik14": "EXONLY00000001", "smiles": "CCCCCC", "mzs": q_mzs.copy(), "ints": q_ints.copy(), "is_np": False, "is_exact_only": True},
            {"precursor_mz": a_pre, "metric_ik14": "CROSSADD000001", "smiles": "COc1ccccc1O", "mzs": a_mzs, "ints": q_ints.copy(), "is_np": True, "is_exact_only": False},
        ]
    }
    idx = FastSpectralLibraryIndex(conv)
    idx.build_from_records(recs)
    assert len(idx.analog_by_polarity["pos"]["metric_ik14"]) == 1
    _, analogs = idx.search_exact_and_analog(q_mzs, q_ints, q_pre, "[M+NH4]+")
    assert any(s == "COc1ccccc1O" for s, _, _ in analogs)


def test_v16_purespec_zero_ml_neg_adaptive_missing_ig_and_vt0_gate() -> None:
    meta_p = Path("configs/purespec_v16_meta.json")
    rk = CleanRoomPureSpecTriRanker.load(meta_p)
    assert rk is not None and rk.mode == "zero_ml_v16" and len(rk.boosters) == 0 and rk.exact_lock_cos == 0.85

    # Negative-mode molecule (has_ice=False, has_gl=False): strong FPNet+AP beats weak contrastive ms/gms/san!
    neg_rows = [
        {"smiles": "CCO", "metric_ik14": "WEAK_CTR", "formula": "C2H6O", "z_spec": 2.0, "final_score": 2.2, "prior_exact_offset": 0.2, "exact_cos": 0.0, "exact_match": 0, "fpnet_z": 1.0, "dreams_z": 0.5, "analog_prop": 0.1, "multispec_raw": 5.0, "graph_ms_raw": 5.0, "sanpier_raw": 5.0, "has_ice": False, "has_gl": False, "has_fr": True, "fr_raw": 0.1},
        {"smiles": "COC", "metric_ik14": "STRONG_NEG", "formula": "C2H6O", "z_spec": 1.7, "final_score": 1.9, "prior_exact_offset": 0.2, "exact_cos": 0.0, "exact_match": 0, "fpnet_z": 3.5, "dreams_z": 3.0, "analog_prop": 0.85, "multispec_raw": -1.0, "graph_ms_raw": -1.0, "sanpier_raw": -1.0, "has_ice": False, "has_gl": False, "has_fr": True, "fr_raw": 0.9},
    ]
    out_neg = rk.rerank_candidates({"m_neg": neg_rows})
    assert out_neg["m_neg"][0]["metric_ik14"] == "STRONG_NEG"

    # VT0 gate running AFTER PureSpec keeps known Rank-1 protected and caps BOTH final_score & z_spec
    vt_rows = [
        {"smiles": "CCO", "metric_ik14": "KNOWN_1", "final_score": 3.0, "z_spec": 2.0, "exact_cos": 0.0, "source": "primary"},
        {"smiles": "CCC", "metric_ik14": "VT0_1", "final_score": 3.5, "z_spec": 2.8, "exact_cos": 0.0, "source": "vt0_class3"},
    ]
    gated = gate_vt0_candidates_conservatively({"m_vt": vt_rows}, rank1_override_margin=0.85)
    assert gated["m_vt"][0]["metric_ik14"] == "KNOWN_1"
    assert gated["m_vt"][1]["final_score"] < gated["m_vt"][0]["final_score"]
    assert gated["m_vt"][1]["z_spec"] < 2.8


def test_v16_network_min_bonus_gate_blocks_noise_amplification() -> None:
    net = WithinTestMolecularNetwork(min_sim=0.62, min_matched_peaks=6, max_delta_mz=200.0)
    from src.pipeline.network_sync import NetworkEdge

    net.edges_by_mol["m_t"] = [NetworkEdge("m_t", "m_a", "[M+H]+", 0.65, 6, 14.0)]
    mol_cands = {
        "m_a": [
            {"smiles": "c1ccccc1", "metric_ik14": "ANC", "final_score": 5.0, "exact_cos": 0.90, "exact_match": 10},
            {"smiles": "CCCCCC", "metric_ik14": "ANC2", "final_score": 2.0, "exact_cos": 0.0, "exact_match": 0},
        ],
        "m_t": [
            {"smiles": "CCCCCCCCCC", "metric_ik14": "R1", "final_score": 2.0, "exact_cos": 0.0, "exact_match": 0},
            {"smiles": "CCCCCCCCCCC", "metric_ik14": "R2", "final_score": 1.9, "exact_cos": 0.0, "exact_match": 0},
        ],
    }
    # Disjoint aliphatic candidates vs benzene anchor -> tiny Tanimoto (<0.15) must NOT perturb scores!
    out = net.propagate_scores(mol_cands, prop_weight=0.50)
    assert abs(out["m_t"][0]["final_score"] - 2.0) < 1e-6
    assert abs(out["m_t"][1]["final_score"] - 1.9) < 1e-6
