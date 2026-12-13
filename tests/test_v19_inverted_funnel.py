"""Unit tests for v20 Surgical Balanced Funnel, SMARTS Class-3 Stability Filter, Unified Virtual Gating, and Prior-Aware v4b Blend."""

from notebooks.kaggle_optionA_cleanroom import (
    blend_v4b_post_purespec,
    ensure_v4b_core_in_top_k,
    fuse_standardized_channels,
)
from src.class3.class3_agreement import is_chemically_unstable_class3
from src.class3.vt0_channel import gate_vt0_candidates_conservatively


def test_smarts_stability_filter_catches_artifacts_and_passes_real_nps() -> None:
    # Real NPs / drugs pass cleanly
    assert is_chemically_unstable_class3("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12") is False  # quercetin
    assert is_chemically_unstable_class3("CC(=O)Oc1ccccc1C(=O)O") is False  # aspirin
    assert is_chemically_unstable_class3("Cn1cnc2c1c(=O)n(C)c(=O)n2C") is False  # caffeine
    # Unstable v4b_gen artifacts caught cleanly
    assert is_chemically_unstable_class3("CC1=CC1") is True  # cyclopropene
    assert is_chemically_unstable_class3("CNC(O)C") is True  # hemiaminal
    assert is_chemically_unstable_class3("CC(O)(O)C") is True  # gem-diol
    assert is_chemically_unstable_class3("CC=C=CC") is True  # allene
    assert is_chemically_unstable_class3("CN(C)C=CC") is True  # acyclic enamine


def test_unified_virtual_gate_caps_both_vt0_and_v4b_gen() -> None:
    rows = [
        {"metric_ik14": "KNOWN000000001", "final_score": 5.0, "exact_cos": 0.80, "source": "v4b_pool"},
        {"metric_ik14": "GEN00000000001", "final_score": 6.0, "exact_cos": 0.0, "source": "v4b_gen_class3", "is_v4b_gen": True},
        {"metric_ik14": "GEN00000000002", "final_score": 5.5, "exact_cos": 0.0, "source": "v4b_gen_class3", "is_v4b_gen": True},
        {"metric_ik14": "VT000000000001", "final_score": 5.2, "exact_cos": 0.0, "source": "vt0_class3", "from_vt0": True},
        {"metric_ik14": "KNOWN000000002", "final_score": 4.0, "exact_cos": 0.0, "source": "pubchem"},
    ]
    out = gate_vt0_candidates_conservatively({"m1": rows}, max_vt0_per_mol=2)
    assert out["m1"][0]["metric_ik14"] == "KNOWN000000001"  # Protected behind Rank-1!
    n_virt = sum(1 for r in out["m1"] if r.get("source") in ("vt0_class3", "v4b_gen_class3") or r.get("is_v4b_gen"))
    assert n_virt == 2  # Unified cap <= 2 total virtual Class-3!


def test_ensure_v4b_core_demotes_excess_virtuals_and_promotes_only_real_v4b_pool() -> None:
    rows = [
        {"metric_ik14": "PUBTOP00000001", "final_score": 10.0, "exact_cos": 0.0, "has_v4b": False, "source": "pubchem"},
    ]
    # 10 excess VT0 / v4b_gen candidates in head + 49 PubChem outsiders
    for i in range(10):
        rows.append(
            {
                "metric_ik14": f"VIRT00{i:08d}",
                "final_score": 8.0 - 0.1 * i,
                "exact_cos": 0.0,
                "has_v4b": True if i % 2 == 0 else False,
                "is_v4b_gen": True if i % 2 == 0 else False,
                "source": "v4b_gen_class3" if i % 2 == 0 else "vt0_class3",
            }
        )
    for i in range(49):
        rows.append(
            {
                "metric_ik14": f"PUBCHM{i:08d}",
                "final_score": 5.0 - 0.02 * i,
                "exact_cos": 0.0,
                "has_v4b": False,
                "source": "pubchem",
            }
        )
    # 30 real v4b_pool candidates in tail
    for i in range(30):
        rows.append(
            {
                "metric_ik14": f"V4BPOL{i:08d}",
                "final_score": 3.0 - 0.01 * i,
                "exact_cos": 0.0,
                "has_v4b": True,
                "is_v4b_gen": False,
                "v4b_rank": i + 1,
                "v4b_z": 4.0 - 0.05 * i,
                "source": "v4b_pool",
            }
        )
    out, stats = ensure_v4b_core_in_top_k({"m1": rows}, top_k=60, min_v4b=18, max_virtual_in_topk=2)
    assert stats["virt_demoted"] == 8
    v4b_pool_in_60 = sum(1 for r in out["m1"][:60] if r.get("has_v4b") and not r.get("is_v4b_gen"))
    virt_in_60 = sum(1 for r in out["m1"][:60] if r.get("source") in ("vt0_class3", "v4b_gen_class3") or r.get("is_v4b_gen"))
    assert v4b_pool_in_60 >= 18
    assert virt_in_60 <= 2
    assert out["m1"][0]["metric_ik14"] == "PUBTOP00000001"


def test_blend_v4b_prior_aware_zero_penalty_for_high_doc_pubchem_and_exact_hits() -> None:
    rows = [
        {"metric_ik14": "PUBDOC00000001", "final_score": 5.2, "exact_cos": 0.0, "doc_score": 9.5, "has_v4b": False},
        {"metric_ik14": "PUBLOW00000001", "final_score": 5.2, "exact_cos": 0.0, "doc_score": 0.0, "has_v4b": False},
        {"metric_ik14": "V4BPOL00000001", "final_score": 5.0, "exact_cos": 0.0, "has_v4b": True, "v4b_raw": 10.0},
        {"metric_ik14": "V4BPOL00000002", "final_score": 4.0, "exact_cos": 0.0, "has_v4b": True, "v4b_raw": 6.0},
    ]
    out, stats = blend_v4b_post_purespec({"m1": rows}, w_v4b=0.48, outsider_offset=-0.30, top_n=60)
    assert stats["touched"] == 1
    by_ik = {r["metric_ik14"]: r["final_score"] for r in out["m1"]}
    assert abs(by_ik["PUBDOC00000001"] - 5.2) < 1e-6  # ZERO penalty on high-doc PubChem!
    assert abs(by_ik["PUBLOW00000001"] - 4.9) < 1e-6  # Gentle -0.30 on zero-doc PubChem!


def test_fuse_standardized_channels_masks_zero_analog_prop() -> None:
    rows = [
        {"metric_ik14": "V4B00000000001", "fpnet_z": 2.4, "has_fpnet": True, "analog_prop": 0.0, "has_v4b": True, "v4b_z": 2.5, "exact_cos": 0.0},
        {"metric_ik14": "V4B00000000002", "fpnet_z": 1.8, "has_fpnet": True, "analog_prop": 0.30, "has_v4b": True, "v4b_z": 1.0, "exact_cos": 0.0},
        {"metric_ik14": "OUT00000000001", "fpnet_z": 2.3, "has_fpnet": True, "analog_prop": 0.35, "has_v4b": False, "exact_cos": 0.0},
    ]
    out = fuse_standardized_channels({"m1": rows}, w_v4b=1.0)
    assert out["m1"][0]["metric_ik14"] == "V4B00000000001"
