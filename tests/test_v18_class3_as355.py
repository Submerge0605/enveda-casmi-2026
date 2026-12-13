"""Unit tests for v18 Class-3 Parent-Spectrum Evidence, VT0 x v4b Agreement, and AS355 In-Place Fallback."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.class3.class3_agreement import (
    apply_class3_vt_analog_agreement,
    attach_vt0_parent_spectrum_evidence,
    ensure_confident_class3_in_top_k,
)
from src.class3.vt0_channel import VT0VirtualNPChannel
from src.data.candidate_pool import FastSpectralLibraryIndex, MoleculeQuery
from src.models.iceberg_glacier_channel import augment_items_as355_inplace


def test_as355_inplace_never_overwrites_covered_molecules_or_duplicates_mids() -> None:
    items = [
        {"mid": "m_cov", "spectra": [{"adduct": "[M+H]+", "prec": 300.1}], "cands": ["CCO"]},
        {"mid": "m_nh4", "spectra": [], "cands": ["CCC"]},
        {"mid": "m_neg", "spectra": [], "cands": ["CCCC"]},
    ]
    test_df = pd.DataFrame(
        [
            {"molecule_id": "m_cov", "ionization_mode": "positive", "adduct": "[M+NH4]+", "precursor_mz": 317.1, "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0]},
            {"molecule_id": "m_nh4", "ionization_mode": "positive", "adduct": "[M+NH4]+", "precursor_mz": 250.2, "ms2_mzs": [80.0, 120.0, 180.0], "ms2_normalized_intensities": [0.5, 1.0, 0.3]},
            {"molecule_id": "m_neg", "ionization_mode": "negative", "adduct": "[M-H]-", "precursor_mz": 248.1, "ms2_mzs": [80.0, 120.0], "ms2_normalized_intensities": [0.5, 1.0]},
        ]
    )
    added = augment_items_as355_inplace(items, test_df)
    assert added == 1
    assert len(items) == 3  # Zero duplicate mids!
    assert len(items[0]["spectra"]) == 1 and items[0]["spectra"][0]["prec"] == 300.1  # Untouched!
    assert len(items[1]["spectra"]) == 1 and items[1]["spectra"][0]["adduct"] == "[M+H]+"  # Filled in-place!
    assert len(items[2]["spectra"]) == 0  # Negative untouched!


def test_class3_vt_v4b_agreement_and_parent_evidence_gated_to_non_exact() -> None:
    # Build tiny library index with parent spectrum shifted by +14.0156 Da (methylation)
    idx = FastSpectralLibraryIndex()
    p_mzs = np.array([100.05, 120.06, 150.08, 180.10, 200.11], dtype=np.float64)
    p_ints = np.array([0.4, 0.6, 0.5, 0.3, 0.3], dtype=np.float32)
    p_ints = p_ints / float(np.linalg.norm(p_ints))
    idx.build_from_records(
        {
            "[M+H]+": [
                {
                    "precursor_mz": 250.10,
                    "metric_ik14": "PARENTA" + "X" * 7,
                    "smiles": "COc1ccccc1",
                    "mzs": p_mzs,
                    "ints": p_ints,
                    "is_np": True,
                }
            ]
        }
    )
    q = MoleculeQuery(
        molecule_id="m_c3",
        consensus_neutral_mass=263.108,
        mass_spread_ppm=0.5,
        has_both_polarities=False,
        spectra=[
            {
                "mzs": p_mzs,
                "ints": p_ints,
                "precursor_mz": 264.1156,
                "adduct": "[M+H]+",
                "ion_mode": "positive",
            }
        ],
    )
    mc = {
        "m_c3": [
            {"metric_ik14": "KNOWN" + "A" * 9, "final_score": 3.0, "exact_cos": 0.20, "source": "pubchem"},
            {
                "metric_ik14": "NOVEL" + "B" * 9,
                "final_score": 2.6,
                "exact_cos": 0.0,
                "source": "vt0_class3",
                "is_v4b_gen": True,
                "v4b_z": 1.5,
                "vt_parent_ik14": "PARENTA" + "X" * 7,
            },
        ]
    }
    pstats = attach_vt0_parent_spectrum_evidence([q], mc, idx, min_matched=4)
    assert pstats["vt_strong_parent"] == 1
    assert mc["m_c3"][1]["vt_parent_sim"] > 0.90

    out, astats = apply_class3_vt_analog_agreement(mc, w_agree=0.75, w_parent=0.90)
    assert astats["agreed_hits"] == 1
    assert astats["parent_boosted"] == 1
    assert out["m_c3"][0]["metric_ik14"].startswith("NOVEL")


def test_vt0_loads_vt_pid_and_attaches_parent_ik14(tmp_path: Path) -> None:
    vt_dir = tmp_path / "casmi26-vt0"
    pid_dir = tmp_path / "casmi26-vtpid"
    pool_dir = tmp_path / "v2_pool"
    for d in (vt_dir, pid_dir, pool_dir):
        d.mkdir()
    smi = b"CC(=O)Oc1ccccc1C(=O)O"
    np.save(vt_dir / "vt_mass.npy", np.array([180.04226], dtype=np.float64))
    np.save(vt_dir / "vt_off.npy", np.array([0, len(smi)], dtype=np.int64))
    np.save(vt_dir / "vt_smiles.npy", np.frombuffer(smi, dtype=np.uint8))
    np.save(vt_dir / "vt_npar.npy", np.array([2], dtype=np.int32))
    np.save(vt_dir / "vt_pc.npy", np.array([0], dtype=np.int8))
    np.save(pid_dir / "vt_pid.npy", np.array([1], dtype=np.int32))
    pd.DataFrame({"key": ["AAAAAAAAAAAAAA", "PARENTIK14XXXX"]}).to_parquet(pool_dir / "pool_meta.parquet", index=False)

    ch, audit = VT0VirtualNPChannel.from_input_root(tmp_path)
    assert ch is not None and audit is not None
    assert "+vtpid" in audit.status
    cands = ch.query_novel_candidates(180.0420, ppm_tol=15.0, max_candidates=2)
    assert len(cands) == 1
    assert cands[0]["vt_parent_ik14"] == "PARENTIK14XXXX"


def test_ensure_confident_class3_in_top_k_promotes_without_touching_r1() -> None:
    rows = [{"metric_ik14": f"M{i:013d}", "final_score": 10.0 - i * 0.1, "exact_cos": 0.1} for i in range(65)]
    rows[63]["is_v4b_gen"] = True
    rows[63]["v4b_z"] = 1.2
    out, stats = ensure_confident_class3_in_top_k({"m1": rows}, top_k=60)
    assert stats["promoted"] == 1
    assert out["m1"][0]["metric_ik14"] == "M0000000000000"
    assert any(r["metric_ik14"] == "M0000000000063" for r in out["m1"][:60])


def test_blend_v4b_post_purespec_zero_subset_mean_collapse_inversion() -> None:
    """Regression test for v17 Smoking Gun #1: v4b subset mean-collapse must NEVER let exact_cos=0 outsiders
    displace high-scoring v4b-covered pool/train winners!"""
    from notebooks.kaggle_optionA_cleanroom import blend_v4b_post_purespec

    # 3 strong v4b-covered candidates (mean eng_a = +5.0) atop 57 PubChem outsiders (max eng_a = +3.8)
    rows = [
        {"metric_ik14": "V4BWIN00000001", "final_score": 6.0, "exact_cos": 0.90, "exact_match": 8, "has_v4b": True, "v4b_raw": 10.0},
        {"metric_ik14": "V4BWIN00000002", "final_score": 5.0, "exact_cos": 0.88, "exact_match": 8, "has_v4b": True, "v4b_raw": 8.0},
        {"metric_ik14": "V4BWIN00000003", "final_score": 4.0, "exact_cos": 0.20, "exact_match": 4, "has_v4b": True, "v4b_raw": 6.0},
    ]
    for i in range(57):
        rows.append(
            {
                "metric_ik14": f"OUTSID{i:08d}",
                "final_score": 3.8 - 0.05 * i,
                "exact_cos": 0.0,
                "exact_match": 0,
                "has_v4b": False,
                "v4b_raw": 0.0,
            }
        )
    out, stats = blend_v4b_post_purespec({"m_test": rows}, w_v4b=0.62, outsider_offset=-0.35, top_n=60)
    assert stats["touched"] == 1
    top3 = [r["metric_ik14"] for r in out["m_test"][:3]]
    assert top3 == ["V4BWIN00000001", "V4BWIN00000002", "V4BWIN00000003"]
    assert out["m_test"][0]["final_score"] > 5.8  # Zero downward collapse toward 0!
    assert out["m_test"][2]["final_score"] > out["m_test"][3]["final_score"]  # Outsider stays strictly below!

