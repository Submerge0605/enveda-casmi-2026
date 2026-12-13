"""Automated leakage guard tests for connected-component CV splits."""

from pathlib import Path

import pandas as pd
import pytest

from src.cv.split import compute_connected_component_splits, select_golden_val


def test_tautomer_twins_forced_into_same_fold():
    """Two tautomer SMILES with different raw inchikey14s must never be split across folds."""
    # 2-pyridone vs 2-hydroxypyridine (classic tautomer pair with distinct raw InChIKey14)
    # plus stereoisomers from official regression test
    rows = [
        {
            "orig_inchikey14": "RAW_TAUT_A",
            "normalized_smiles": "O=c1cccc[nH]1",
            "n_spectra": 10,
            "libs": "gnps",
            "has_enveda_np": False,
            "has_np_lib": True,
            "has_test_adduct": True,
            "exact_mass": 95.037,
        },
        {
            "orig_inchikey14": "RAW_TAUT_B",
            "normalized_smiles": "Oc1ccccn1",
            "n_spectra": 8,
            "libs": "riken",
            "has_enveda_np": False,
            "has_np_lib": True,
            "has_test_adduct": True,
            "exact_mass": 95.037,
        },
        {
            "orig_inchikey14": "RAW_STEREO_A",
            "normalized_smiles": "C=C(C)C1CCC2CCC(=O)C=C2C1",
            "n_spectra": 5,
            "libs": "enveda-np-examples",
            "has_enveda_np": True,
            "has_np_lib": False,
            "has_test_adduct": True,
            "exact_mass": 218.167,
        },
        {
            "orig_inchikey14": "RAW_STEREO_B",
            "normalized_smiles": "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1",
            "n_spectra": 3,
            "libs": "mona",
            "has_enveda_np": False,
            "has_np_lib": True,
            "has_test_adduct": True,
            "exact_mass": 218.167,
        },
    ]
    # Add 20 distinct filler molecules
    for i in range(20):
        rows.append(
            {
                "orig_inchikey14": f"FILLER_{i}",
                "normalized_smiles": "C" * (i + 3) + "O",
                "n_spectra": 4,
                "libs": "gnps",
                "has_enveda_np": False,
                "has_np_lib": True,
                "has_test_adduct": True,
                "exact_mass": 200.0 + i * 14.0,
            }
        )

    df = compute_connected_component_splits(pd.DataFrame(rows), n_folds=5, seed=42)
    # Tautomer pair shares exact same group_id and fold
    assert df.loc[0, "metric_ik14"] == df.loc[1, "metric_ik14"]
    assert df.loc[0, "group_id"] == df.loc[1, "group_id"]
    assert df.loc[0, "fold"] == df.loc[1, "fold"]
    # Stereo-tautomer pair shares exact same group_id and fold
    assert df.loc[2, "metric_ik14"] == df.loc[3, "metric_ik14"]
    assert df.loc[2, "group_id"] == df.loc[3, "group_id"]
    assert df.loc[2, "fold"] == df.loc[3, "fold"]

    gv = select_golden_val(df, target_np_sample=5, mass_min=150.0, mass_max=1000.0, seed=42)
    # Both members of stereo-tautomer group (containing enveda-np-examples) must be in Golden Val together
    assert bool(gv.loc[2, "is_golden_val"]) is True
    assert bool(gv.loc[3, "is_golden_val"]) is True


def test_real_cv_splits_zero_leakage_if_present():
    """If data/processed/cv_splits.parquet exists, verify zero overlap across folds on both keys."""
    p = Path("data/processed/cv_splits.parquet")
    if not p.exists():
        pytest.skip("data/processed/cv_splits.parquet not yet generated")
    df = pd.read_parquet(p)
    assert df.groupby("metric_ik14")["fold"].nunique().max() == 1
    assert df.groupby("orig_inchikey14")["fold"].nunique().max() == 1
    assert df.groupby("group_id")["fold"].nunique().max() == 1
    assert df.groupby("group_id")["is_golden_val"].nunique().max() == 1
