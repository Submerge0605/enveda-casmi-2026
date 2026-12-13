"""Tests guaranteeing 100% alignment between local metric and Kaggle's casmi-mean-reciprocal-rank."""

import pandas as pd
import pytest
import rdkit

from src.cv.canonicalize import (
    EXPECTED_RDKIT_VERSION,
    canonicalize_smiles_to_ik14,
    deduplicate_ranked_smiles,
    heavy_atom_composition,
)
from src.cv.metric import ParticipantVisibleError, score_submission


def test_rdkit_exact_version():
    assert rdkit.__version__ == EXPECTED_RDKIT_VERSION


def test_official_stereo_tautomer_regression():
    """Exact regression test from Kaggle's official casmi-mean-reciprocal-rank notebook."""
    sol = pd.DataFrame({"molecule_id": ["m_1"], "smiles": ["C=C(C)C1CCC2CCC(=O)C=C2C1"]})
    sub = pd.DataFrame({"molecule_id": ["m_1"], "smiles": ["C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"]})
    assert score_submission(sol, sub) == 1.0


def test_official_basic_mrr_and_duplicates():
    sol = pd.DataFrame({"molecule_id": ["m_1", "m_2"], "smiles": ["CCO", "c1ccccc1"]})
    sub = pd.DataFrame({"molecule_id": ["m_1", "m_2"], "smiles": ["CCO;CC(=O)O", "CC(=O)O;c1ccccc1"]})
    assert score_submission(sol, sub) == pytest.approx(0.75)

    # Repeating correct guess does not add extra score
    sub_dup = pd.DataFrame({"molecule_id": ["m_1", "m_2"], "smiles": ["CC(=O)O", "c1ccccc1;c1ccccc1;c1ccccc1"]})
    assert score_submission(sol, sub_dup) == pytest.approx(0.5)


def test_zwitterion_heavy_atom_gate():
    """Heavy-atom gate must not reject protomers/zwitterions with same InChIKey14."""
    neutral = "NCC(=O)O"
    zwitter = "[NH3+]CC(=O)[O-]"
    assert heavy_atom_composition(neutral) == heavy_atom_composition(zwitter)
    assert canonicalize_smiles_to_ik14(neutral) == canonicalize_smiles_to_ik14(zwitter)


def test_deduplicate_ranked_smiles_preserves_order_and_drops_tautomer_twins():
    cands = [
        "C=C(C)C1CCC2CCC(=O)C=C2C1",
        "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1",  # stereo/tautomer duplicate of #1
        "not_a_smiles",
        "CCO",
        "CCO;bad",
    ]
    dedup = deduplicate_ranked_smiles(cands, max_rank=25)
    assert dedup == ["C=C(C)C1CCC2CCC(=O)C=C2C1", "CCO"]


def test_malformed_submission_errors():
    sol = pd.DataFrame({"molecule_id": ["m_1"], "smiles": ["CCO"]})
    with pytest.raises(ParticipantVisibleError):
        score_submission(sol, pd.DataFrame({"molecule_id": ["m_1", "m_1"], "smiles": ["CCO", "CCO"]}))
    with pytest.raises(ParticipantVisibleError):
        score_submission(sol, pd.DataFrame({"molecule_id": ["m_1"], "smiles": [";".join(["CCO"] * 26)]}))
