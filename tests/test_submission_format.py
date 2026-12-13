"""Submission format, RDKit 2026.03.3 deduplication, and smoke runtime test on real test.parquet."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from notebooks.kaggle_submit_driver import DUMMY_TEST_MOL_MD5, detect_rerun_mode, validate_submission_df
from src.cv.canonicalize import canonicalize_smiles_to_ik14
from src.data.candidate_pool import MassIndexedCandidatePool
from src.pipeline.inference import PipelineWeights, run_batch_inference


def test_real_test_parquet_smoke_submission():
    test_path = Path("data/raw/test.parquet")
    if not test_path.exists():
        pytest.skip("data/raw/test.parquet not present")

    test_df = pd.read_parquet(test_path)
    assert test_df["molecule_id"].nunique() == 400
    assert detect_rerun_mode(test_df) is False

    # Build lightweight synthetic pool covering test masses to smoke-test full inference + dedup
    sample_smis = [
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "COc1ccc(C(=O)O)cc1",
        "CC(=O)Oc1ccccc1C(=O)O",
    ]
    pool = MassIndexedCandidatePool(
        metric_ik14=np.array([canonicalize_smiles_to_ik14(s) for s in sample_smis]),
        canonical_smiles=np.array(sample_smis),
        exact_mass=np.array([302.0427, 194.0804, 152.0473, 180.0423]),
        molecular_formula=np.array(["C15H10O7", "C8H10N4O2", "C8H8O3", "C9H8O4"]),
        np_prior_prob=np.array([0.95, 0.85, 0.70, 0.60], dtype=np.float32),
        lib_count=np.array([5, 4, 3, 2], dtype=np.int32),
        n_spectra=np.array([50, 40, 20, 10], dtype=np.int32),
        is_enveda180_only=np.array([False, False, False, False]),
    )

    t0 = time.time()
    sub = run_batch_inference(
        test_df,
        cand_pool=pool,
        spec_index=None,
        weights=PipelineWeights(enable_physics=True, enable_class3=False),
    )
    elapsed = time.time() - t0
    expected_ids = set(test_df["molecule_id"].astype(str).unique())
    validate_submission_df(sub, expected_ids, max_rank=25)

    # Ensure zero within-row metric_ik14 duplicates
    for raw in sub["smiles"]:
        parts = [p.strip() for p in raw.split(";") if p.strip()]
        iks = [canonicalize_smiles_to_ik14(p) for p in parts]
        assert len(iks) == len(set(iks))

    assert elapsed < 30.0
