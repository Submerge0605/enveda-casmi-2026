"""End-to-end smoke test for the Clean-Room MIT Option A Kaggle inference pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from notebooks.kaggle_optionA_cleanroom import run_optionA_cleanroom_inference
from src.cv.canonicalize import canonicalize_smiles_to_ik14


def test_optionA_cleanroom_smoke_on_real_test_parquet(tmp_path: Path) -> None:
    test_pq = Path("data/raw/test.parquet")
    if not test_pq.exists():
        pytest.skip("data/raw/test.parquet not present")

    out_csv = tmp_path / "sub_optionA.csv"
    sub = run_optionA_cleanroom_inference(
        test_parquet=test_pq,
        out_csv=out_csv,
        input_root=tmp_path / "empty_kaggle_input",
        splits_parquet=None,
        npx_parquet=None,
        max_molecules=12,
    )
    assert out_csv.exists()
    assert list(sub.columns) == ["molecule_id", "smiles"]
    assert len(sub) == 400  # Preserves all 400 test molecules cleanly even in smoke mode
    assert sub["smiles"].isna().sum() == 0
    for row in sub.itertuples(index=False):
        cands = [s for s in str(row.smiles).split(";") if s]
        assert 1 <= len(cands) <= 25
        iks = [canonicalize_smiles_to_ik14(s) for s in cands]
        assert len(iks) == len(set(iks)), "Duplicate metric_ik14 found in submission!"
