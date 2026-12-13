"""Unit tests for Clean-Room MIT Stage-1 PubChem + fold-safe FPNet retriever."""

from __future__ import annotations

import numpy as np

from src.data.candidate_pool import MoleculeQuery
from src.models.fpnet_channel import (
    PubChemFPNetRetriever,
    _compute_doc_score_vec,
    _merge_polarity_peaks,
)


class _DummyModelBank:
    nbits = 16


class _DummyCandView:
    def window(self, target_mass, ppm=12.0, fields=(), smiles=True):
        return {
            "mass": np.array([194.08037, 194.08050, 194.08010], dtype=np.float64),
            "origin": np.array([0, 0, 1], dtype=np.int8),
            "source_row": np.array([10, 11, 0], dtype=np.int64),
            "ik14": np.array([b"RYYVLZVUVIJVGH", b"ISWSIDIOOBJBQZ", b"ZZZZZZZZZZZZZZ"], dtype="|S14"),
            "smiles": ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "c1ccccc1O", "CCO"],
            "lsid": np.array([6.0, 2.0, 1.0], dtype=np.float32),
            "lpmid": np.array([8.0, 1.0, 0.0], dtype=np.float32),
            "lsynonyms": np.array([4.0, 1.0, 0.0], dtype=np.float32),
            "np": np.array([3, 0, 1], dtype=np.uint8),
            "lotus_refs": np.array([50.0, 0.0, 2.0], dtype=np.float32),
            "src_mask": np.array([7, 0, 0], dtype=np.uint16),
        }


class _DummyFPIndex:
    def get(self, rows, view="public"):
        # Row 10 matches positive logits strongly; row 11 matches weakly
        bits = np.zeros((len(rows), 16), dtype=np.uint8)
        bits[0, :8] = 1
        bits[1, 8:] = 1
        packed = np.packbits(bits, axis=1)
        formulas = np.array([b"C8H10N4O2"] * len(rows), dtype="S64")
        status = np.zeros(len(rows), dtype=np.uint8)
        return packed, formulas, status


def test_merge_polarity_peaks_combines_close_peaks() -> None:
    sps = [
        {"raw_mzs": np.array([100.001, 150.0]), "raw_ints": np.array([100.0, 50.0])},
        {"raw_mzs": np.array([100.005, 200.0]), "raw_ints": np.array([100.0, 25.0])},
    ]
    mz, it = _merge_polarity_peaks(sps, tol_da=0.015)
    assert len(mz) == 3
    assert abs(float(mz[0]) - 100.003) < 1e-3
    assert abs(float(np.max(it)) - 1.0) < 1e-5


def test_pubchem_fpnet_retriever_scores_window_and_returns_signals() -> None:
    retriever = PubChemFPNetRetriever(
        model_bank=_DummyModelBank(),
        fpnet_mod=None,
        chem_mod=None,
        cand_view=_DummyCandView(),
        fp_index=_DummyFPIndex(),
        device="cpu",
        n_folds=5,
    )
    q = MoleculeQuery(
        molecule_id="m_test",
        spectra=[],
        consensus_neutral_mass=194.080376,
        mass_spread_ppm=0.5,
        has_both_polarities=False,
    )
    logits = np.array([2.0] * 8 + [-2.0] * 8, dtype=np.float32)
    cands, sigs = retriever.retrieve_and_score_window(q, logits, ppm_tol=12.0, center_ppm=0.0, max_return=10)
    assert len(cands) == 3
    assert cands[0]["metric_ik14"] == "RYYVLZVUVIJVGH"
    assert cands[0]["fpnet_z"] > cands[1]["fpnet_z"]
    assert "RYYVLZVUVIJVGH" in sigs and sigs["RYYVLZVUVIJVGH"][1] > 14.0
    doc_v = _compute_doc_score_vec(
        np.array([6.0]), np.array([8.0]), np.array([4.0]), np.array([3]), np.array([50.0]), np.array([7])
    )
    assert float(doc_v[0]) > 16.0
