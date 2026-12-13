"""GPU/CPU integration tests for MultiSpecScorerAdapter and ForwardMS2VerifierAdapter."""

import numpy as np
import torch

from src.data.candidate_pool import MoleculeQuery
from src.models.forward_ms2 import ConditionalForwardMS2Verifier
from src.models.infer_neural import ForwardMS2VerifierAdapter, MultiSpecScorerAdapter
from src.models.multispec_scorer import MultiSpecContrastiveScorer


def test_neural_adapters_batch_inference_on_cuda():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean = np.zeros((1, 25), dtype=np.float32)
    std = np.ones((1, 25), dtype=np.float32)

    q = MoleculeQuery(
        molecule_id="m_test",
        spectra=[
            {
                "spectrum_id": "s1",
                "mzs": np.array([109.065, 135.044, 153.055], dtype=np.float64),
                "ints": np.array([0.6, 0.7, 0.3], dtype=np.float32),
                "raw_mzs": np.array([109.065, 135.044, 153.055], dtype=np.float64),
                "raw_ints": np.array([0.8, 1.0, 0.2], dtype=np.float64),
                "precursor_mz": 153.0546,
                "adduct": "[M+H]+",
                "ion_mode": "positive",
                "neutral_mass": 152.0473,
                "ce_ev": [20.0, 40.0],
            }
        ],
        consensus_neutral_mass=152.0473,
        mass_spread_ppm=0.0,
        has_both_polarities=False,
    )
    cands = [
        "COc1ccc(C(=O)O)cc1",
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    ]

    ms_model = MultiSpecContrastiveScorer(d_model=128, n_heads=4, n_layers=2, embed_dim=128)
    ms_adapter = MultiSpecScorerAdapter(ms_model, mean, std, device=device)
    s_ms = ms_adapter.score_candidates(q, cands)
    assert s_ms.shape == (3,)
    assert np.all(np.isfinite(s_ms))

    fw_model = ConditionalForwardMS2Verifier(hidden_dim=128, n_blocks=2, bin_width=0.5)
    fw_adapter = ForwardMS2VerifierAdapter(fw_model, mean, std, device=device)
    s_cos, s_top10 = fw_adapter.score_candidates(q, cands)
    assert s_cos.shape == (3,)
    assert s_top10.shape == (3,)
    assert np.all(np.isfinite(s_cos)) and np.all(np.isfinite(s_top10))
