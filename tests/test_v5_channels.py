"""Unit tests for Clean-Room v5 channels: element consistency, prioritized spectra, and 2D GraphForwardMS2."""
from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem

from notebooks.kaggle_optionA_cleanroom import fuse_standardized_channels
from src.data.candidate_pool import FastSpectralLibraryIndex
from src.data.spectrum_utils import AdductConverter, fast_spectral_entropy_similarity
from src.models.fpnet_channel import formula_to_log1p_elem, smiles_to_log1p_elem
from src.models.graph_forward_ms2 import GraphForwardMS2Verifier, collate_graphs, mol_to_graph_arrays
from src.models.infer_neural import select_prioritized_spectra


def test_formula_and_smiles_element_vectors_match():
    smi = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"  # Quercetin: C15H10O7
    v_form = formula_to_log1p_elem("C15H10O7")
    v_smi = smiles_to_log1p_elem(smi)
    assert v_form is not None and v_smi is not None
    assert np.allclose(v_form, v_smi, atol=1e-5)
    assert np.isclose(np.expm1(v_form[0]), 15.0)
    assert np.isclose(np.expm1(v_form[1]), 10.0)
    assert np.isclose(np.expm1(v_form[3]), 7.0)
    assert np.isclose(np.expm1(v_form[2]), 0.0)


def test_select_prioritized_spectra_prefers_high_snr_and_polarity_diversity():
    specs = [
        {"adduct": "[M+Na]+", "ion_mode": "positive", "mzs": np.arange(50)},
        {"adduct": "[M+K]+", "ion_mode": "positive", "mzs": np.arange(45)},
        {"adduct": "[M+H]+", "ion_mode": "positive", "mzs": np.arange(20)},
        {"adduct": "[M-H]-", "ion_mode": "negative", "mzs": np.arange(15)},
    ]
    chosen = select_prioritized_spectra(specs, max_k=2)
    adducts = {s["adduct"] for s in chosen}
    assert adducts == {"[M+H]+", "[M-H]-"}


def test_graph_forward_ms2_forward_and_fusion():
    smis = ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "CN1CCC[C@H]1c1cccnc1"]
    graphs = [mol_to_graph_arrays(Chem.MolFromSmiles(s)) for s in smis]
    nx, ei, ea, bt = collate_graphs(graphs)
    model = GraphForwardMS2Verifier(gnn_dim=64, n_gnn_layers=2, head_dim=128, bin_width=0.5)
    pred = model(
        nx,
        ei,
        ea,
        bt,
        torch.zeros(2, 25),
        torch.tensor([1, 1], dtype=torch.long),
        torch.tensor([303.05, 163.12], dtype=torch.float32),
        torch.zeros(2, 4),
    )
    assert pred.shape == (2, model.n_bins)
    assert torch.isfinite(pred).all()
    assert torch.allclose(pred.norm(dim=-1), torch.ones(2), atol=1e-4)

    # Verify v5 fuse_standardized_channels activates both el_z_het and graph_fwd_cos
    cands = {
        "m1": [
            {"molecule_id": "m1", "metric_ik14": "AAAAAAAAAAAAAA", "smiles": smis[0], "fpnet_z": 1.0, "has_fpnet": True, "el_z_het": 1.5, "has_el_z": True, "multispec_raw": 0.5, "forward_cos": 0.5, "forward_scored": True, "graph_fwd_cos": 0.7, "graph_fwd_top10": 0.5, "graph_fwd_scored": True, "doc_score": 2.0},
            {"molecule_id": "m1", "metric_ik14": "BBBBBBBBBBBBBB", "smiles": smis[1], "fpnet_z": 1.0, "has_fpnet": True, "el_z_het": -1.5, "has_el_z": True, "multispec_raw": 0.5, "forward_cos": 0.5, "forward_scored": True, "graph_fwd_cos": 0.2, "graph_fwd_top10": 0.1, "graph_fwd_scored": True, "doc_score": 2.0},
        ]
    }
    fused = fuse_standardized_channels(cands)
    assert fused["m1"][0]["metric_ik14"] == "AAAAAAAAAAAAAA"


def test_spectral_entropy_and_cross_adduct_broad_analog_search():
    mzs = np.array([100.05, 153.02, 229.05, 285.04, 303.05], dtype=np.float64)
    ints = np.array([0.3, 0.5, 0.6, 0.4, 0.35], dtype=np.float32)
    ints = ints / np.linalg.norm(ints)
    sim_id, n_id = fast_spectral_entropy_similarity(mzs, ints, 303.05, mzs, ints, 303.05)
    assert sim_id > 0.999 and n_id == 5

    other_mzs = np.array([110.10, 170.20, 240.30, 290.40], dtype=np.float64)
    other_ints = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    sim_orth, n_orth = fast_spectral_entropy_similarity(mzs, ints, 303.05, other_mzs, other_ints, 303.05)
    assert sim_orth == 0.0 and n_orth == 0

    conv = AdductConverter()
    idx = FastSpectralLibraryIndex(adduct_conv=conv)
    nm = 302.04265
    pmz_mh = conv.neutral_mass_to_precursor(nm, "[M+H]+")
    pmz_nh4 = conv.neutral_mass_to_precursor(nm, "[M+NH4]+")
    idx.build_from_records(
        {
            "[M+H]+": [
                {"precursor_mz": pmz_mh, "metric_ik14": "REFQUERCETIN01", "smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "mzs": mzs, "ints": ints, "is_np": True},
                {"precursor_mz": pmz_mh - 73.123, "metric_ik14": "BROADANALOG001", "smiles": "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "mzs": mzs, "ints": ints, "is_np": True},
            ]
        }
    )
    # Cross-adduct exact match: query is [M+NH4]+ while library has [M+H]+ of same neutral mass!
    ex_hits, _ = idx.search_exact_and_analog(mzs, ints, pmz_nh4, "[M+NH4]+")
    assert "REFQUERCETIN01" in ex_hits and ex_hits["REFQUERCETIN01"][0] > 0.85

    # Broad +/-200 Da analog match: delta = 73.123 Da (outside fixed biosynthetic delta list!)
    _, an_hits = idx.search_exact_and_analog(mzs, ints, pmz_mh, "[M+H]+", exclude_ik14={"REFQUERCETIN01"})
    assert any(smi == "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12" for smi, _, _ in an_hits)


def test_stream_train_spectra_and_direct_np_bio_bonus(tmp_path):
    """Verify 21-RG neutral-mass slope (/100.0) exact+analog matching and direct z-scale np_bio_bonus."""
    import pandas as pd
    from notebooks.kaggle_optionA_cleanroom import fuse_standardized_channels, stream_target_matched_train_spectra
    from src.data.candidate_pool import MoleculeQuery
    from src.data.spectrum_utils import AdductConverter

    conv = AdductConverter()
    nm = 302.04265
    pmz_mh = conv.neutral_mass_to_precursor(nm, "[M+H]+")
    pmz_dimer = conv.neutral_mass_to_precursor(nm - 16.0, "[2M+H]+")
    df = pd.DataFrame(
        [
            {
                "normalized_smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
                "inchikey14": "REFQUERCETIN01",
                "ingest_lib": "gnps",
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "precursor_mz": pmz_mh,
                "ms2_mzs": [109.03, 137.02, 153.02, 229.05, 303.05],
                "ms2_normalized_intensities": [0.3, 0.5, 1.0, 0.4, 0.8],
            },
            {
                "normalized_smiles": "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
                "inchikey14": "REFLUTEOLIN001",
                "ingest_lib": "gnps",
                "adduct": "[2M+H]+",
                "ionization_mode": "positive",
                "precursor_mz": pmz_dimer,
                "ms2_mzs": [109.03, 137.02, 153.02, 229.05, 287.05],
                "ms2_normalized_intensities": [0.3, 0.5, 1.0, 0.4, 0.8],
            },
        ]
    )
    pq_path = tmp_path / "mini_train.parquet"
    df.to_parquet(pq_path)
    q = MoleculeQuery(
        molecule_id="m_test",
        spectra=[{"adduct": "[M+H]+", "ion_mode": "positive", "precursor_mz": pmz_mh, "mzs": np.array([153.02]), "ints": np.array([1.0])}],
        consensus_neutral_mass=nm,
        mass_spread_ppm=0.0,
        has_both_polarities=False,
    )
    recs = stream_target_matched_train_spectra(pq_path, [q], conv)
    all_recs = [r for lst in recs.values() for r in lst]
    assert len(all_recs) == 2

    # Direct z-scale np_bio_bonus must lift a documented natural product above an equal-spectral synthetic
    fused = fuse_standardized_channels(
        {
            "m1": [
                {"metric_ik14": "SYNTH000000001", "smiles": "CCO", "fpnet_z": 3.0, "has_fpnet": True, "doc_score": 4.0, "np_bio_bonus": 0.0, "multispec_raw": 0.5},
                {"metric_ik14": "NATPR000000002", "smiles": "CCN", "fpnet_z": 2.9, "has_fpnet": True, "doc_score": 4.0, "np_bio_bonus": 1.8, "multispec_raw": 0.5},
            ]
        },
        w_doc=0.15,
        w_bio=1.00,
    )
    assert fused["m1"][0]["metric_ik14"] == "NATPR000000002"


