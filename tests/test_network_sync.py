"""Unit tests for Clean-Room Within-Test Molecular Networking & Rank-1 Collision Resolution."""

from __future__ import annotations

import numpy as np

from src.data.candidate_pool import MoleculeQuery
from src.data.spectrum_utils import clean_and_sqrt_spectrum
from src.pipeline.network_sync import WithinTestMolecularNetwork, resolve_rank1_collisions


def _make_query(mol_id: str, precursor_mz: float, mzs: list, ints: list, adduct: str = "[M+H]+") -> MoleculeQuery:
    rm = np.asarray(mzs, dtype=np.float64)
    ri = np.asarray(ints, dtype=np.float64)
    cm, ci = clean_and_sqrt_spectrum(rm, ri, precursor_mz, max_peaks=64)
    return MoleculeQuery(
        molecule_id=mol_id,
        spectra=[
            {
                "spectrum_id": f"{mol_id}_s1",
                "adduct": adduct,
                "ion_mode": "positive",
                "precursor_mz": precursor_mz,
                "ce_ev": [30.0],
                "mzs": cm,
                "ints": ci,
                "raw_mzs": rm,
                "raw_ints": ri,
            }
        ],
        consensus_neutral_mass=precursor_mz - 1.007276,
        mass_spread_ppm=0.5,
        has_both_polarities=False,
    )


def test_within_test_network_propagates_scaffold_prior() -> None:
    # Two homologous flavonoids differing by +14.0157 Da (CH2 methylation) sharing 6 fragment peaks
    shared_mzs = [109.028, 121.028, 137.023, 153.018, 179.034, 229.050, 257.045]
    shared_ints = [0.25, 0.45, 0.70, 1.00, 0.60, 0.50, 0.35]

    q_anchor = _make_query("MOL_ANCHOR", 303.050, shared_mzs, shared_ints)
    q_neighbor = _make_query("MOL_NEIGHBOR", 317.066, shared_mzs, shared_ints)

    net = WithinTestMolecularNetwork(min_sim=0.60, min_matched_peaks=5, max_delta_mz=50.0)
    edges = net.build([q_anchor, q_neighbor])
    assert len(edges["MOL_ANCHOR"]) == 1
    assert edges["MOL_ANCHOR"][0].dst_mol_id == "MOL_NEIGHBOR"
    assert edges["MOL_NEIGHBOR"][0].similarity > 0.9

    # Anchor confidently identifies Quercetin; neighbor has two close candidates (methylated Quercetin vs unrelated alkane)
    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    methyl_quercetin = "COc1cc(O)c2c(=O)c(O)c(-c3ccc(O)c(O)c3)oc2c1"
    unrelated = "CCCCCCCCCCCCCCCCCCCC(=O)O"

    mol_cands = {
        "MOL_ANCHOR": [
            {"smiles": quercetin, "metric_ik14": "REFJWTPEDVJJIY", "final_score": 5.0, "exact_cos": 0.92},
            {"smiles": unrelated, "metric_ik14": "OTHER1", "final_score": 1.0, "exact_cos": 0.0},
        ],
        "MOL_NEIGHBOR": [
            {"smiles": unrelated, "metric_ik14": "UNREL1", "final_score": 2.05, "exact_cos": 0.0},
            {"smiles": methyl_quercetin, "metric_ik14": "METHQ1", "final_score": 2.00, "exact_cos": 0.0},
        ],
    }

    updated = net.propagate_scores(mol_cands, prop_weight=0.5)
    # Methylated quercetin should overtake unrelated alkane via scaffold Tanimoto propagation
    assert updated["MOL_NEIGHBOR"][0]["smiles"] == methyl_quercetin
    anchors = net.get_neighbor_anchors("MOL_NEIGHBOR", mol_cands)
    assert len(anchors) == 1 and anchors[0][0] == quercetin


def test_resolve_rank1_collisions_only_demotes_weak_margin() -> None:
    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    luteolin = "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"

    mol_cands = {
        "STRONG": [
            {"smiles": quercetin, "metric_ik14": "REFJWTPEDVJJIY", "final_score": 6.0, "exact_cos": 0.95},
            {"smiles": luteolin, "metric_ik14": "IQPNAANSBPBGFQ", "final_score": 2.0, "exact_cos": 0.10},
        ],
        "WEAK": [
            {"smiles": quercetin, "metric_ik14": "REFJWTPEDVJJIY", "final_score": 2.10, "exact_cos": 0.0},
            {"smiles": luteolin, "metric_ik14": "IQPNAANSBPBGFQ", "final_score": 2.00, "exact_cos": 0.0},
        ],
    }
    resolved = resolve_rank1_collisions(mol_cands, max_weak_margin=0.5, demote_penalty=0.5)
    assert resolved["STRONG"][0] == quercetin
    assert resolved["WEAK"][0] == luteolin
