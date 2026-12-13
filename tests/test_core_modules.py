"""Core unit tests for adduct conversion, modified cosine, physical isomer features, and Class 3 enum."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.class3.biosynth_enum import BiosyntheticEnumerator
from src.class3.trigger_gate import Class3BiosynthGate
from src.data.spectrum_utils import AdductConverter, clean_and_sqrt_spectrum, fast_modified_cosine
from src.features.domain_prior import compute_stereo_free_descriptors, mol_to_morgan_counts
from src.features.isomer_physics import compute_isomer_physics_features


def test_adduct_converter_competition_adducts():
    conv = AdductConverter()
    # Caffeine monoisotopic mass = 194.0803756 Da
    caffeine_m = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C"))
    mh_mz = conv.neutral_mass_to_precursor(caffeine_m, "[M+H]+")
    assert mh_mz == pytest.approx(195.087652, abs=1e-4)
    back_m = conv.precursor_to_neutral_mass(mh_mz, "[M+H]+")
    assert back_m == pytest.approx(caffeine_m, abs=1e-5)

    # Check competition negative formate alias [M+CH2O2-H]-
    fa_mz = conv.neutral_mass_to_precursor(caffeine_m, "[M+CH2O2-H]-")
    assert fa_mz is not None
    assert abs(conv.mass_error_ppm(fa_mz, caffeine_m, "[M+CH2O2-H]-")) < 0.01


def test_modified_cosine_direct_and_shifted():
    mzs1 = np.array([100.05, 150.08, 210.12, 285.07], dtype=np.float64)
    ints1 = np.array([0.3, 0.8, 1.0, 0.5], dtype=np.float64)
    c_mz1, c_int1 = clean_and_sqrt_spectrum(mzs1, ints1, precursor_mz=303.08)

    # Identical spectrum -> cosine 1.0
    cos_same, n_same = fast_modified_cosine(c_mz1, c_int1, 303.08, c_mz1, c_int1, 303.08)
    assert cos_same == pytest.approx(1.0, abs=1e-4)
    assert n_same == 4

    # Methylated analog (+14.01565 Da on precursor and two high fragments)
    shift = 14.01565
    mzs2 = np.array([100.05, 150.08, 210.12 + shift, 285.07 + shift], dtype=np.float64)
    c_mz2, c_int2 = clean_and_sqrt_spectrum(mzs2, ints1, precursor_mz=303.08 + shift)
    cos_shift, n_shift = fast_modified_cosine(
        c_mz1, c_int1, 303.08, c_mz2, c_int2, 303.08 + shift, allow_shift=True
    )
    assert cos_shift > 0.99
    assert n_shift == 4


def test_biosynth_enumerator_methylation_and_hexosylation():
    enum = BiosyntheticEnumerator()
    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    q_mass = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(quercetin))

    # Test O-methylation (+14.015650 Da -> isorhamnetin / rhamnetin isomers)
    meth_prods = enum.enumerate_derivatives(quercetin, target_neutral_mass=q_mass + 14.015650, tol_ppm=10.0)
    assert len(meth_prods) >= 3
    assert all(tname == "o_methylation" for _, tname, _ in meth_prods)

    # Test O-hexosylation (+162.052823 Da -> quercetin glycoside isomers)
    hex_prods = enum.enumerate_derivatives(quercetin, target_neutral_mass=q_mass + 162.052823, tol_ppm=10.0)
    assert len(hex_prods) >= 3
    assert all(tname == "o_hexosylation" for _, tname, _ in hex_prods)


def test_isomer_physics_and_domain_descriptors():
    smi = "COc1ccc(C(=O)O)cc1"  # p-anisic acid (MW 152.0473)
    mol = Chem.MolFromSmiles(smi)
    desc = compute_stereo_free_descriptors(mol)
    fp = mol_to_morgan_counts(mol, 1024)
    assert desc.shape == (25,)
    assert fp.shape == (1024,)
    assert desc[0] == pytest.approx(152.0473, abs=1e-3)

    # Synthetic MS2 containing [M+H-H2O]+ (135.044) and [M+H-CO2]+ (109.065)
    mzs = np.array([109.065, 135.044], dtype=np.float64)
    ints = np.array([0.8, 1.0], dtype=np.float64)
    phys = compute_isomer_physics_features(smi, mzs, ints, precursor_mz=153.0546, ionization_mode="positive")
    assert phys.shape == (8,)
    assert phys[1] > 0.4  # Substantial single-cut intensity coverage
    assert phys[6] > 0.0  # Positive neutral-loss consistency (H2O + CO2 on carboxylic acid)


def test_class3_gate_protects_high_margin_rank1():
    gate = Class3BiosynthGate(max_insert_per_mol=1, rank1_protect_margin=1.5, protect_top_k=2)
    primary = [("CCO", 5.0), ("CCC", 2.0), ("CCCC", 1.0)]
    c3 = [("CCCO", 6.0)]  # High score, but primary rank-1 margin is 3.0 >= 1.5 -> Top-2 protected
    merged = gate.merge_into_ranking(primary, c3, top_k=25)
    assert merged[0][0] == "CCO"
    assert merged[1][0] == "CCC"
    assert merged[2][0] == "CCCO"


def test_meta_ranker_logsumexp_and_non_range_index():
    import pandas as pd
    from src.models.meta_ranker import LGBMMetaRanker, RegularizedLinearRanker

    rows = []
    for m in range(20):
        for c in range(6):
            rows.append(
                {
                    "molecule_id": f"m_{m}",
                    "fold": m % 4,
                    "is_correct": 1 if c == 0 else 0,
                    "s1": (2.0 if c == 0 else -0.5) + 0.05 * c,
                    "s2": (1.0 if c == 0 else 0.0),
                }
            )
    # Deliberately use non-contiguous index to guard EGM P0-7
    df = pd.DataFrame(rows)
    df.index = df.index * 3 + 7

    lin = RegularizedLinearRanker(l2_reg=0.1).fit(df, ["s1", "s2"])
    p_lin = lin.predict(df)
    assert np.all(np.isfinite(p_lin))
    assert p_lin[0] > p_lin[1]

    lgbm = LGBMMetaRanker(num_boost_round=20)
    oof = lgbm.fit_oof(df, ["s1", "s2"])
    assert len(oof) == len(df)
    assert np.all(np.isfinite(oof))
