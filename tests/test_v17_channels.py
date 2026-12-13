"""Unit tests for v17 compliant external channels (GNPS CC0, VTLP, CR1)."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.class3.vt0_channel import VT0VirtualNPChannel
from src.data.external_channels import load_compliant_external_spectra
from src.data.spectrum_utils import AdductConverter


def test_gnps_cc0_loader_drops_nist_and_caps_analog_csr(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "inchikey14": "BSYNRYMUTXBXSQ",
                "normalized_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "adduct": "[M-H]-",
                "ionization_mode": "negative",
                "precursor_mz": 179.0350,
                "ms2_mzs": [93.034, 137.024, 150.030],
                "ms2_normalized_intensities": [0.5, 1.0, 0.3],
                "library": "MSNLIB-NEGATIVE",
            },
            {
                "inchikey14": "BSYNRYMUTXBXSQ",
                "normalized_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "adduct": "[M-H]-",
                "ionization_mode": "negative",
                "precursor_mz": 179.0350,
                "ms2_mzs": [93.034, 137.024, 151.030],
                "ms2_normalized_intensities": [0.6, 1.0, 0.2],
                "library": "GNPS-LIBRARY",
            },
            {
                "inchikey14": "BSYNRYMUTXBXSQ",
                "normalized_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "adduct": "[M-H]-",
                "ionization_mode": "negative",
                "precursor_mz": 179.0350,
                "ms2_mzs": [93.034, 137.024, 152.030],
                "ms2_normalized_intensities": [0.7, 1.0, 0.4],
                "library": "BERKELEY-LAB",
            },
            {
                "inchikey14": "RYYVLZVUVIJVGH",
                "normalized_smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "precursor_mz": 195.0877,
                "ms2_mzs": [110.071, 138.066, 165.070],
                "ms2_normalized_intensities": [0.4, 1.0, 0.2],
                "library": "GNPS-NIST14-MATCHES",
            },
        ]
    )
    cc0_dir = tmp_path / "casmi26-gnps-community-cc0"
    cc0_dir.mkdir(parents=True)
    df.to_parquet(cc0_dir / "gnps_cc0_trainschema.parquet", index=False)

    conv = AdductConverter()
    recs, audits = load_compliant_external_spectra(
        tmp_path,
        adduct_conv=conv,
        query_nms_by_pol={"neg": np.array([180.04226], dtype=np.float64), "pos": np.array([194.0804], dtype=np.float64)},
    )
    assert len(audits) == 1
    assert audits[0].channel == "gnps_community_cc0"
    assert audits[0].excluded_nist_rows == 1
    assert audits[0].loaded_rows == 3
    neg_recs = recs["[M-H]-"]
    assert len(neg_recs) == 3
    # First 2 enter analog CSR; 3rd is exact-only so analog CSR stays compact!
    assert sum(1 for r in neg_recs if not r.get("is_exact_only", False)) == 2
    assert sum(1 for r in neg_recs if r.get("is_exact_only", False)) == 1


def test_vt0_uses_vtlp_e1_learned_prior_over_naive_npar(tmp_path: Path) -> None:
    vt_dir = tmp_path / "casmi26-vt0"
    lp_dir = tmp_path / "casmi26-vtlp"
    vt_dir.mkdir()
    lp_dir.mkdir()

    # Candidate 0 has higher npar=5 but very low learned prior (-4.0);
    # Candidate 1 has lower npar=1 but very high learned prior (+3.5).
    smis = [b"CC(=O)Oc1ccccc1C(=O)O", b"Cn1cnc2c1c(=O)n(C)c(=O)n2C"]
    buf = np.frombuffer(b"".join(smis), dtype=np.uint8)
    offs = np.array([0, len(smis[0]), len(smis[0]) + len(smis[1])], dtype=np.int64)
    masses = np.array([180.04226, 180.04230], dtype=np.float64)
    npar = np.array([5, 1], dtype=np.int32)
    pc = np.array([0, 0], dtype=np.int8)
    lp_e1 = np.array([-4.0, 3.5], dtype=np.float16)

    np.save(vt_dir / "vt_mass.npy", masses)
    np.save(vt_dir / "vt_off.npy", offs)
    np.save(vt_dir / "vt_smiles.npy", buf)
    np.save(vt_dir / "vt_npar.npy", npar)
    np.save(vt_dir / "vt_pc.npy", pc)
    np.save(lp_dir / "vt_lp_e1.npy", lp_e1)

    ch, audit = VT0VirtualNPChannel.from_input_root(tmp_path)
    assert ch is not None and audit is not None
    assert "vtlp_e1" in audit.status
    cands = ch.query_novel_candidates(180.0420, ppm_tol=15.0, max_candidates=2)
    assert len(cands) == 2
    assert cands[0]["smiles"] == "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
    assert cands[0]["vt_lp"] > cands[1]["vt_lp"]
