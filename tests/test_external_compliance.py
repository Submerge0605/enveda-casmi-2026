"""Compliance tests ensuring NIST data and un-provenanced external libraries are strictly blocked."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.external_channels import (
    PubChemTierChannel,
    filter_gnps_extlib_dataframe,
    filter_massbank_harmonized_dataframe,
    load_compliant_external_spectra,
    load_natural_product_knowledge_table,
    load_popularity_prior_table,
)


def test_gnps_extlib_blocks_missing_provenance_column() -> None:
    df_legacy = pd.DataFrame({"smiles": ["CCO"], "precursor_mz": [47.05]})
    with pytest.raises(ValueError, match="COMPLIANCE BLOCK"):
        filter_gnps_extlib_dataframe(df_legacy)


def test_gnps_extlib_drops_all_nist_rows_case_insensitive() -> None:
    df = pd.DataFrame(
        {
            "smiles": ["CCO", "CCC", "CCN", "CCCC"],
            "source_library": ["GNPS", "NIST20", "nist_hr", "MassBank"],
        }
    )
    clean, n_nist = filter_gnps_extlib_dataframe(df)
    assert n_nist == 2
    assert len(clean) == 2
    assert set(clean["source_library"]) == {"GNPS", "MassBank"}


def test_massbank_harmonized_drops_casmi_subset_and_null_smiles() -> None:
    df = pd.DataFrame(
        {
            "smiles": ["CCO", "CCC", None],
            "is_casmi_subset": [False, True, False],
        }
    )
    clean, n_drop = filter_massbank_harmonized_dataframe(df)
    assert n_drop == 2
    assert len(clean) == 1
    assert clean.iloc[0]["smiles"] == "CCO"


def test_gnps_mmap_peak_indexing_excludes_nist_and_keeps_alignment(tmp_path: Path) -> None:
    gnps_dir = tmp_path / "gnps_full"
    gnps_dir.mkdir()
    meta = pd.DataFrame(
        {
            "inchikey14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
            "normalized_smiles": ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "CCO", "c1ccccc1O"],
            "adduct": ["[M+H]+", "[M+H]+", "[M+H]+"],
            "precursor_mz": [303.05, 47.05, 95.05],
            "source_library": ["gnps2:GNPS-NIST14-MATCHES", "gnps2:BMDMS-NP", "gnps2:RESPECT"],
        }
    )
    meta.to_parquet(gnps_dir / "ext_meta.parquet", index=False)
    mz = np.zeros((3, 8), dtype=np.float32)
    inten = np.zeros((3, 8), dtype=np.float32)
    mz[0, :4] = [100.0, 150.0, 200.0, 250.0]
    inten[0, :4] = [0.5, 0.8, 1.0, 0.4]
    mz[2, :4] = [40.0, 55.0, 65.0, 77.0]
    inten[2, :4] = [0.4, 0.9, 1.0, 0.6]
    np.save(gnps_dir / "ext_mz.npy", mz)
    np.save(gnps_dir / "ext_in.npy", inten)

    recs, audits = load_compliant_external_spectra(
        tmp_path,
        query_mzs_by_adduct={"[M+H]+": np.array([95.05, 303.05], dtype=np.float64)},
    )
    assert any(a.channel == "gnps_extlib_spectra" and a.excluded_nist_rows == 1 for a in audits)
    mh = recs.get("[M+H]+", [])
    assert len(mh) == 1
    assert mh[0]["smiles"] == "c1ccccc1O"
    assert abs(float(mh[0]["mzs"][-1]) - 77.0) < 1e-4


def test_pubchem_tier_mmap_channel_and_np_pop_columns(tmp_path: Path) -> None:
    # Verify mono_mass & pop column aliases
    pd.DataFrame({"canonical_smiles": ["CCO"], "mono_mass": [46.041865], "n_references": [12]}).to_parquet(
        tmp_path / "natural_products.parquet", index=False
    )
    np_df, np_audit = load_natural_product_knowledge_table(tmp_path)
    assert np_audit is not None and np_audit.status == "approved"
    assert abs(float(np_df.iloc[0]["exact_mass"]) - 46.041865) < 1e-5

    pd.DataFrame({"inchikey14": ["RYYVLZVUVIJVGH"], "pop": [14.2]}).to_csv(tmp_path / "pool_popularity.csv", index=False)
    pop_map, pop_audit = load_popularity_prior_table(tmp_path)
    assert pop_audit is not None and abs(pop_map["RYYVLZVUVIJVGH"] - 14.2) < 1e-5

    # Verify memory-mapped PubChemTierChannel
    pc_root = tmp_path / "pubchem_prior"
    tier_dir = pc_root / "casmi26-pubchem-tier"
    tier_dir.mkdir(parents=True)
    smis = [b"c1ccccc1O", b"Cn1cnc2c1c(=O)n(C)c(=O)n2C"]
    buf = np.frombuffer(b"".join(smis), dtype=np.uint8)
    offs = np.array([0, len(smis[0]), len(smis[0]) + len(smis[1])], dtype=np.int64)
    np.save(tier_dir / "pc_mass.npy", np.array([94.041865, 194.080376], dtype=np.float64))
    np.save(tier_dir / "pc_off.npy", offs)
    np.save(tier_dir / "pc_smiles.npy", buf)
    np.save(pc_root / "pc_ik14.npy", np.array([b"ISWSIDIOOBJBQZ", b"RYYVLZVUVIJVGH"], dtype="|S14"))
    np.save(pc_root / "pc_lsid.npy", np.array([2.0, 6.0], dtype=np.float16))
    np.save(pc_root / "pc_lpmid.npy", np.array([1.0, 8.0], dtype=np.float16))
    np.save(pc_root / "pc_np.npy", np.array([0, 3], dtype=np.uint8))

    ch, audit = PubChemTierChannel.from_input_root(tmp_path)
    assert ch is not None and audit is not None and audit.loaded_rows == 2
    hits = ch.query_mass_window(194.080376, ppm_tol=15.0, center_ppm=0.0, max_candidates=10)
    assert len(hits) == 1
    assert hits[0]["metric_ik14"] == "RYYVLZVUVIJVGH"
    assert hits[0]["smiles"] == "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
    assert hits[0]["doc_score"] > 14.0
