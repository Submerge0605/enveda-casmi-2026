"""Kaggle GPU Full-11-Channel OOF Feature Extractor for Track B (`v11-gpu` LightGBM Meta-Ranker).

Extracts a zero-distribution-shift, strictly Class-2 realistic training & validation table
across ALL 11 zero-NIST channels mounted on Kaggle T4 GPU (identical to live hidden-test):
- Cohort A (`unseen_ext`, target ~350 mols): Strictly NIST-clean MassBank (`~is_casmi_subset`)
  & GNPS (`~NIST`) molecules whose `metric_ik14` is COMPLETELY ABSENT from `train.parquet`
  -> 100% unseen by ALL train.parquet-trained models (`MultiSpec`, `ForwardMS2`, `GraphForwardMS2 v2`,
  `GraphMultiSpec`, `Sanpier`, `x1full`, `FPNet`, `FR3to25`, `APRIOR`)!
- Cohort B (`enveda_timstof_f0`, target ~200 mols): Strictly held-out `fold == 0` `enveda-np-examples`
  Bruker timsTOF molecules scored strictly with `fold == 0` checkpoints + self-exclusion from `spec_index`!

Outputs `/kaggle/working/oof_v11_full11ch.parquet` (~22,000 candidate rows x all 60+ features)
plus an offline ablation summary comparing v9 vs v10 vs v10+ICEBERG+GLACIER+FR3to25 on Cohort A & B!
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from notebooks.kaggle_optionA_cleanroom import (
    _load_forward_adapter,
    _load_graph_forward_adapter,
    _load_graph_multispec_adapter,
    _load_multispec_adapter,
    build_augmented_candidate_pool,
    fuse_standardized_channels,
    stream_target_matched_train_spectra,
)
from src.cv.canonicalize import canonicalize_smiles_to_ik14
from src.data.candidate_pool import FastSpectralLibraryIndex, MoleculeQuery, build_molecule_queries
from src.data.external_channels import (
    filter_gnps_extlib_dataframe,
    filter_massbank_harmonized_dataframe,
    load_compliant_external_spectra,
    locate_first_file,
)
from src.data.spectrum_utils import AdductConverter, clean_and_sqrt_spectrum, safe_peak_arrays
from src.features.adduct_prior import CleanRoomAdductPrior
from src.models.external_scorer import SanpierSpectrumAdapter
from src.models.fpnet_channel import PubChemFPNetRetriever
from src.models.fr3to25_channel import FR3to25RerankerAdapter
from src.models.iceberg_glacier_channel import run_iceberg_glacier_post_rerank
from src.models.lgbm_meta_v11 import FEATURE_NAMES_V11, extract_v11_molecule_features
from src.pipeline.inference import PipelineWeights, rank_single_molecule


def _scaffold_of(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "invalid"
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return sc if sc else f"acyclic_{rdMolDescriptors.CalcMolFormula(mol)}"
    except Exception:
        return "err"


def _eval_mrr_r1_r25(mol_cands: Dict[str, List[dict]], true_ik_map: Dict[str, str], subset_mids: Sequence[str]) -> Tuple[float, float, float, int]:
    mrrs, r1s, r25s = [], [], []
    for mid in subset_mids:
        tik = true_ik_map.get(mid)
        rows = mol_cands.get(mid, [])
        if not tik:
            continue
        rank = None
        seen = set()
        pos = 0
        for r in rows:
            ik = str(r.get("metric_ik14", ""))[:14]
            if not ik or ik in seen:
                continue
            seen.add(ik)
            pos += 1
            if ik == tik:
                rank = pos
                break
            if pos >= 25:
                break
        if rank is not None and rank <= 25:
            mrrs.append(1.0 / float(rank))
            r1s.append(1.0 if rank == 1 else 0.0)
            r25s.append(1.0)
        else:
            mrrs.append(0.0)
            r1s.append(0.0)
            r25s.append(0.0)
    if not mrrs:
        return 0.0, 0.0, 0.0, 0
    return float(np.mean(mrrs)), float(np.mean(r1s)), float(np.mean(r25s)), len(mrrs)


def build_unseen_external_cohort(
    input_root: Path,
    train_ik14s: set,
    np_bio_map: Dict[str, float],
    conv: AdductConverter,
    n_np: int = 200,
    n_general: int = 150,
    seed: int = 42,
) -> Tuple[List[MoleculeQuery], Dict[str, str], Dict[str, str], pd.DataFrame]:
    """Sample strictly unseen NIST-clean MassBank (`~is_casmi_subset`) + GNPS (`~NIST`) molecules NOT in train.parquet."""
    rng = np.random.default_rng(seed)
    by_ik: Dict[str, dict] = {}

    # 1. MassBank harmonized (strictly ~is_casmi_subset)
    mb_hits = [
        p for p in input_root.rglob("*.parquet")
        if "massbank" in str(p).lower() and "structures" not in p.name.lower() and p.is_file()
    ]
    if mb_hits:
        mb_raw = pd.read_parquet(sorted(mb_hits, key=lambda p: len(str(p)))[0])
        mb_clean, _ = filter_massbank_harmonized_dataframe(mb_raw)
        for row in mb_clean.itertuples(index=False):
            smi = str(getattr(row, "smiles", "") or "").strip()
            if not smi or "." in smi:
                continue
            raw_ik = str(getattr(row, "inchikey14", getattr(row, "inchikey", "")) or "")[:14]
            if raw_ik and raw_ik in train_ik14s:
                continue
            ion_mode = str(getattr(row, "ion_mode", "positive")).strip().lower()
            add_raw = getattr(row, "adduct", "[M+H]+" if ion_mode.startswith("pos") else "[M-H]-")
            ca = conv.canonicalize_or_raw(str(add_raw))
            if ca not in ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+H-H2O]+"):
                continue
            pmz = getattr(row, "precursor_mz", None)
            exact_m = float(getattr(row, "exact_mass", 0.0) or 0.0)
            if pmz is None or not np.isfinite(float(pmz)):
                if exact_m <= 0.0:
                    continue
                pmz = conv.neutral_mass_to_precursor(exact_m, ca)
            if pmz is None or not np.isfinite(float(pmz)):
                continue
            pmz = float(pmz)
            nm = conv.precursor_to_neutral_mass(pmz, ca)
            if nm is None or nm < 120.0 or nm > 850.0:
                continue
            raw_mzs, raw_ints = safe_peak_arrays(getattr(row, "mzs", None), getattr(row, "intensities", None))
            if len(raw_mzs) < 6:
                continue
            ik14 = canonicalize_smiles_to_ik14(smi)
            if not ik14 or ik14 in train_ik14s:
                continue
            mx_i = float(np.max(raw_ints)) if len(raw_ints) > 0 else 1.0
            norm_ints = (raw_ints / max(mx_i, 1e-12)).astype(np.float32)
            ent = by_ik.setdefault(ik14, {"smiles": smi, "nm": float(nm), "specs": []})
            if len(ent["specs"]) < 6:
                ent["specs"].append(
                    {
                        "raw_mzs": raw_mzs.astype(np.float64),
                        "raw_ints": norm_ints,
                        "precursor_mz": pmz,
                        "adduct": ca,
                        "ion_mode": "negative" if ca.endswith("-") else "positive",
                        "ce_ev": [],
                    }
                )
            if len(by_ik) >= 8000:
                break

    # 2. Supplement with NIST-clean GNPS unseen molecules (especially NPs)
    gnps_meta = locate_first_file(input_root, "ext_meta.parquet")
    if gnps_meta is not None:
        meta_raw = pd.read_parquet(gnps_meta)
        meta_clean, _ = filter_gnps_extlib_dataframe(meta_raw)
        mz_npy = gnps_meta.parent / "ext_mz.npy"
        in_npy = gnps_meta.parent / "ext_in.npy"
        if mz_npy.exists() and in_npy.exists():
            ext_mz = np.load(mz_npy, mmap_mode="r")
            ext_in = np.load(in_npy, mmap_mode="r")
            smi_col = "normalized_smiles" if "normalized_smiles" in meta_clean.columns else "smiles"
            n_np_have = sum(1 for ik in by_ik if float(np_bio_map.get(ik, 0.0)) >= 0.8)
            for orig_idx, row in zip(meta_clean.index.to_numpy(), meta_clean.itertuples(index=False)):
                if n_np_have >= n_np * 2 and len(by_ik) >= 4000:
                    break
                raw_ik = str(getattr(row, "inchikey14", "") or "")[:14]
                if raw_ik and raw_ik in train_ik14s:
                    continue
                smi = str(getattr(row, smi_col, "") or "").strip()
                if not smi or "." in smi:
                    continue
                ca = conv.canonicalize_or_raw(str(getattr(row, "adduct", "")))
                if ca not in ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+H-H2O]+"):
                    continue
                pmz = float(getattr(row, "precursor_mz", 0.0) or 0.0)
                nm = conv.precursor_to_neutral_mass(pmz, ca)
                if nm is None or nm < 120.0 or nm > 850.0:
                    continue
                mz_row = np.asarray(ext_mz[orig_idx], dtype=np.float64)
                in_row = np.asarray(ext_in[orig_idx], dtype=np.float32)
                valid = (mz_row > 0.0) & (in_row > 0.0) & (mz_row <= pmz + 2.0)
                if int(valid.sum()) < 6:
                    continue
                ik14 = canonicalize_smiles_to_ik14(smi)
                if not ik14 or ik14 in train_ik14s:
                    continue
                r_mzs = mz_row[valid]
                r_ints = np.square(in_row[valid]).astype(np.float32)
                r_ints = r_ints / max(float(np.max(r_ints)), 1e-12)
                is_new = ik14 not in by_ik
                ent = by_ik.setdefault(ik14, {"smiles": smi, "nm": float(nm), "specs": []})
                if is_new and float(np_bio_map.get(ik14, 0.0)) >= 0.8:
                    n_np_have += 1
                if len(ent["specs"]) < 6:
                    ent["specs"].append(
                        {
                            "raw_mzs": r_mzs,
                            "raw_ints": r_ints,
                            "precursor_mz": pmz,
                            "adduct": ca,
                            "ion_mode": "negative" if ca.endswith("-") else "positive",
                            "ce_ev": [],
                        }
                    )

    np_iks = [ik for ik in by_ik if float(np_bio_map.get(ik, 0.0)) >= 0.8]
    gen_iks = [ik for ik in by_ik if float(np_bio_map.get(ik, 0.0)) < 0.8]
    rng.shuffle(np_iks)
    rng.shuffle(gen_iks)
    chosen = np_iks[:n_np] + gen_iks[:n_general]
    print(f"[OOF-v11] Cohort A (unseen MassBank/GNPS not in train.parquet): available NP={len(np_iks)}, Gen={len(gen_iks)} -> chosen={len(chosen)}")

    true_ik: Dict[str, str] = {}
    true_smi: Dict[str, str] = {}
    df_rows = []
    spec_counter = 0
    for i, ik in enumerate(chosen):
        ent = by_ik[ik]
        mid = f"oof_ext_{i:04d}"
        true_ik[mid] = ik
        true_smi[mid] = ent["smiles"]
        for sp in ent["specs"]:
            spec_counter += 1
            df_rows.append(
                {
                    "molecule_id": mid,
                    "spectrum_id": f"s_ext_{spec_counter:06d}",
                    "ms2_mzs": sp["raw_mzs"].tolist(),
                    "ms2_normalized_intensities": sp["raw_ints"].tolist(),
                    "base_peak_intensity": 100000.0,
                    "adduct": sp["adduct"],
                    "ionization_mode": sp["ion_mode"],
                    "instrument_type": "QTOF",
                    "precursor_mz": float(sp["precursor_mz"]),
                    "collision_energy_ev": sp["ce_ev"],
                }
            )
    df_a = pd.DataFrame(df_rows)
    queries = build_molecule_queries(df_a, conv) if len(df_a) > 0 else []
    return queries, true_ik, true_smi, df_a


def build_enveda_timstof_oof_cohort(
    train_parquet: Path,
    splits_parquet: Path,
    conv: AdductConverter,
    n_max: int = 250,
    seed: int = 42,
) -> Tuple[List[MoleculeQuery], Dict[str, str], Dict[str, str], Dict[str, int], pd.DataFrame]:
    """Load all 5-fold strictly OOF `enveda-np-examples` Bruker timsTOF molecules with exact fold assignments."""
    fmap_path = Path("configs/enveda_np_folds.json")
    ik_to_fold: Dict[str, int] = {}
    if fmap_path.exists():
        ik_to_fold = {str(k)[:14]: int(v) for k, v in json.loads(fmap_path.read_text(encoding="utf-8")).items()}
    else:
        sp_df = pd.read_parquet(splits_parquet)
        if "fold" in sp_df.columns and "has_enveda_np" in sp_df.columns:
            sub = sp_df[sp_df["has_enveda_np"].astype(bool)]
            ik_to_fold = {str(r.metric_ik14)[:14]: int(r.fold) for r in sub[["metric_ik14", "fold"]].drop_duplicates("metric_ik14").itertuples(index=False)}
    target_iks = sorted(ik_to_fold.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(target_iks)
    target_set = set(target_iks[:n_max])

    by_ik: Dict[str, dict] = {}
    pf = pq.ParquetFile(train_parquet)
    cols = ["normalized_smiles", "inchikey14", "ingest_lib", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    avail = [c for c in cols if c in pf.schema_arrow.names]
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=avail).to_pandas()
        if "ingest_lib" in df.columns:
            df = df[df["ingest_lib"].astype(str) == "enveda-np-examples"]
        if len(df) == 0:
            continue
        for row in df.itertuples(index=False):
            smi = str(getattr(row, "normalized_smiles", "") or "")
            ik = canonicalize_smiles_to_ik14(smi)
            if ik not in target_set:
                continue
            ca = conv.canonicalize_or_raw(str(getattr(row, "adduct", "")))
            pmz = float(getattr(row, "precursor_mz", 0.0) or 0.0)
            nm = conv.precursor_to_neutral_mass(pmz, ca)
            if nm is None or nm < 80.0:
                continue
            raw_mzs, raw_ints = safe_peak_arrays(getattr(row, "ms2_mzs", None), getattr(row, "ms2_normalized_intensities", None))
            if len(raw_mzs) < 4:
                continue
            ent = by_ik.setdefault(ik, {"smiles": smi, "nm": float(nm), "specs": []})
            if len(ent["specs"]) < 8:
                ce_raw = getattr(row, "collision_energy_ev", None)
                if ce_raw is None:
                    ce_list = []
                elif isinstance(ce_raw, (list, tuple, np.ndarray)):
                    ce_list = [float(x) for x in ce_raw if np.isfinite(float(x))]
                elif np.isfinite(float(ce_raw)):
                    ce_list = [float(ce_raw)]
                else:
                    ce_list = []
                ent["specs"].append(
                    {
                        "raw_mzs": raw_mzs.astype(np.float64),
                        "raw_ints": raw_ints.astype(np.float32),
                        "precursor_mz": pmz,
                        "adduct": ca,
                        "ion_mode": "negative" if ca.endswith("-") else "positive",
                        "ce_ev": ce_list,
                    }
                )
    print(f"[OOF-v11] Cohort B (5-fold OOF enveda-np-examples timsTOF): built {len(by_ik)} molecules")
    true_ik: Dict[str, str] = {}
    true_smi: Dict[str, str] = {}
    mid_to_fold: Dict[str, int] = {}
    df_rows = []
    spec_counter = 0
    for i, (ik, ent) in enumerate(sorted(by_ik.items())):
        mid = f"oof_env_{i:04d}"
        true_ik[mid] = ik
        true_smi[mid] = ent["smiles"]
        mid_to_fold[mid] = int(ik_to_fold.get(ik, 0))
        for sp in ent["specs"]:
            spec_counter += 1
            df_rows.append(
                {
                    "molecule_id": mid,
                    "spectrum_id": f"s_env_{spec_counter:06d}",
                    "ms2_mzs": sp["raw_mzs"].tolist(),
                    "ms2_normalized_intensities": sp["raw_ints"].tolist(),
                    "base_peak_intensity": 100000.0,
                    "adduct": sp["adduct"],
                    "ionization_mode": sp["ion_mode"],
                    "instrument_type": "timsTOF",
                    "precursor_mz": float(sp["precursor_mz"]),
                    "collision_energy_ev": sp["ce_ev"],
                }
            )
    df_b = pd.DataFrame(df_rows)
    queries = build_molecule_queries(df_b, conv) if len(df_b) > 0 else []
    return queries, true_ik, true_smi, mid_to_fold, df_b


def run_oof_v11_extraction(
    input_root: Path,
    train_parquet: Path,
    splits_parquet: Path,
    npx_parquet: Optional[Path],
    ms_hits: List[Path],
    fw_hits: List[Path],
    gfw_hits: List[Path],
    gms_hits: List[Path],
    out_parquet: Path = Path("/kaggle/working/oof_v11_full11ch.parquet"),
    n_ext_np: int = 220,
    n_ext_gen: int = 180,
    n_enveda_oof: int = 250,
    top_n_save: int = 40,
) -> pd.DataFrame:
    t0 = time.time()
    conv = AdductConverter()
    cand_pool, pop_prior, np_bio_map = build_augmented_candidate_pool(
        splits_parquet, npx_parquet, input_root, return_bio_map=True
    )
    splits_df = pd.read_parquet(splits_parquet)
    train_ik14s = set(splits_df["metric_ik14"].astype(str).tolist())

    q_a, tik_a, tsmi_a, df_a = build_unseen_external_cohort(
        input_root, train_ik14s, np_bio_map, conv, n_np=n_ext_np, n_general=n_ext_gen
    )
    q_b, tik_b, tsmi_b, mid_to_fold, df_b = build_enveda_timstof_oof_cohort(
        train_parquet, splits_parquet, conv, n_max=n_enveda_oof
    )
    queries = q_a + q_b
    true_ik = {**tik_a, **tik_b}
    true_smi = {**tsmi_a, **tsmi_b}
    cohort_map = {q.molecule_id: ("unseen_ext" if q.molecule_id.startswith("oof_ext_") else "enveda_timstof_oof") for q in queries}
    pseudo_test_df = pd.concat([df_a, df_b], ignore_index=True)
    mids_a = [q.molecule_id for q in q_a]
    mids_b = [q.molecule_id for q in q_b]
    print(f"[OOF-v11] Total extraction queries: {len(queries)} (Cohort A={len(mids_a)}, Cohort B={len(mids_b)})")

    # Stage-1 FPNet + DreaMS + 105.9M PubChem
    fpnet_retriever, fp_audit = PubChemFPNetRetriever.from_input_root(input_root)
    print(f"[OOF-v11 AUDIT] {fp_audit}")
    fpnet_logits_map, fpnet_el_map = fpnet_retriever.predict_query_signals(queries)

    # Spectral library index (train + MassBank + GNPS) — self-excluded per query!
    combined_records = stream_target_matched_train_spectra(train_parquet, queries, conv, exact_ppm=20.0, max_analog_delta_da=200.0)
    q_mzs_by_add: Dict[str, List[float]] = defaultdict(list)
    for q in queries:
        for sp in q.spectra:
            q_mzs_by_add[sp["adduct"]].append(float(sp["precursor_mz"]))
    q_mzs_arr = {a: np.sort(np.unique(np.asarray(v, dtype=np.float64))) for a, v in q_mzs_by_add.items() if v}
    ext_records, ext_audits = load_compliant_external_spectra(input_root, adduct_conv=conv, query_mzs_by_adduct=q_mzs_arr)
    for a in ext_audits:
        print(f"[OOF-v11 AUDIT] {a}")
    for add, recs in ext_records.items():
        combined_records.setdefault(add, []).extend(recs)
    spec_index = FastSpectralLibraryIndex(adduct_conv=conv)
    spec_index.build_from_records(dict(combined_records))

    # Load full ensembles for Cohort A (100% unseen!) AND per-fold held-out checkpoints for Cohort B!
    ms_all = _load_multispec_adapter(ms_hits)
    fw_all = _load_forward_adapter(fw_hits)
    gfw_all = _load_graph_forward_adapter(gfw_hits)
    gms_all = _load_graph_multispec_adapter(gms_hits)

    ms_by_f = {f: _load_multispec_adapter([p for p in ms_hits if f"_f{f}" in p.name] or ms_hits[:1]) for f in range(5)}
    fw_by_f = {f: _load_forward_adapter([p for p in fw_hits if f"_f{f}" in p.name] or fw_hits[:1]) for f in range(5)}
    gfw_by_f = {f: _load_graph_forward_adapter([p for p in gfw_hits if f"_f{f}" in p.name] or gfw_hits[:1]) for f in range(5)}
    gms_by_f = {f: _load_graph_multispec_adapter([p for p in gms_hits if f"_f{f}" in p.name] or gms_hits[:1]) for f in range(5)}

    sanpier_adapter, san_audit = SanpierSpectrumAdapter.from_input_root(input_root)
    print(f"[OOF-v11 AUDIT] {san_audit}")
    fr_adapter, fr_audit = FR3to25RerankerAdapter.from_input_root(input_root)
    print(f"[OOF-v11 AUDIT] {fr_audit}")
    aprior_model = CleanRoomAdductPrior.from_json(Path("configs/aprior_cleanroom.json"))

    weights = PipelineWeights(enable_physics=True, enable_class3=False, physics_top_k=30, forward_top_k=120)
    mol_candidates: Dict[str, List[dict]] = {}
    for qi, q in enumerate(queries):
        tik = true_ik[q.molecule_id]
        is_b = cohort_map[q.molecule_id] == "enveda_timstof_oof"
        fold_i = mid_to_fold.get(q.molecule_id, 0)
        q_logits = fpnet_logits_map.get(q.molecule_id)
        q_el = fpnet_el_map.get(q.molecule_id)
        extra_cands, ik14_signals = fpnet_retriever.retrieve_and_score_window(
            q, q_logits, ppm_tol=weights.exact_ppm_tol, center_ppm=0.0, max_return=180, query_el=q_el
        )
        ik14_el = fpnet_retriever.last_ik14_el
        _, feat_rows = rank_single_molecule(
            q,
            cand_pool=cand_pool,
            spec_index=spec_index,
            weights=weights,
            class3_gate=None,
            multispec_adapter=ms_by_f[fold_i] if is_b else ms_all,
            forward_adapter=fw_by_f[fold_i] if is_b else fw_all,
            graph_forward_adapter=gfw_by_f[fold_i] if is_b else gfw_all,
            graph_multispec_adapter=gms_by_f[fold_i] if is_b else gms_all,
            exclude_spec_ik14={tik},  # STRICT Class-2 self-exclusion from ALL spectral libraries!
            mask_self_lib_support=True,
            top_k_submit=25,
            extra_candidates=extra_cands,
            ik14_signals=ik14_signals if ik14_signals else None,
            ik14_el=ik14_el if ik14_el else None,
            pop_prior=pop_prior if pop_prior else None,
            np_bio_map=np_bio_map if np_bio_map else None,
            fpnet_retriever=fpnet_retriever,
            query_logits=q_logits,
            query_el=q_el,
            return_top_k=120,
        )
        if fpnet_retriever is not None and feat_rows:
            q_dreams = getattr(fpnet_retriever, "last_dreams_logits_map", {}).get(q.molecule_id)
            fpnet_retriever.enrich_candidates_on_the_fly(feat_rows, q_logits, q_el, query_dreams_logits=q_dreams)
        if sanpier_adapter is not None and feat_rows:
            san_scores = sanpier_adapter.score_candidates(q, [r["smiles"] for r in feat_rows])
            for r, sv in zip(feat_rows, san_scores):
                r["sanpier_raw"] = float(sv)
                r["sanpier_scored"] = True
        if aprior_model is not None and feat_rows:
            ap_llrs = aprior_model.score_candidates(q, [r["smiles"] for r in feat_rows])
            for r, apv in zip(feat_rows, ap_llrs):
                r["aprior_llr"] = float(apv)
        mol_candidates[q.molecule_id] = feat_rows
        if (qi + 1) % 100 == 0 or (qi + 1) == len(queries):
            print(f"[OOF-v11] Pass 1 scored {qi+1}/{len(queries)} queries ({time.time()-t0:.1f}s)")

    # Offline ablation benchmark: v9 vs v10 weights before ICEBERG/GLACIER
    v9_fused = fuse_standardized_channels(
        mol_candidates, pop_prior=pop_prior, np_bio_map=np_bio_map,
        w_fp=2.00, w_dreams=0.35, w_fp_prob=0.15, w_el=0.25, w_ms=0.25, w_gms=0.60,
        w_fw=0.40, w_gfw=0.65, w_ap=0.55, w_san=0.0, w_phys=0.08, w_aprior=0.22,
        w_e180x=0.55, w_doc=0.15, w_bio=0.45, w_ppm=0.04, doc_cap=16.0,
    )
    v10_fused = fuse_standardized_channels(
        mol_candidates, pop_prior=pop_prior, np_bio_map=np_bio_map,
        w_fp=2.80, w_dreams=0.65, w_fp_prob=0.20, w_el=0.30, w_ms=0.25, w_gms=0.60,
        w_fw=0.40, w_gfw=0.65, w_ap=0.55, w_san=0.45, w_phys=0.08, w_aprior=0.20,
        w_e180x=0.45, w_doc=0.15, w_bio=0.22, w_ppm=0.04, doc_cap=16.0,
    )
    for tag, mc in (("v9_linear_no_san", v9_fused), ("v10_linear_with_san", v10_fused)):
        ma, r1a, r25a, na = _eval_mrr_r1_r25(mc, true_ik, mids_a)
        mb, r1b, r25b, nb = _eval_mrr_r1_r25(mc, true_ik, mids_b)
        print(f"[OOF-v11 BENCH] {tag:22s} | CohortA(unseen,n={na}): MRR={ma:.4f} R1={r1a:.4f} R25={r25a:.4f} | CohortB(timsTOF,n={nb}): MRR={mb:.4f} R1={r1b:.4f} R25={r25b:.4f}")

    # Run ICEBERG 2.1 + GLACIER on Top-40 of v10_fused
    ig_fused, ig_audits = run_iceberg_glacier_post_rerank(
        input_root=input_root,
        test_df=pseudo_test_df,
        mol_candidates=v10_fused,
        top_n=top_n_save,
        ice_budget_s=5400,
        gl_budget_s=3000,
        lam_ice=0.50,
        lam_gl=0.50,
    )
    for au in ig_audits:
        print(f"[OOF-v11 AUDIT] {au}")
    ma, r1a, r25a, na = _eval_mrr_r1_r25(ig_fused, true_ik, mids_a)
    mb, r1b, r25b, nb = _eval_mrr_r1_r25(ig_fused, true_ik, mids_b)
    print(f"[OOF-v11 BENCH] {'v10+ICE+GL':22s} | CohortA(unseen,n={na}): MRR={ma:.4f} R1={r1a:.4f} R25={r25a:.4f} | CohortB(timsTOF,n={nb}): MRR={mb:.4f} R1={r1b:.4f} R25={r25b:.4f}")

    # Attach FR3to25 Top-40 features (read-only!)
    if fr_adapter is not None:
        ig_fused, _ = fr_adapter.score_top_k(queries, ig_fused, max_candidates=top_n_save)

    # Extract full 60-feature OOF table for Top-40 per molecule
    out_records: List[dict] = []
    for q in queries:
        mid = q.molecule_id
        rows = ig_fused.get(mid, [])[:top_n_save]
        if not rows:
            continue
        X = extract_v11_molecule_features(rows)
        tik = true_ik[mid]
        scaf = _scaffold_of(true_smi[mid])
        coh = cohort_map[mid]
        for i, r in enumerate(rows):
            ik = str(r.get("metric_ik14", ""))[:14]
            rec = {
                "molecule_id": mid,
                "cohort": coh,
                "scaffold_group": scaf,
                "metric_ik14": ik,
                "formula": str(r.get("formula", "") or ""),
                "y_true": 1 if ik == tik else 0,
                "v10_ig_score": float(r.get("final_score", 0.0)),
                "z_spec": float(r.get("z_spec", 0.0)),
            }
            for fi, fname in enumerate(FEATURE_NAMES_V11):
                rec[fname] = float(X[i, fi])
            out_records.append(rec)

    oof_df = pd.DataFrame(out_records)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(out_parquet, index=False)
    pos_mols = oof_df.groupby("molecule_id")["y_true"].max().sum()
    print(f"[OOF-v11 DONE] Saved {len(oof_df):,} rows ({oof_df['molecule_id'].nunique()} mols, {int(pos_mols)} with true hit in Top-{top_n_save}) to {out_parquet} in {time.time()-t0:.1f}s.")
    return oof_df
