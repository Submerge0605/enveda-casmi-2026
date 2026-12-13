"""Modular offline inference & local Golden Val benchmark pipeline for Enveda CASMI 2026.

Hardened per EGM audit:
- Re-sorts only `scored_rows[:physics_top_k]` during Stage C (eliminates un-evaluated cliff, P1-6).
- Looks up real exact mass & pool metadata for `spec_index`-injected candidates (P1-6).
- Applies consistent `-w_unexp_major_pen` to Class 3 candidates & passes `existing_ik14s` (P0-6).
- Case-insensitive polarity check (P2-5) & canonical adduct pass-through to isomer physics (P1-9).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

from src.class3.trigger_gate import Class3BiosynthGate
from src.cv.canonicalize import deduplicate_ranked_smiles
from src.data.candidate_pool import (
    FastSpectralLibraryIndex,
    MassIndexedCandidatePool,
    MoleculeQuery,
    build_molecule_queries,
)
from src.data.spectrum_utils import AdductConverter
from src.features.isomer_physics import compute_isomer_physics_features
from src.models.infer_neural import _get_raw_mol_features

_MFP_GEN_M2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_MFP_GEN_M3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
_MFP_GEN_AP = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
_MULTIFP_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_ZERO_2048_PACKED = np.zeros(256, dtype=np.uint8)
_ZERO_167_PACKED = np.zeros(21, dtype=np.uint8)


def get_multifp_packed(smiles: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached bit-packed (Morgan2-2048, Morgan3-2048, AtomPair-2048, MACCS-167) fingerprints."""
    cached = _MULTIFP_CACHE.get(smiles)
    if cached is not None:
        return cached
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        val = (_ZERO_2048_PACKED, _ZERO_2048_PACKED, _ZERO_2048_PACKED, _ZERO_167_PACKED)
    else:
        m2 = np.packbits(_MFP_GEN_M2.GetFingerprintAsNumPy(mol).astype(np.uint8))
        m3 = np.packbits(_MFP_GEN_M3.GetFingerprintAsNumPy(mol).astype(np.uint8))
        ap = np.packbits(_MFP_GEN_AP.GetFingerprintAsNumPy(mol).astype(np.uint8))
        mc = np.packbits(np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8))
        val = (m2, m3, ap, mc)
    if len(_MULTIFP_CACHE) >= 80_000:
        _MULTIFP_CACHE.clear()
    _MULTIFP_CACHE[smiles] = val
    return val


def compute_multifp_tanimoto_matrix(
    cand_smiles: List[str],
    ref_smiles: List[str],
    weights: Tuple[float, float, float, float] = (0.45, 0.20, 0.25, 0.10),
) -> np.ndarray:
    """Compute weighted 4-FP Tanimoto matrix (Morgan2 + Morgan3 + AtomPair + MACCS, E055 +0.0269 MRR)."""
    nc = len(cand_smiles)
    nr = len(ref_smiles)
    if nc == 0 or nr == 0:
        return np.zeros((nc, nr), dtype=np.float32)
    c_fps = [get_multifp_packed(s) for s in cand_smiles]
    r_fps = [get_multifp_packed(s) for s in ref_smiles]
    tan_tot = np.zeros((nc, nr), dtype=np.float32)
    bit_lens = (2048, 2048, 2048, 167)
    for fi, (w, blen) in enumerate(zip(weights, bit_lens)):
        if w <= 0.0:
            continue
        A = np.unpackbits(np.stack([x[fi] for x in c_fps], axis=0), axis=1)[:, :blen].astype(np.float32)
        B = np.unpackbits(np.stack([x[fi] for x in r_fps], axis=0), axis=1)[:, :blen].astype(np.float32)
        inter = A @ B.T
        denom = A.sum(axis=1, keepdims=True) + B.sum(axis=1, keepdims=True).T - inter
        tan_tot += float(w) * (inter / np.maximum(denom, 1e-6))
    return tan_tot


def _compute_analog_tanimoto_prop(
    candidate_smiles: List[str],
    analog_hits: Dict[str, float],
    min_analog_sim: float = 0.35,
    max_analogs: int = 60,
) -> np.ndarray:
    """Propagate spectral analog hits to candidates via 4-FP Multi-Topology Tanimoto (M2+M3+AtomPair+MACCS)."""
    n = len(candidate_smiles)
    if n == 0 or not analog_hits:
        return np.zeros(n, dtype=np.float32)
    top_an = sorted(
        ((smi, float(sim)) for smi, sim in analog_hits.items() if float(sim) >= min_analog_sim),
        key=lambda x: x[1],
        reverse=True,
    )[:max_analogs]
    if not top_an:
        return np.zeros(n, dtype=np.float32)

    tan = compute_multifp_tanimoto_matrix(candidate_smiles, [s for s, _ in top_an])
    sims = np.asarray([sim for _, sim in top_an], dtype=np.float32)
    w_sim = sims ** 3.0
    ap_max = np.max(tan * w_sim[None, :], axis=1)
    ap_mean = (tan @ (sims ** 4.0)) / (float(np.sum(sims ** 4.0)) + 1e-6)
    return (0.75 * ap_max + 0.25 * ap_mean).astype(np.float32)


@dataclass
class PipelineWeights:
    w_exact_cos: float = 4.5
    w_exact_leader_bonus: float = 7.0
    w_matched_peaks: float = 0.08
    w_mass_ppm: float = 0.25
    w_np_prior: float = 1.4
    w_e180_penalty: float = 0.9
    w_lib_support: float = 0.35
    w_phys_cov: float = 1.2
    w_phys_top10: float = 0.6
    w_phys_nl: float = 0.5
    w_unexp_major_pen: float = 0.4
    w_multispec_neural: float = 1.8
    w_forward_cos: float = 1.6
    w_forward_top10: float = 0.4
    timstof_ppm_center: float = 2.0
    timstof_ppm_free: float = 5.0
    enable_physics: bool = True
    enable_class3: bool = False  # Opt-in after mixed Class 1/2/3 calibration
    physics_top_k: int = 40
    forward_top_k: int = 80
    exact_ppm_tol: float = 12.0


def compute_timstof_mass_penalty(ppm_err: float, center: float = 2.0, free_zone: float = 5.0) -> float:
    """V8 5-ppm timsTOF mass prior: zero inside [center-free, center+free] ([-3, +7] ppm), bounded <= 25.0."""
    return float(min(max(0.0, abs(ppm_err - center) - free_zone), 25.0))


def rank_single_molecule(
    query: MoleculeQuery,
    cand_pool: MassIndexedCandidatePool,
    spec_index: Optional[FastSpectralLibraryIndex] = None,
    weights: Optional[PipelineWeights] = None,
    class3_gate: Optional[Class3BiosynthGate] = None,
    multispec_adapter=None,
    forward_adapter=None,
    graph_forward_adapter=None,
    graph_multispec_adapter=None,
    exclude_spec_ik14: Optional[set] = None,
    exclude_pool_ik14: Optional[set] = None,
    mask_self_lib_support: bool = False,
    top_k_submit: int = 25,
    extra_candidates: Optional[List[dict]] = None,
    ik14_signals: Optional[Dict[str, Tuple[float, float]]] = None,
    ik14_el: Optional[Dict[str, float]] = None,
    pop_prior: Optional[Dict[str, float]] = None,
    np_bio_map: Optional[Dict[str, float]] = None,
    fpnet_retriever=None,
    query_logits: Optional[np.ndarray] = None,
    query_el: Optional[np.ndarray] = None,
    return_top_k: int = 120,
    v4b_by_ik: Optional[Dict[str, dict]] = None,
) -> Tuple[List[str], List[dict]]:
    """Run Stages A-E for a single MoleculeQuery and return (dedup_smiles[:25], candidate_feature_rows)."""
    w = weights or PipelineWeights()

    # Stage A1: timsTOF-aligned neutral-mass window recall from 730k COCONUT/LOTUS/train pool (5 mDa floor inside pool)
    cands = cand_pool.query_mass_window(
        query.consensus_neutral_mass,
        ppm_tol=w.exact_ppm_tol,
        center_ppm=w.timstof_ppm_center,
        exclude_ik14=exclude_pool_ik14,
        max_candidates=450,
    )
    if not cands and w.exact_ppm_tol < 25.0:
        cands = cand_pool.query_mass_window(
            query.consensus_neutral_mass,
            ppm_tol=25.0,
            center_ppm=w.timstof_ppm_center,
            exclude_ik14=exclude_pool_ik14,
            max_candidates=450,
        )
    cand_by_ik: Dict[str, dict] = {c["metric_ik14"]: c for c in cands}

    # Optional Stage A1b: Merge high-documentation / NP / Stage-1 FPNet external candidates
    if extra_candidates:
        for ec in extra_candidates:
            ik = str(ec.get("metric_ik14", ""))[:14]
            if not ik:
                continue
            if exclude_pool_ik14 is not None and ik in exclude_pool_ik14:
                continue
            if ik not in cand_by_ik:
                cand_by_ik[ik] = dict(ec)
            else:
                if "doc_score" in ec and float(ec["doc_score"]) > float(cand_by_ik[ik].get("doc_score", 0.0)):
                    cand_by_ik[ik]["doc_score"] = float(ec["doc_score"])
                if "np_bio_bonus" in ec and float(ec["np_bio_bonus"]) > float(cand_by_ik[ik].get("np_bio_bonus", 0.0)):
                    cand_by_ik[ik]["np_bio_bonus"] = float(ec["np_bio_bonus"])
                if "fpnet_z" in ec and abs(float(ec["fpnet_z"])) > abs(float(cand_by_ik[ik].get("fpnet_z", 0.0))):
                    cand_by_ik[ik]["fpnet_z"] = float(ec["fpnet_z"])
                    cand_by_ik[ik]["has_fpnet"] = bool(ec.get("has_fpnet", True))
                    if "fp_cos" in ec:
                        cand_by_ik[ik]["fp_cos"] = float(ec["fp_cos"])
                        cand_by_ik[ik]["fp_tan"] = float(ec.get("fp_tan", 0.0))
                        cand_by_ik[ik]["fz_gap"] = float(ec.get("fz_gap", 0.0))
                        cand_by_ik[ik]["fz_grp_ent"] = float(ec.get("fz_grp_ent", 0.0))
                if "dreams_z" in ec and bool(ec.get("has_dreams", False)):
                    cand_by_ik[ik]["dreams_z"] = float(ec["dreams_z"])
                    cand_by_ik[ik]["has_dreams"] = True
                if "el_z_het" in ec and bool(ec.get("has_el_z", False)):
                    cand_by_ik[ik]["el_z_het"] = float(ec["el_z_het"])
                    cand_by_ik[ik]["has_el_z"] = True
                if ec.get("formula") and not cand_by_ik[ik].get("formula"):
                    cand_by_ik[ik]["formula"] = str(ec["formula"])
                if bool(ec.get("from_vt0", False)):
                    cand_by_ik[ik]["from_vt0"] = True
                if ec.get("vt_parent_ik14") and not cand_by_ik[ik].get("vt_parent_ik14"):
                    cand_by_ik[ik]["vt_parent_ik14"] = str(ec["vt_parent_ik14"])
                if bool(ec.get("has_v4b", False)):
                    cand_by_ik[ik]["has_v4b"] = True
                    cand_by_ik[ik]["v4b_raw"] = float(ec.get("v4b_raw", 0.0))
                    cand_by_ik[ik]["v4b_z"] = float(ec.get("v4b_z", 0.0))
                    cand_by_ik[ik]["v4b_rank"] = int(ec.get("v4b_rank", 999))
                    if bool(ec.get("is_v4b_gen", False)):
                        cand_by_ik[ik]["is_v4b_gen"] = True

    # Stage A2: Multi-spectrum exact & analog spectral search
    exact_scores: Dict[str, Tuple[float, int, str]] = {}
    all_analog_hits: Dict[str, float] = {}
    best_rep_spec = max(query.spectra, key=lambda s: len(s["mzs"])) if query.spectra else None

    if spec_index is not None:
        for sp in query.spectra:
            if len(sp["mzs"]) == 0:
                continue
            ex_hits, an_hits = spec_index.search_exact_and_analog(
                sp["mzs"],
                sp["ints"],
                sp["precursor_mz"],
                sp["adduct"],
                exact_ppm=w.exact_ppm_tol,
                exclude_ik14=exclude_spec_ik14,
            )
            for ik, (cos, nm, smi) in ex_hits.items():
                prev = exact_scores.get(ik)
                if prev is None or cos > prev[0]:
                    exact_scores[ik] = (cos, nm, smi)
                if ik not in cand_by_ik and (exclude_pool_ik14 is None or ik not in exclude_pool_ik14):
                    pool_info = cand_pool.lookup_by_ik14(ik)
                    if pool_info is not None:
                        c_mass = pool_info["exact_mass"]
                        ppm_err = (query.consensus_neutral_mass - c_mass) / max(c_mass, 1.0) * 1e6
                        cand_by_ik[ik] = {**pool_info, "ppm_err": float(ppm_err)}
                    else:
                        mol = Chem.MolFromSmiles(smi)
                        c_mass = float(rdMolDescriptors.CalcExactMolWt(mol)) if mol is not None else query.consensus_neutral_mass
                        ppm_err = (query.consensus_neutral_mass - c_mass) / max(c_mass, 1.0) * 1e6
                        cand_by_ik[ik] = {
                            "pool_idx": -1,
                            "metric_ik14": ik,
                            "smiles": smi,
                            "exact_mass": c_mass,
                            "formula": "",
                            "ppm_err": float(ppm_err),
                            "np_prior_prob": 0.5,
                            "lib_count": 1,
                            "n_spectra": 1,
                            "is_enveda180_only": False,
                        }
            for smi, sim, _ in an_hits:
                if sim > all_analog_hits.get(smi, 0.0):
                    all_analog_hits[smi] = sim

    # Stage B: Base multi-evidence scoring (inject & gap-fill ALL Stage-1 PubChem/FPNet signals BEFORE Top-K cuts!)
    has_fpnet_channel = bool(ik14_signals) or any("fpnet_z" in c for c in cand_by_ik.values()) or (fpnet_retriever is not None)
    bio_from_ret = getattr(fpnet_retriever, "last_ik14_bio", None) if fpnet_retriever is not None else None
    for ik, c in cand_by_ik.items():
        if ik14_signals is not None:
            sig_pair = ik14_signals.get(ik)
            if sig_pair is not None:
                fp_z_v, doc_s_v = sig_pair
                if fp_z_v is not None and np.isfinite(float(fp_z_v)):
                    c["fpnet_z"] = float(fp_z_v)
                    c["has_fpnet"] = True
                if float(doc_s_v) > float(c.get("doc_score", 0.0)):
                    c["doc_score"] = float(doc_s_v)
        if pop_prior is not None:
            ps = float(pop_prior.get(ik, 0.0))
            if ps > float(c.get("doc_score", 0.0)):
                c["doc_score"] = ps
        bio_v = float(c.get("np_bio_bonus", 0.0))
        if bio_from_ret is not None and float(bio_from_ret.get(ik, 0.0)) > bio_v:
            bio_v = float(bio_from_ret[ik])
        if np_bio_map is not None and float(np_bio_map.get(ik, 0.0)) > bio_v:
            bio_v = float(np_bio_map[ik])
        if bio_v <= 0.0 and float(c.get("np_prior_prob", 0.0)) >= 0.90:
            bio_v = 1.0
        c["np_bio_bonus"] = bio_v
        if ik14_el is not None and not bool(c.get("has_el_z", False)) and ik in ik14_el:
            c["el_z_het"] = float(ik14_el[ik])
            c["has_el_z"] = True
        if v4b_by_ik is not None:
            vr = v4b_by_ik.get(ik)
            if vr is not None:
                c["v4b_raw"] = float(vr["v4b_raw"])
                c["v4b_z"] = float(vr["v4b_z"])
                c["v4b_rank"] = int(vr["v4b_rank"])
                c["is_v4b_gen"] = bool(vr.get("is_v4b_gen", False))
                c["has_v4b"] = True

    # CRITICAL FIX: Gap-fill non-PubChem-base candidates (COCONUT/LOTUS/NPAtlas/delta/growth) BEFORE Stage-B cuts!
    if fpnet_retriever is not None and cand_by_ik:
        q_dreams = getattr(fpnet_retriever, "last_dreams_logits_map", {}).get(query.molecule_id)
        fpnet_retriever.enrich_candidates_on_the_fly(list(cand_by_ik.values()), query_logits, query_el, query_dreams_logits=q_dreams)

    # Precompute top-2 exact scores across candidates to detect ambiguous positional-isomer ties!
    all_ex_vals = sorted((float(exact_scores.get(ik, (0.0, 0, ""))[0]) for ik in cand_by_ik), reverse=True)
    max_ex_cos = all_ex_vals[0] if len(all_ex_vals) > 0 else 0.0
    second_ex_cos = all_ex_vals[1] if len(all_ex_vals) > 1 else 0.0
    ambig_exact = (max_ex_cos >= 0.72) and ((max_ex_cos - second_ex_cos) < 0.06)

    scored_rows: List[dict] = []
    for ik, c in cand_by_ik.items():
        ex_cos, ex_match, _ = exact_scores.get(ik, (0.0, 0, ""))
        ppm_pen = compute_timstof_mass_penalty(c["ppm_err"], w.timstof_ppm_center, w.timstof_ppm_free)
        # In Class 2 simulation, optionally zero out spectral-library support on all candidates to prevent metadata leak
        lib_cnt = 0 if mask_self_lib_support else c["lib_count"]
        lib_sup = float(np.log1p(lib_cnt))
        e180_flag = 1.0 if c["is_enveda180_only"] else 0.0

        fp_z_init = float(c.get("fpnet_z", 0.0))
        el_z_init = float(c.get("el_z_het", 0.0))
        doc_s_init = float(c.get("doc_score", 0.0))
        bio_init = float(c.get("np_bio_bonus", 0.0))
        if has_fpnet_channel:
            # v18 exact nudge: keep matching isomer group strictly ABOVE exact_cos=0 outsiders
            # (gentle 0.70x on ties so v4b/ICEBERG/GLACIER break ties inside the group without losing to 0.000 outsiders!)
            if ex_cos >= 0.92 and ex_match >= 9:
                ex_bonus = 1.15 + 2.5 * max(0.0, ex_cos - 0.92)
            elif ex_cos >= 0.85 and ex_match >= 8:
                ex_bonus = 0.55 + 8.5 * max(0.0, ex_cos - 0.85)
            elif ex_cos >= 0.80 and ex_match >= 7:
                ex_bonus = 0.55 * max(0.0, ex_cos - 0.80) / 0.05
            else:
                ex_bonus = 0.0
            if ambig_exact and ex_bonus > 0.0:
                ex_bonus *= 0.70
            base_score = (
                2.20 * fp_z_init
                + 1.15 * float(c.get("dreams_z", 0.0))
                + 0.65 * el_z_init
                + 0.30 * min(max(doc_s_init, 0.0), 16.0)
                + 0.55 * bio_init
                + ex_bonus
                - 0.14 * ppm_pen
            )
        else:
            leader_bonus = w.w_exact_leader_bonus * max(0.0, ex_cos - 0.65) if ex_match >= 6 else 0.0
            base_score = (
                w.w_exact_cos * ex_cos
                + leader_bonus
                + w.w_matched_peaks * min(ex_match, 20)
                - w.w_mass_ppm * ppm_pen
                + w.w_np_prior * c["np_prior_prob"]
                - w.w_e180_penalty * e180_flag
                + w.w_lib_support * lib_sup
                + 1.20 * fp_z_init
                + 0.20 * el_z_init
                + 0.16 * min(max(doc_s_init, 0.0), 14.0)
                + 0.80 * bio_init
            )
        scored_rows.append(
            {
                "molecule_id": query.molecule_id,
                "metric_ik14": ik,
                "smiles": c["smiles"],
                "formula": str(c.get("formula", "") or ""),
                "exact_cos": float(ex_cos),
                "exact_match": int(ex_match),
                "ppm_err": float(c["ppm_err"]),
                "ppm_pen": float(ppm_pen),
                "np_prior_prob": float(c["np_prior_prob"]),
                "is_enveda180_only": e180_flag,
                "lib_support": lib_sup,
                "multispec_raw": 0.0,
                "multispec_z": 0.0,
                "graph_ms_raw": 0.0,
                "graph_ms_z": 0.0,
                "graph_ms_scored": False,
                "forward_cos": 0.0,
                "forward_cos_z": 0.0,
                "forward_top10": 0.0,
                "forward_top10_z": 0.0,
                "forward_scored": False,
                "graph_fwd_cos": 0.0,
                "graph_fwd_cos_z": 0.0,
                "graph_fwd_top10": 0.0,
                "graph_fwd_top10_z": 0.0,
                "graph_fwd_scored": False,
                "phys_cov_int": 0.0,
                "phys_top10": 0.0,
                "phys_nl": 0.0,
                "phys_unexp_major": 0.0,
                "phys_scored": False,
                "base_score": float(base_score),
                "final_score": float(base_score),
                "doc_score": float(doc_s_init),
                "np_bio_bonus": float(bio_init),
                "fpnet_z": float(fp_z_init),
                "has_fpnet": bool(c.get("has_fpnet", False) or ("fpnet_z" in c and abs(fp_z_init) > 1e-6)),
                "fp_cos": float(c.get("fp_cos", 0.0)),
                "fp_tan": float(c.get("fp_tan", 0.0)),
                "fz_gap": float(c.get("fz_gap", 0.0)),
                "fz_grp_ent": float(c.get("fz_grp_ent", 0.0)),
                "dreams_z": float(c.get("dreams_z", 0.0)),
                "has_dreams": bool(c.get("has_dreams", False)),
                "el_z_het": float(el_z_init),
                "has_el_z": bool(c.get("has_el_z", False)),
                "aprior_llr": 0.0,
                "analog_prop": 0.0,
                "has_v4b": bool(c.get("has_v4b", False)),
                "v4b_raw": float(c.get("v4b_raw", 0.0)),
                "v4b_z": float(c.get("v4b_z", 0.0)),
                "v4b_rank": int(c.get("v4b_rank", 999)),
                "is_v4b_gen": bool(c.get("is_v4b_gen", False)),
                "from_vt0": bool(c.get("from_vt0", False)),
                "vt_parent_ik14": str(c.get("vt_parent_ik14", "") or ""),
                "source": str(c.get("source", "primary")),
            }
        )

    scored_rows.sort(key=lambda r: r["base_score"], reverse=True)

    # Optional Stage B1b: Clean-Room Analog Tanimoto Propagation from train + GNPS + MassBank analogs
    if all_analog_hits and scored_rows:
        ap_vals = _compute_analog_tanimoto_prop([r["smiles"] for r in scored_rows], all_analog_hits)
        ap_max_v = float(np.max(ap_vals)) if len(ap_vals) > 0 else 0.0
        for r, ap_v in zip(scored_rows, ap_vals):
            r["analog_prop"] = float(ap_v)
        if ap_max_v >= 0.12 and float(np.std(ap_vals)) > 1e-5:
            ap_z = np.clip((ap_vals - float(np.mean(ap_vals))) / (float(np.std(ap_vals)) + 1e-6), -3.0, 8.0)
            for r, az in zip(scored_rows, ap_z):
                r["base_score"] += 1.05 * float(az)
                r["final_score"] = r["base_score"]
            scored_rows.sort(key=lambda r: r["base_score"], reverse=True)

    # CRITICAL v16 FIX: When Stage-1 FPNet/DreaMS is active, keep Pass-1 coarse weights on near-random
    # random-batch contrastive models (MultiSpec/GraphMultiSpec) tiny (0.15 vs 1.80) so they NEVER evict
    # true isomers before Top-150 / Top-60 ICEBERG+GLACIER+FRNet!
    eff_w_ms_p1 = 0.15 if has_fpnet_channel else w.w_multispec_neural
    eff_w_fw_cos_p1 = 0.45 if has_fpnet_channel else w.w_forward_cos
    eff_w_fw_t10_p1 = 0.15 if has_fpnet_channel else w.w_forward_top10
    eff_w_gfw_cos_p1 = 0.25 if has_fpnet_channel else w.w_forward_cos
    eff_w_gfw_t10_p1 = 0.10 if has_fpnet_channel else w.w_forward_top10

    # Optional Stage B2: Multi-Spec Contrastive Neural Scorer on all retrieved candidates (clipped z-score)
    if multispec_adapter is not None and scored_rows:
        smis = [r["smiles"] for r in scored_rows]
        ms_raw = multispec_adapter.score_candidates(query, smis)
        ms_z = np.clip((ms_raw - float(np.mean(ms_raw))) / (float(np.std(ms_raw)) + 1e-6), -3.0, 10.0)
        for r, raw_v, z_v in zip(scored_rows, ms_raw, ms_z):
            r["multispec_raw"] = float(raw_v)
            r["multispec_z"] = float(z_v)
            r["base_score"] += eff_w_ms_p1 * float(z_v)
            r["final_score"] = r["base_score"]
        scored_rows.sort(key=lambda r: r["base_score"], reverse=True)

    # Optional Stage B2b: 2D Molecular Graph Multi-Spectrum Contrastive Scorer (orthogonal to Morgan-MultiSpec)
    if graph_multispec_adapter is not None and scored_rows:
        gms_cut = min(max(w.forward_top_k, 120), len(scored_rows))
        gms_head = scored_rows[:gms_cut]
        gms_tail = scored_rows[gms_cut:]
        gms_raw = graph_multispec_adapter.score_candidates(query, [r["smiles"] for r in gms_head])
        gms_z = np.clip((gms_raw - float(np.mean(gms_raw))) / (float(np.std(gms_raw)) + 1e-6), -3.0, 10.0)
        for r, raw_v, z_v in zip(gms_head, gms_raw, gms_z):
            r["graph_ms_raw"] = float(raw_v)
            r["graph_ms_z"] = float(z_v)
            r["graph_ms_scored"] = True
            r["base_score"] += eff_w_ms_p1 * float(z_v)
            r["final_score"] = r["base_score"]
        gms_head.sort(key=lambda r: r["base_score"], reverse=True)
        scored_rows = gms_head + gms_tail

    # Optional Stage C0: Conditional Forward MS/MS Verifier on Top-K isomers (strictly inside head)
    if forward_adapter is not None and scored_rows:
        f_cut = min(w.forward_top_k, len(scored_rows))
        f_head = scored_rows[:f_cut]
        f_tail = scored_rows[f_cut:]
        f_cos, f_top10 = forward_adapter.score_candidates(query, [r["smiles"] for r in f_head])
        fc_z = np.clip((f_cos - float(np.mean(f_cos))) / (float(np.std(f_cos)) + 1e-6), -3.0, 10.0)
        ft_z = np.clip((f_top10 - float(np.mean(f_top10))) / (float(np.std(f_top10)) + 1e-6), -3.0, 10.0)
        for r, c_v, t_v, cz, tz in zip(f_head, f_cos, f_top10, fc_z, ft_z):
            r["forward_cos"] = float(c_v)
            r["forward_cos_z"] = float(cz)
            r["forward_top10"] = float(t_v)
            r["forward_top10_z"] = float(tz)
            r["forward_scored"] = True
            r["base_score"] += eff_w_fw_cos_p1 * float(cz) + eff_w_fw_t10_p1 * float(tz)
            r["final_score"] = r["base_score"]
        f_head.sort(key=lambda r: r["base_score"], reverse=True)
        scored_rows = f_head + f_tail

    # Optional Stage C0b: 2D Molecular Graph GINE-MPNN Forward MS/MS Verifier on Top-K isomers
    if graph_forward_adapter is not None and scored_rows:
        g_cut = min(w.forward_top_k, len(scored_rows))
        g_head = scored_rows[:g_cut]
        g_tail = scored_rows[g_cut:]
        g_cos, g_top10 = graph_forward_adapter.score_candidates(query, [r["smiles"] for r in g_head])
        gc_z = np.clip((g_cos - float(np.mean(g_cos))) / (float(np.std(g_cos)) + 1e-6), -3.0, 10.0)
        gt_z = np.clip((g_top10 - float(np.mean(g_top10))) / (float(np.std(g_top10)) + 1e-6), -3.0, 10.0)
        for r, c_v, t_v, cz, tz in zip(g_head, g_cos, g_top10, gc_z, gt_z):
            r["graph_fwd_cos"] = float(c_v)
            r["graph_fwd_cos_z"] = float(cz)
            r["graph_fwd_top10"] = float(t_v)
            r["graph_fwd_top10_z"] = float(tz)
            r["graph_fwd_scored"] = True
            r["base_score"] += eff_w_gfw_cos_p1 * float(cz) + eff_w_gfw_t10_p1 * float(tz)
            r["final_score"] = r["base_score"]
        g_head.sort(key=lambda r: r["base_score"], reverse=True)
        scored_rows = g_head + g_tail

    # Stage C: Physical fragmentation reranking strictly inside top-K (fixes EGM P1-6 cliff)
    if w.enable_physics and best_rep_spec is not None and len(best_rep_spec["mzs"]) > 0 and scored_rows:
        eval_specs = [best_rep_spec]
        rep_pol = best_rep_spec["ion_mode"].strip().lower()[:3]
        for sp in query.spectra:
            if sp is not best_rep_spec and sp["ion_mode"].strip().lower()[:3] != rep_pol and len(sp["mzs"]) >= 3:
                eval_specs.append(sp)
                break

        k_cut = min(w.physics_top_k, len(scored_rows))
        head = scored_rows[:k_cut]
        tail = scored_rows[k_cut:]

        for row in head:
            p_feats = np.zeros(8, dtype=np.float32)
            for sp in eval_specs:
                p_feats += compute_isomer_physics_features(
                    row["smiles"],
                    sp["raw_mzs"],
                    sp["raw_ints"],
                    sp["precursor_mz"],
                    sp["ion_mode"],
                    adduct=sp["adduct"],
                )
            p_feats /= len(eval_specs)
            row["phys_cov_int"] = float(p_feats[4])
            row["phys_top10"] = float(p_feats[2])
            row["phys_nl"] = float(p_feats[6])
            row["phys_unexp_major"] = float(p_feats[5])
            row["phys_scored"] = True
            row["final_score"] = (
                row["base_score"]
                + w.w_phys_cov * row["phys_cov_int"]
                + w.w_phys_top10 * row["phys_top10"]
                + w.w_phys_nl * row["phys_nl"]
                - w.w_unexp_major_pen * row["phys_unexp_major"]
            )

        head.sort(key=lambda r: r["final_score"], reverse=True)
        scored_rows = head + tail

    primary_pairs = [(r["smiles"], r["final_score"]) for r in scored_rows[: max(top_k_submit * 2, 50)]]
    existing_iks = {r["metric_ik14"] for r in scored_rows[: max(top_k_submit * 2, 50)]}

    # Stage D: Controlled Biosynthetic Class 3 proposal & conservative merge
    if w.enable_class3 and class3_gate is not None and all_analog_hits and best_rep_spec is not None:
        sorted_analogs = sorted(all_analog_hits.items(), key=lambda x: x[1], reverse=True)
        c3_cands = class3_gate.propose_for_molecule(
            target_neutral_mass=query.consensus_neutral_mass,
            analog_hits=sorted_analogs,
            rep_peak_mzs=best_rep_spec["raw_mzs"],
            rep_peak_rel_ints=best_rep_spec["raw_ints"],
            rep_precursor_mz=best_rep_spec["precursor_mz"],
            existing_ik14s=existing_iks,
        )
        c3_scored: List[Tuple[str, float]] = []
        c3_ms_scores = (
            multispec_adapter.score_candidates(query, [c.smiles for c in c3_cands])
            if (multispec_adapter is not None and c3_cands)
            else None
        )
        for idx_c3, c3 in enumerate(c3_cands):
            p_feats = compute_isomer_physics_features(
                c3.smiles,
                best_rep_spec["raw_mzs"],
                best_rep_spec["raw_ints"],
                best_rep_spec["precursor_mz"],
                best_rep_spec["ion_mode"],
                adduct=best_rep_spec["adduct"],
            )
            ms_bonus = float(c3_ms_scores[idx_c3]) * 1.0 if c3_ms_scores is not None else 0.0
            sc = (
                1.5 * c3.score
                + ms_bonus
                + w.w_phys_cov * float(p_feats[4])
                + w.w_phys_top10 * float(p_feats[2])
                + w.w_phys_nl * float(p_feats[6])
                - w.w_unexp_major_pen * float(p_feats[5])
            )
            c3_scored.append((c3.smiles, float(sc)))
        merged_pairs = class3_gate.merge_into_ranking(primary_pairs, c3_scored, top_k=top_k_submit * 2)
    else:
        merged_pairs = primary_pairs

    # Stage E: Official RDKit 2026.03.3 tautomer-canonical InChIKey14 deduplication
    dedup = deduplicate_ranked_smiles([s for s, _ in merged_pairs], max_rank=top_k_submit)
    if not dedup:
        dedup = ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"]
    return dedup, scored_rows[: max(return_top_k, top_k_submit)]


def run_batch_inference(
    test_df: pd.DataFrame,
    cand_pool: MassIndexedCandidatePool,
    spec_index: Optional[FastSpectralLibraryIndex] = None,
    weights: Optional[PipelineWeights] = None,
    class3_gate: Optional[Class3BiosynthGate] = None,
    time_budget_sec: Optional[float] = None,
) -> pd.DataFrame:
    """Generate Kaggle-ready submission DataFrame with strict time-budget fallback protection."""
    t0 = time.time()
    conv = AdductConverter()
    queries = build_molecule_queries(test_df, conv)

    rows = []
    for q in queries:
        if time_budget_sec is not None and (time.time() - t0) >= time_budget_sec:
            fast_cands = cand_pool.query_mass_window(q.consensus_neutral_mass, ppm_tol=12.0, max_candidates=40)
            fast_cands.sort(key=lambda c: -c["np_prior_prob"] + 0.1 * abs(c["ppm_err"]))
            preds = deduplicate_ranked_smiles([c["smiles"] for c in fast_cands], max_rank=25)
            if not preds:
                preds = ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"]
        else:
            preds, _ = rank_single_molecule(
                q,
                cand_pool=cand_pool,
                spec_index=spec_index,
                weights=weights,
                class3_gate=class3_gate,
            )
        rows.append({"molecule_id": q.molecule_id, "smiles": ";".join(preds)})

    return pd.DataFrame(rows)
