"""Isomer-discriminating physical & mass-feasibility features.

Hardened per EGM audit (P1-9):
- Precompiles functional-group SMARTS once at module load.
- LRU-caches bond-cleavage fragment masses per SMILES across multiple spectra.
- Balances acyclic[:7] + ring[:7] bonds for 2-bond cleavages (preserves flavonoid/sugar ring opens).
- Normalizes & filters input peaks internally so thresholds are invariant to intensity scaling.
- Supports adduct-aware ion shifts ([M+H]+, [M+Na]+, [M+K]+, [M-H]-).
- Replaces dead subformula feature with heteroatom/mass-defect subformula feasibility ratio.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

PROTON_MASS = 1.007276466621
H_ATOM_MASS = 1.00782503223
NA_ION_MASS = 22.989218
K_ION_MASS = 38.963158

ISOMER_PHYSICS_FEATURE_NAMES = [
    "single_cut_peak_coverage_cnt",
    "single_cut_peak_coverage_int",
    "single_cut_top10_explained",
    "single_cut_mean_err_mda",
    "double_cut_peak_coverage_int",
    "unexplained_major_peak_ratio",
    "nl_consistency_score",
    "mass_defect_feasible_ratio",
]

# Precompiled natural-product neutral-loss functional group checks
_NL_SMARTS_CHECKS = tuple(
    (loss_da, Chem.MolFromSmarts(smarts))
    for loss_da, smarts in (
        (18.010565, "[OX2H]"),  # H2O
        (43.989829, "[CX3](=O)[OX2H1]"),  # CO2
        (42.010565, "[#6](=O)[CH3]"),  # ketene (acetyl)
        (32.026215, "[OX2][CH3]"),  # MeOH (methoxy)
        (17.026549, "[NX3;H2,H1]"),  # NH3
        (79.956815, "[SX4](=O)(=O)[OX2]"),  # SO3
        (162.052823, "O1[CH]([CH2]O)[CH](O)[CH](O)[CH]1O"),  # hexose
        (146.057909, "O1[CH]([CH3])[CH](O)[CH](O)[CH]1O"),  # deoxyhexose
        (132.042259, "O1[CH2][CH](O)[CH](O)[CH]1O"),  # pentose
        (176.032088, "O1[CH](C(=O)O)[CH](O)[CH](O)[CH]1O"),  # glucuronide
    )
)


@lru_cache(maxsize=65536)
def _cached_bond_cleavage_masses(smiles: str, max_double_cuts: int = 45) -> Tuple[np.ndarray, np.ndarray, float]:
    """Enumerate 1-bond and balanced 2-bond cleavage neutral fragment masses, plus H/C mass-defect slope."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() <= 1:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 0.0

    acyclic_bonds: List[int] = []
    ring_bonds: List[int] = []
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.SINGLE:
            if not b.IsInRing():
                acyclic_bonds.append(b.GetIdx())
            else:
                ring_bonds.append(b.GetIdx())

    single_masses: List[float] = []
    seen_1: set[float] = set()
    for bidx in acyclic_bonds:
        try:
            frag_mol = Chem.FragmentOnBonds(mol, [bidx], addDummies=False)
            for frag in Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=False):
                frag.UpdatePropertyCache(strict=False)
                m = rdMolDescriptors.CalcExactMolWt(frag)
                key = round(m, 4)
                if key not in seen_1 and m >= 25.0:
                    seen_1.add(key)
                    single_masses.append(m)
        except Exception:
            continue

    double_masses: List[float] = []
    seen_2 = set(seen_1)
    # Balance acyclic & ring bonds so ring-opening retro-Diels-Alder / glycoside cleavages are always covered
    candidate_bonds = acyclic_bonds[:7] + ring_bonds[:7]
    pair_count = 0
    for i in range(len(candidate_bonds)):
        for j in range(i + 1, len(candidate_bonds)):
            if pair_count >= max_double_cuts:
                break
            pair_count += 1
            try:
                frag_mol = Chem.FragmentOnBonds(mol, [candidate_bonds[i], candidate_bonds[j]], addDummies=False)
                for frag in Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=False):
                    frag.UpdatePropertyCache(strict=False)
                    m = rdMolDescriptors.CalcExactMolWt(frag)
                    key = round(m, 4)
                    if key not in seen_2 and m >= 35.0:
                        seen_2.add(key)
                        double_masses.append(m)
            except Exception:
                continue
        if pair_count >= max_double_cuts:
            break

    s1 = np.sort(np.array(single_masses, dtype=np.float64)) if single_masses else np.empty(0, dtype=np.float64)
    s2 = np.sort(np.array(double_masses, dtype=np.float64)) if double_masses else np.empty(0, dtype=np.float64)
    mw = float(rdMolDescriptors.CalcExactMolWt(mol))
    mass_defect_per_100 = (mw - round(mw)) / max(mw / 100.0, 1.0)
    return s1, s2, mass_defect_per_100


def _match_peaks_to_fragment_masses(
    peak_mzs: np.ndarray,
    neutral_frag_masses: np.ndarray,
    is_positive: bool,
    adduct: str = "",
    tol_da: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray]:
    n_peaks = len(peak_mzs)
    matched = np.zeros(n_peaks, dtype=bool)
    min_err = np.full(n_peaks, tol_da, dtype=np.float64)
    if n_peaks == 0 or len(neutral_frag_masses) == 0:
        return matched, min_err

    base_shift = PROTON_MASS if is_positive else -PROTON_MASS
    shifts_list = [
        base_shift - 2 * H_ATOM_MASS,
        base_shift - H_ATOM_MASS,
        base_shift,
        base_shift + H_ATOM_MASS,
        base_shift + 2 * H_ATOM_MASS,
    ]
    if "Na" in adduct:
        shifts_list.extend([NA_ION_MASS - H_ATOM_MASS, NA_ION_MASS, NA_ION_MASS + H_ATOM_MASS])
    elif "K" in adduct:
        shifts_list.extend([K_ION_MASS - H_ATOM_MASS, K_ION_MASS, K_ION_MASS + H_ATOM_MASS])

    shifts = np.asarray(shifts_list, dtype=np.float64)

    for i in range(n_peaks):
        obs = peak_mzs[i]
        best_e = tol_da + 1.0
        for sh in shifts:
            target = obs - sh
            idx = np.searchsorted(neutral_frag_masses, target)
            if idx < len(neutral_frag_masses):
                e = abs(neutral_frag_masses[idx] - target)
                if e < best_e:
                    best_e = e
            if idx > 0:
                e = abs(neutral_frag_masses[idx - 1] - target)
                if e < best_e:
                    best_e = e
        if best_e <= tol_da:
            matched[i] = True
            min_err[i] = best_e

    return matched, min_err


def _compute_nl_structural_consistency(
    mol: Chem.Mol,
    peak_mzs: np.ndarray,
    peak_rel_ints: np.ndarray,
    precursor_mz: float,
    tol_da: float = 0.015,
) -> float:
    if len(peak_mzs) == 0:
        return 0.0
    losses = precursor_mz - peak_mzs
    score = 0.0
    weight_sum = 0.0
    for loss_da, pat in _NL_SMARTS_CHECKS:
        if pat is None:
            continue
        hit_mask = np.abs(losses - loss_da) <= tol_da
        if not np.any(hit_mask):
            continue
        obs_int = float(np.max(peak_rel_ints[hit_mask]))
        if obs_int < 0.05:
            continue
        has_group = mol.HasSubstructMatch(pat)
        score += obs_int * (1.0 if has_group else -0.5)
        weight_sum += obs_int
    return float(score / max(weight_sum, 1e-6)) if weight_sum > 0 else 0.0


def compute_isomer_physics_features(
    smiles: str,
    peak_mzs: np.ndarray,
    peak_ints: np.ndarray,
    precursor_mz: float,
    ionization_mode: str = "positive",
    adduct: str = "",
    tol_da: float = 0.015,
) -> np.ndarray:
    """Compute 8 physical fragmentation & mass-feasibility features for a (candidate, spectrum) pair."""
    out = np.zeros(len(ISOMER_PHYSICS_FEATURE_NAMES), dtype=np.float32)
    if len(peak_mzs) == 0:
        return out
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return out

    # Normalize & filter sub-precursor fragment peaks internally
    valid = (
        np.isfinite(peak_mzs)
        & np.isfinite(peak_ints)
        & (peak_mzs >= 25.0)
        & (peak_mzs < precursor_mz - 0.5)
        & (peak_ints > 0.0)
    )
    if not np.any(valid):
        return out
    f_mzs = peak_mzs[valid]
    f_ints = peak_ints[valid]
    mx = float(np.max(f_ints))
    if mx <= 0.0:
        return out
    f_ints = f_ints / mx
    keep = f_ints >= 0.01
    f_mzs = f_mzs[keep]
    f_ints = f_ints[keep]
    if len(f_mzs) == 0:
        return out

    is_pos = not ionization_mode.strip().lower().startswith("neg")
    s1, s2, cand_md_per_100 = _cached_bond_cleavage_masses(smiles)

    m1, e1 = _match_peaks_to_fragment_masses(f_mzs, s1, is_pos, adduct=adduct, tol_da=tol_da)
    m2, _ = _match_peaks_to_fragment_masses(f_mzs, s2, is_pos, adduct=adduct, tol_da=tol_da)
    m_any = m1 | m2

    total_int = float(np.sum(f_ints)) + 1e-8
    cnt_cov_1 = float(np.mean(m1))
    int_cov_1 = float(np.sum(f_ints[m1]) / total_int)
    int_cov_any = float(np.sum(f_ints[m_any]) / total_int)

    top_k = min(10, len(f_ints))
    top_idx = np.argsort(f_ints)[-top_k:]
    top10_exp = float(np.mean(m_any[top_idx]))
    mean_err_mda = float(np.mean(e1[m1]) * 1000.0) if np.any(m1) else tol_da * 1000.0

    major_mask = f_ints >= 0.15
    unexplained_major = float(np.mean(~m_any[major_mask])) if np.any(major_mask) else 0.0
    nl_cons = _compute_nl_structural_consistency(mol, f_mzs, f_ints, precursor_mz, tol_da=tol_da)

    # Mass-defect consistency between observed fragment ions and candidate's elemental composition
    frag_md_per_100 = (f_mzs - np.round(f_mzs)) / np.maximum(f_mzs / 100.0, 1.0)
    md_consistent = np.abs(frag_md_per_100 - cand_md_per_100) <= 0.12
    md_feasible_ratio = float(np.sum(f_ints[md_consistent]) / total_int)

    out[0] = cnt_cov_1
    out[1] = int_cov_1
    out[2] = top10_exp
    out[3] = mean_err_mda
    out[4] = int_cov_any
    out[5] = unexplained_major
    out[6] = nl_cons
    out[7] = md_feasible_ratio
    return out
