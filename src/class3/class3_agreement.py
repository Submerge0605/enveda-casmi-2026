"""Clean-Room MIT Class-3 Independent-Agreement & Parent-Spectrum Evidence Module (v18).

Targets the ~52% Class-3 (novel natural products absent from PubChem) core of hidden test:
1. Parent-Spectrum Evidence (`vt_parent_sim`): Compares query MS/MS spectra against library
   reference spectra of each VT0 candidate's biosynthetic parent structure (`vt_pid.npy`) using
   mass-shifted hybrid Modified Cosine + Spectral Entropy similarity (`allow_shift=True`).
2. VT0 x v4b_gen Independent Agreement: Rewards novel structures independently discovered by
   BOTH the 47.7M 1-step Virtual NP Tier (`VT0+VTLP`) AND the analog-driven 2-step generator
   (`v4b_gen_class3`), strictly gated to non-exact-match queries (`max_exact_cos < 0.80`).
3. Confident Class-3 Pre-IG Promotion (`AN2`-style): Guarantees confident novel proposals enter
   Top-60 before ICEBERG 2.1 + GLACIER so physical fragment simulators evaluate them head-to-head
   against known isomers.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

from src.data.candidate_pool import FastSpectralLibraryIndex, MoleculeQuery
from src.data.spectrum_utils import fast_modified_cosine, fast_spectral_entropy_similarity

# v20 Clean-Room Medicinal-Chemistry Stability Filter for generated Class-3 structures
# Calibrated on 5,000 real train NPs: 0.04% FP (2/5,000) while flagging 323 artifacts in v18b & 996 in v19b!
_UNSTABLE_CLASS3_SMARTS = (
    "[C;r3]=[C;r3]",  # strained cyclopropenes
    "[#7;!$([N+](=O)[O-]);!$(N=*);!$(NC=O);!$(NS=O)]-[CX4;!$(C(=O))]-[OX2H]",  # unstable hemiaminals
    "[CX4]([OX2H])[OX2H]",  # unstable gem-diols
    "[C]=[C]=[C]",  # strained allenes
    "[NX3;!R;!$(NC=O);!$(NS=O);!$(Nc)]-[CX3;!R]=[CX3;!R]",  # unstable acyclic enamines
)
_UNSTABLE_CLASS3_PATS = tuple(p for p in (Chem.MolFromSmarts(s) for s in _UNSTABLE_CLASS3_SMARTS) if p is not None)


def is_chemically_unstable_class3(smiles: str) -> bool:
    """Return True if a de-novo/mutated Class-3 SMILES contains chemically unstable artifacts."""
    mol = Chem.MolFromSmiles(str(smiles or "").strip())
    if mol is None:
        return True
    for pat in _UNSTABLE_CLASS3_PATS:
        if mol.HasSubstructMatch(pat):
            return True
    return False


def attach_vt0_parent_spectrum_evidence(
    queries: Sequence[MoleculeQuery],
    mol_candidates: Dict[str, List[dict]],
    spec_index: Optional[FastSpectralLibraryIndex],
    min_matched: int = 4,
    tol_da: float = 0.015,
) -> Dict[str, int]:
    """Score query-to-parent mass-shifted spectral similarity for VT0 candidates carrying `vt_parent_ik14`."""
    stats = {"vt_checked": 0, "vt_with_parent_spec": 0, "vt_strong_parent": 0}
    if spec_index is None or not getattr(spec_index, "by_polarity", None):
        return stats

    # Collect only the unique parent ik14s actually referenced in mol_candidates (fast O(N_vt)!)
    needed_parents = set()
    for rows in mol_candidates.values():
        for r in rows:
            pik = str(r.get("vt_parent_ik14", "") or "")
            if len(pik) == 14:
                needed_parents.add(pik)
    if not needed_parents:
        return stats

    # Index up to 3 representative spectra per (parent_ik14, pol) from spec_index.by_polarity
    parent_specs: Dict[Tuple[str, str], List[Tuple[np.ndarray, np.ndarray, float]]] = defaultdict(list)
    for pol, bucket in spec_index.by_polarity.items():
        iks = bucket["metric_ik14"]
        mzs_l = bucket["mzs"]
        ints_l = bucket["ints"]
        pmzs = bucket["precursor_mz"]
        for i, ik in enumerate(iks):
            if ik in needed_parents:
                key = (ik, pol)
                if len(parent_specs[key]) < 3:
                    parent_specs[key].append((mzs_l[i], ints_l[i], float(pmzs[i])))

    if not parent_specs:
        return stats

    q_by_mid = {q.molecule_id: q for q in queries}
    for mid, rows in mol_candidates.items():
        q = q_by_mid.get(mid)
        if q is None or not q.spectra:
            continue
        for r in rows:
            pik = str(r.get("vt_parent_ik14", "") or "")
            if len(pik) != 14:
                continue
            stats["vt_checked"] += 1
            best_sim = 0.0
            best_nm = 0
            found_any = False
            for sp in q.spectra[:8]:
                pol = "neg" if (str(sp.get("ion_mode", "")).lower().startswith("neg") or str(sp["adduct"]).endswith("-")) else "pos"
                ps_list = parent_specs.get((pik, pol))
                if not ps_list:
                    continue
                found_any = True
                qm = np.asarray(sp["mzs"], dtype=np.float64)
                qi = np.asarray(sp["ints"], dtype=np.float32)
                qp = float(sp["precursor_mz"])
                for pm, pi, pp in ps_list:
                    cos, nm = fast_modified_cosine(qm, qi, qp, pm, pi, pp, tol_da=tol_da, allow_shift=True)
                    if nm >= min_matched and cos >= 0.30:
                        ent, _ = fast_spectral_entropy_similarity(qm, qi, qp, pm, pi, pp, tol_da=tol_da, allow_shift=True)
                        hyb = 0.55 * float(cos) + 0.45 * float(ent)
                        if hyb > best_sim:
                            best_sim = hyb
                            best_nm = int(nm)
            if found_any:
                stats["vt_with_parent_spec"] += 1
            r["vt_parent_sim"] = float(best_sim)
            r["vt_parent_matched"] = int(best_nm)
            if best_sim >= 0.45 and best_nm >= min_matched:
                stats["vt_strong_parent"] += 1
    return stats


def apply_class3_vt_analog_agreement(
    mol_candidates: Dict[str, List[dict]],
    w_agree: float = 0.75,
    w_parent: float = 0.90,
    min_parent_sim: float = 0.45,
    min_parent_peaks: int = 4,
    max_exact_for_class3: float = 0.80,
) -> Tuple[Dict[str, List[dict]], Dict[str, int]]:
    """Apply bounded Class-3 independent-agreement (VT0 x v4b_gen) & parent-spectrum bonuses on non-Class-1 queries."""
    out: Dict[str, List[dict]] = {}
    stats = {"mols_eligible": 0, "agreed_hits": 0, "parent_boosted": 0}
    for mid, rows in mol_candidates.items():
        if not rows:
            out[mid] = []
            continue
        max_ex = max((float(r.get("exact_cos", 0.0)) for r in rows), default=0.0)
        if max_ex >= max_exact_for_class3:
            out[mid] = list(rows)
            continue
        stats["mols_eligible"] += 1
        new_rows: List[dict] = []
        changed = False
        for r in rows:
            d = dict(r)
            bonus = 0.0
            is_vt = (d.get("source") == "vt0_class3") or bool(d.get("from_vt0", False))
            is_v4b_gen = bool(d.get("is_v4b_gen", False))
            if is_vt and is_v4b_gen and w_agree > 0.0:
                vz = float(d.get("v4b_z", 0.0))
                sig = 1.0 / (1.0 + float(np.exp(-np.clip(vz, -4.0, 4.0))))
                bonus += float(w_agree) * (0.50 + 0.50 * sig)
                d["class3_vt_v4b_agreed"] = True
                stats["agreed_hits"] += 1
            psim = float(d.get("vt_parent_sim", 0.0))
            pnm = int(d.get("vt_parent_matched", 0))
            if psim >= min_parent_sim and pnm >= min_parent_peaks and w_parent > 0.0:
                bonus += float(w_parent) * min(max(0.0, psim - 0.35), 0.65)
                stats["parent_boosted"] += 1
            if bonus > 0.0:
                d["class3_evidence_bonus"] = float(bonus)
                d["final_score"] = float(d.get("final_score", 0.0)) + float(bonus)
                changed = True
            new_rows.append(d)
        if changed:
            new_rows.sort(key=lambda x: float(x.get("final_score", 0.0)), reverse=True)
        out[mid] = new_rows
    return out, stats


def ensure_confident_class3_in_top_k(
    mol_candidates: Dict[str, List[dict]],
    top_k: int = 60,
    max_promote_per_mol: int = 2,
    min_v4b_z: float = 0.50,
    min_parent_sim: float = 0.52,
    max_exact_for_promote: float = 0.80,
) -> Tuple[Dict[str, List[dict]], Dict[str, int]]:
    """Guarantee confident Class-3 candidates enter Top-K before ICEBERG/GLACIER (preserving top-1)."""
    out: Dict[str, List[dict]] = {}
    stats = {"promoted": 0}
    for mid, rows in mol_candidates.items():
        if len(rows) <= top_k:
            out[mid] = list(rows)
            continue
        max_ex = max((float(r.get("exact_cos", 0.0)) for r in rows[:top_k]), default=0.0)
        if max_ex >= max_exact_for_promote:
            out[mid] = list(rows)
            continue
        head = list(rows[:top_k])
        tail = list(rows[top_k:])
        promo: List[dict] = []
        rem_tail: List[dict] = []
        for r in tail:
            is_conf = (
                bool(r.get("class3_vt_v4b_agreed", False))
                or (bool(r.get("is_v4b_gen", False)) and float(r.get("v4b_z", -9.0)) >= min_v4b_z)
                or (float(r.get("vt_parent_sim", 0.0)) >= min_parent_sim and int(r.get("vt_parent_matched", 0)) >= 4)
            )
            if is_conf and len(promo) < max_promote_per_mol:
                promo.append(r)
            else:
                rem_tail.append(r)
        if promo:
            keep_head = head[: max(1, top_k - len(promo))]
            evicted = head[max(1, top_k - len(promo)) :]
            out[mid] = keep_head + promo + evicted + rem_tail
            stats["promoted"] += len(promo)
        else:
            out[mid] = list(rows)
    return out, stats
