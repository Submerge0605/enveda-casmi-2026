"""Controlled Class 3 gating & candidate injection for novel biosynthetic natural products.

Hardened per EGM audit (P0-6):
- Deduplicates strictly via official `canonicalize_smiles_to_ik14` rather than raw SMILES strings.
- Protects top primary slots (`protect_top_k`) unless primary shortlist is empty or low-confidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.class3.biosynth_enum import BIOSYNTH_TRANSFORMS, BiosyntheticEnumerator
from src.cv.canonicalize import canonicalize_smiles_to_ik14


@dataclass
class Class3Candidate:
    smiles: str
    metric_ik14: str
    parent_smiles: str
    transform_name: str
    analog_sim: float
    prior_weight: float
    nl_confirmed: bool
    score: float = 0.0


class Class3BiosynthGate:
    """Generates and conservatively merges Class 3 biosynthetic derivatives into a molecule's shortlist."""

    def __init__(
        self,
        max_insert_per_mol: int = 1,
        min_analog_sim: float = 0.55,
        rank1_protect_margin: float = 0.4,
        protect_top_k: int = 2,
        nl_confirm_bonus: float = 0.15,
        tol_ppm: float = 10.0,
    ) -> None:
        self.enumerator = BiosyntheticEnumerator()
        self._transform_map = {t.name: t for t in BIOSYNTH_TRANSFORMS}
        self.max_insert_per_mol = max_insert_per_mol
        self.min_analog_sim = min_analog_sim
        self.rank1_protect_margin = rank1_protect_margin
        self.protect_top_k = protect_top_k
        self.nl_confirm_bonus = nl_confirm_bonus
        self.tol_ppm = tol_ppm

    def _has_neutral_loss(
        self,
        peak_mzs: np.ndarray,
        peak_ints: np.ndarray,
        precursor_mz: float,
        expected_nl: Optional[float],
        tol_da: float = 0.015,
    ) -> bool:
        if expected_nl is None or len(peak_mzs) == 0:
            return False
        mx = float(np.max(peak_ints)) if len(peak_ints) > 0 else 0.0
        if mx <= 0.0:
            return False
        rel = peak_ints / mx
        losses = precursor_mz - peak_mzs
        hits = np.abs(losses - expected_nl) <= tol_da
        return bool(np.any(hits) and float(np.max(rel[hits])) >= 0.04)

    def propose_for_molecule(
        self,
        target_neutral_mass: float,
        analog_hits: Sequence[Tuple[str, float]],
        rep_peak_mzs: np.ndarray,
        rep_peak_rel_ints: np.ndarray,
        rep_precursor_mz: float,
        existing_ik14s: Optional[set] = None,
        max_parents: int = 8,
    ) -> List[Class3Candidate]:
        """Generate mass-matched biosynthetic derivatives from top analog-network neighbors."""
        existing = existing_ik14s or set()
        best_by_ik: Dict[str, Class3Candidate] = {}

        for parent_smi, sim in analog_hits[:max_parents]:
            if sim < self.min_analog_sim:
                continue
            derivs = self.enumerator.enumerate_derivatives(
                parent_smiles=parent_smi,
                target_neutral_mass=target_neutral_mass,
                tol_ppm=self.tol_ppm,
            )
            for smi, tname, pweight in derivs:
                ik = canonicalize_smiles_to_ik14(smi)
                if ik is None or ik in existing:
                    continue
                t = self._transform_map.get(tname)
                nl_ok = self._has_neutral_loss(
                    rep_peak_mzs,
                    rep_peak_rel_ints,
                    rep_precursor_mz,
                    t.characteristic_nl if t else None,
                )
                base_score = sim * pweight + (self.nl_confirm_bonus if nl_ok else 0.0)
                prev = best_by_ik.get(ik)
                if prev is None or base_score > prev.score:
                    best_by_ik[ik] = Class3Candidate(
                        smiles=smi,
                        metric_ik14=ik,
                        parent_smiles=parent_smi,
                        transform_name=tname,
                        analog_sim=sim,
                        prior_weight=pweight,
                        nl_confirmed=nl_ok,
                        score=base_score,
                    )

        ranked = sorted(best_by_ik.values(), key=lambda c: c.score, reverse=True)
        return ranked[: self.max_insert_per_mol * 5]

    def merge_into_ranking(
        self,
        primary_ranked: Sequence[Tuple[str, float]],
        c3_scored: Sequence[Tuple[str, float]],
        top_k: int = 25,
    ) -> List[Tuple[str, float]]:
        """Conservatively merge rescored Class 3 candidates into primary shortlist."""
        if not c3_scored:
            return list(primary_ranked)[:top_k]
        if not primary_ranked:
            return list(c3_scored)[:top_k]

        p_list = list(primary_ranked)
        existing_iks = {canonicalize_smiles_to_ik14(s) for s, _ in p_list}
        inserts = []
        seen_c3 = set()
        for s, sc in c3_scored:
            ik = canonicalize_smiles_to_ik14(s)
            if ik is None or ik in existing_iks or ik in seen_c3:
                continue
            seen_c3.add(ik)
            inserts.append((s, sc))
            if len(inserts) >= self.max_insert_per_mol:
                break
        if not inserts:
            return p_list[:top_k]

        # Protect top primary ranks unless Rank-1 lead is razor thin
        protect_n = self.protect_top_k
        if len(p_list) >= 2 and (p_list[0][1] - p_list[1][1]) >= self.rank1_protect_margin:
            protect_n = max(1, protect_n)
        else:
            protect_n = 1

        locked = p_list[:protect_n]
        rest = sorted(p_list[protect_n:] + inserts, key=lambda x: x[1], reverse=True)
        return (locked + rest)[:top_k]
