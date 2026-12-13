"""Exact RDKit 2026.03.3 tautomer canonicalization & InChIKey14 alignment with official CASMI metric.

Mirrors `https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank` verbatim:
1. Parse SMILES -> Chem.MolFromSmiles
2. Chem.RemoveStereochemistry(mol) BEFORE TautomerEnumerator().Canonicalize(mol)
3. Chem.MolToInchiKey(canonical_mol)[:14] (explicitly guarding empty string "")
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

EXPECTED_RDKIT_VERSION = "2026.03.3"
if rdkit.__version__ != EXPECTED_RDKIT_VERSION:
    warnings.warn(
        f"RDKit version mismatch: expected={EXPECTED_RDKIT_VERSION}, got={rdkit.__version__}",
        UserWarning,
    )

_tautomer_canonicalizer = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=500_000)
def canonicalize_smiles_pair(smiles: str) -> Tuple[Optional[str], Optional[str]]:
    """Run TautomerEnumerator once to return (metric_ik14, canonical_2d_smiles).

    Guards against RDKit returning empty string "" on failed InChIKey conversion (EGM P1-3).
    """
    if not isinstance(smiles, str) or not smiles:
        return None, None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None
        Chem.RemoveStereochemistry(mol)
        canonical_mol = _tautomer_canonicalizer.Canonicalize(mol)
        inchikey = Chem.MolToInchiKey(canonical_mol)
        if not inchikey or len(inchikey) < 14:
            return None, None
        csmi = Chem.MolToSmiles(canonical_mol, isomericSmiles=False, canonical=True)
        return inchikey[:14], csmi
    except (ValueError, RuntimeError, TypeError):
        return None, None


def canonicalize_smiles_to_ik14(smiles: str) -> Optional[str]:
    """Canonicalize SMILES to tautomer-canonical InChIKey14 (exact match to official metric)."""
    return canonicalize_smiles_pair(smiles)[0]


def canonicalize_smiles_to_2d_smiles(smiles: str) -> Optional[str]:
    """Return stereo-free, tautomer-canonical 2D SMILES."""
    return canonicalize_smiles_pair(smiles)[1]


@lru_cache(maxsize=500_000)
def heavy_atom_composition(smiles: str) -> Optional[Tuple[Tuple[str, int], ...]]:
    """Heavy-atom element counts (excluding H, ignoring charge) — official fast pre-gate."""
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    counts: Dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    return tuple(sorted(counts.items()))


def deduplicate_ranked_smiles(smiles_list: Sequence[str], max_rank: int = 25) -> List[str]:
    """Deduplicate ranked candidate list by official tautomer-canonical InChIKey14, preserving order."""
    seen: set[str] = set()
    out: List[str] = []
    for smi in smiles_list:
        if not isinstance(smi, str):
            continue
        smi_clean = smi.strip()
        if not smi_clean or any(ch in smi_clean for ch in (";", ",", "\n", "\r")):
            continue
        ik14 = canonicalize_smiles_to_ik14(smi_clean)
        if ik14 is None or ik14 in seen:
            continue
        seen.add(ik14)
        out.append(smi_clean)
        if len(out) >= max_rank:
            break
    return out
