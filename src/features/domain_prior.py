"""Domain prior features distinguishing natural products from synthetic screening compounds (enveda-180)."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, QED, rdFingerprintGenerator, rdMolDescriptors

STEREO_FREE_DESCRIPTOR_NAMES = [
    "exact_mw",
    "heavy_atoms",
    "num_c",
    "num_n",
    "num_o",
    "num_s",
    "num_p",
    "num_halogens",
    "o_to_c_ratio",
    "n_to_c_ratio",
    "h_to_c_ratio",
    "fraction_csp3",
    "num_rings",
    "num_aromatic_rings",
    "num_aliphatic_rings",
    "num_heterocycles",
    "spiro_atoms",
    "bridgehead_atoms",
    "tpsa",
    "mol_logp",
    "hbd",
    "hba",
    "rotatable_bonds",
    "rdbe",
    "qed",
]


@lru_cache(maxsize=8)
def _get_morgan_gen(n_bits: int):
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits, includeChirality=False)


def mol_to_morgan_counts(mol: Chem.Mol, n_bits: int = 1024) -> np.ndarray:
    """Return stereo-free Morgan count vector (uint8 clipped) for tree/neural models."""
    fp = _get_morgan_gen(n_bits).GetCountFingerprintAsNumPy(mol)
    return np.clip(fp, 0, 255).astype(np.uint8)


def mol_to_morgan_bits(mol: Chem.Mol, n_bits: int = 2048) -> np.ndarray:
    """Return stereo-free binary Morgan fingerprint (float32)."""
    return _get_morgan_gen(n_bits).GetFingerprintAsNumPy(mol).astype(np.float32)


def compute_stereo_free_descriptors(mol: Chem.Mol) -> np.ndarray:
    """Compute 25 stereo-free physicochemical descriptors informative for NP vs synthetic domain prior."""
    exact_mw = rdMolDescriptors.CalcExactMolWt(mol)
    heavy = mol.GetNumHeavyAtoms()

    c = n = o = s = p = hal = 0
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z == 6:
            c += 1
        elif z == 7:
            n += 1
        elif z == 8:
            o += 1
        elif z == 16:
            s += 1
        elif z == 15:
            p += 1
        elif z in (9, 17, 35, 53):
            hal += 1

    h_count = sum(atom.GetTotalNumHs() for atom in mol.GetAtoms())
    c_safe = max(c, 1)
    # RDBE including trivalent/pentavalent phosphorus contribution (+ p/2)
    rdbe = c - (h_count + hal) / 2.0 + (n + p) / 2.0 + 1.0

    feats = np.array(
        [
            exact_mw,
            float(heavy),
            float(c),
            float(n),
            float(o),
            float(s),
            float(p),
            float(hal),
            o / c_safe,
            n / c_safe,
            h_count / c_safe,
            rdMolDescriptors.CalcFractionCSP3(mol),
            float(rdMolDescriptors.CalcNumRings(mol)),
            float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
            float(rdMolDescriptors.CalcNumHeterocycles(mol)),
            float(rdMolDescriptors.CalcNumSpiroAtoms(mol)),
            float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol)),
            rdMolDescriptors.CalcTPSA(mol),
            Descriptors.MolLogP(mol),
            float(Lipinski.NumHDonors(mol)),
            float(Lipinski.NumHAcceptors(mol)),
            float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            float(rdbe),
            float(QED.qed(mol)),
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def featurize_smiles_batch(smiles_list: List[str], n_bits: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    """Return (descriptors [N, 25], morgan_counts [N, n_bits]) for a batch of SMILES."""
    n = len(smiles_list)
    descs = np.zeros((n, len(STEREO_FREE_DESCRIPTOR_NAMES)), dtype=np.float32)
    fps = np.zeros((n, n_bits), dtype=np.uint8)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        descs[i] = compute_stereo_free_descriptors(mol)
        fps[i] = mol_to_morgan_counts(mol, n_bits=n_bits)
    return descs, fps
