"""Biosynthetic natural-product enzymatic transformation enumerator for Class 3 novel structures.

Hardened per EGM audit (P2-2):
- Adds reverse enzymatic transformations (deglycosylation, desulfation, demalonylation, deprenylation).
- Fixes phenolic O-malonylation SMARTS (`[#6:2]` instead of `[C:2]`), includes terminal `-CH3`
  hydroxylation/dehydration, and restricts carbonyl reduction to aldehydes/ketones (avoids unstable
  ester hemiacetals).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors


@dataclass(frozen=True)
class BiosynthTransform:
    name: str
    delta_mass: float  # Exact monoisotopic mass shift (Product - Parent) in Da
    smarts: str
    prior_weight: float
    characteristic_nl: Optional[float] = None


BIOSYNTH_TRANSFORMS: Tuple[BiosynthTransform, ...] = (
    # Methylation / Demethylation (+/- CH2 = +/- 14.015650 Da)
    BiosynthTransform("o_methylation", 14.015650, "[O;H1:1][#6:2]>>[O:1](C)[#6:2]", 1.00, 32.026215),
    BiosynthTransform("n_methylation", 14.015650, "[N;H1,H2:1][#6:2]>>[N:1](C)[#6:2]", 0.85),
    BiosynthTransform("o_demethylation", -14.015650, "[O;H0:1]([CH3])[#6:2]>>[O;H1:1][#6:2]", 0.95),
    BiosynthTransform("n_demethylation", -14.015650, "[N:1]([CH3])[#6:2]>>[N:1][#6:2]", 0.80),
    # Hydroxylation / Dehydroxylation (+/- O = +/- 15.994915 Da)
    BiosynthTransform("aromatic_hydroxylation", 15.994915, "[c;H1:1]>>[c:1]O", 1.00, 18.010565),
    BiosynthTransform("aliphatic_hydroxylation", 15.994915, "[C;X4;H1,H2,H3:1]>>[C:1]O", 0.85, 18.010565),
    BiosynthTransform("dehydroxylation", -15.994915, "[#6:1][O;H1]>>[#6:1]", 0.90),
    # Hydrogenation / Dehydrogenation (+/- H2 = +/- 2.015650 Da)
    BiosynthTransform("alkene_hydrogenation", 2.015650, "[C:1]=[C:2]>>[C:1]-[C:2]", 0.90),
    BiosynthTransform("ketone_aldehyde_reduction", 2.015650, "[#6:3][C:1](=[O:2])[#6,#1:4]>>[#6:3][C:1]([O;H1:2])[#6,#1:4]", 0.85),
    BiosynthTransform("alcohol_oxidation", -2.015650, "[C;X4;H1,H2:1]-[O;H1:2]>>[C:1]=[O:2]", 0.85),
    BiosynthTransform("aliphatic_dehydrogenation", -2.015650, "[C;X4;H1,H2,H3:1]-[C;X4;H1,H2,H3:2]>>[C:1]=[C:2]", 0.80),
    # Hydration / Dehydration (+/- H2O = +/- 18.010565 Da)
    BiosynthTransform("dehydration", -18.010565, "[C;X4;H1,H2,H3:1]-[C;X4:2][O;H1]>>[C:1]=[C:2]", 0.85),
    BiosynthTransform("alkene_hydration", 18.010565, "[C:1]=[C:2]>>[C:1]-[C:2]O", 0.75, 18.010565),
    # Methoxylation / Demethoxylation (+/- CH2O = +/- 30.010565 Da)
    BiosynthTransform("aromatic_methoxylation", 30.010565, "[c;H1:1]>>[c:1]OC", 0.90, 30.010565),
    BiosynthTransform("aromatic_demethoxylation", -30.010565, "[c:1][O;H0][CH3]>>[c:1]", 0.80),
    # Acetylation / Deacetylation (+/- C2H2O = +/- 42.010565 Da)
    BiosynthTransform("o_acetylation", 42.010565, "[O;H1:1][#6:2]>>[O:1](C(=O)C)[#6:2]", 0.95, 42.010565),
    BiosynthTransform("n_acetylation", 42.010565, "[N;H1,H2:1][#6:2]>>[N:1](C(=O)C)[#6:2]", 0.90, 42.010565),
    BiosynthTransform("o_deacetylation", -42.010565, "[O:1]([#6:2])C(=O)[CH3]>>[O;H1:1][#6:2]", 0.85),
    # Prenylation / Deprenylation (+/- C5H8 = +/- 68.062600 Da)
    BiosynthTransform("aromatic_prenylation", 68.062600, "[c;H1:1]>>[c:1]CC=C(C)C", 0.90),
    BiosynthTransform("o_prenylation", 68.062600, "[O;H1:1][c:2]>>[O:1](CC=C(C)C)[c:2]", 0.80),
    BiosynthTransform("deprenylation", -68.062600, "[c,O:1]CC=C(C)C>>[c,O:1]", 0.80),
    # Malonylation / Demalonylation (+/- C3H2O3 = +/- 86.000394 Da)
    BiosynthTransform("o_malonylation", 86.000394, "[O;H1:1][#6:2]>>[O:1](C(=O)CC(=O)O)[#6:2]", 0.85, 43.989829),
    BiosynthTransform("o_demalonylation", -86.000394, "[O:1]([#6:2])C(=O)CC(=O)[OH]>>[O;H1:1][#6:2]", 0.80),
    # Sulfation / Desulfation (+/- SO3 = +/- 79.956815 Da)
    BiosynthTransform("o_sulfation", 79.956815, "[O;H1:1][#6:2]>>[O:1](S(=O)(=O)O)[#6:2]", 0.80, 79.956815),
    BiosynthTransform("o_desulfation", -79.956815, "[O:1]([#6:2])S(=O)(=O)[OH]>>[O;H1:1][#6:2]", 0.80),
    # Glycosylation / Deglycosylation
    BiosynthTransform("o_pentosylation", 132.042259, "[O;H1:1][#6:2]>>[O:1]([#6:2])C1OCC(O)C(O)C1O", 0.85, 132.042259),
    BiosynthTransform("o_depentosylation", -132.042259, "[O:1]([#6:2])[CH]1O[CH2][CH](O)[CH](O)[CH]1O>>[O;H1:1][#6:2]", 0.85),
    BiosynthTransform("o_deoxyhexosylation", 146.057909, "[O;H1:1][#6:2]>>[O:1]([#6:2])C1OC(C)C(O)C(O)C1O", 0.90, 146.057909),
    BiosynthTransform("o_dedeoxyhexosylation", -146.057909, "[O:1]([#6:2])[CH]1O[CH]([CH3])[CH](O)[CH](O)[CH]1O>>[O;H1:1][#6:2]", 0.85),
    BiosynthTransform("o_hexosylation", 162.052823, "[O;H1:1][#6:2]>>[O:1]([#6:2])C1OC(CO)C(O)C(O)C1O", 1.00, 162.052823),
    BiosynthTransform("o_dehexosylation", -162.052823, "[O:1]([#6:2])[CH]1O[CH]([CH2]O)[CH](O)[CH](O)[CH]1O>>[O;H1:1][#6:2]", 0.90),
    BiosynthTransform("o_glucuronidation", 176.032088, "[O;H1:1][#6:2]>>[O:1]([#6:2])C1OC(C(=O)O)C(O)C(O)C1O", 0.85, 176.032088),
    BiosynthTransform("o_deglucuronidation", -176.032088, "[O:1]([#6:2])[CH]1O[CH](C(=O)O)[CH](O)[CH](O)[CH]1O>>[O;H1:1][#6:2]", 0.85),
    # Coumaroyl / Feruloyl acylation
    BiosynthTransform("o_coumaroylation", 146.036779, "[O;H1:1][#6:2]>>[O:1]([#6:2])C(=O)C=Cc1ccc(O)cc1", 0.75),
    BiosynthTransform("o_feruloylation", 176.047344, "[O;H1:1][#6:2]>>[O:1]([#6:2])C(=O)C=Cc1ccc(O)c(OC)c1", 0.75),
)


class BiosyntheticEnumerator:
    """Applies mass-matched biosynthetic SMARTS reactions to parent analog molecules."""

    def __init__(self, transforms: Sequence[BiosynthTransform] = BIOSYNTH_TRANSFORMS) -> None:
        self.transforms = list(transforms)
        self._compiled: Dict[str, AllChem.ChemicalReaction] = {}
        for t in self.transforms:
            rxn = AllChem.ReactionFromSmarts(t.smarts)
            if rxn is not None:
                self._compiled[t.name] = rxn

    def match_transforms(self, delta_mass: float, tol_da: float = 0.015) -> List[BiosynthTransform]:
        return [t for t in self.transforms if abs(delta_mass - t.delta_mass) <= tol_da]

    def enumerate_derivatives(
        self,
        parent_smiles: str,
        target_neutral_mass: float,
        tol_ppm: float = 10.0,
        max_products_per_rxn: int = 12,
    ) -> List[Tuple[str, str, float]]:
        parent = Chem.MolFromSmiles(parent_smiles)
        if parent is None:
            return []
        parent_mass = rdMolDescriptors.CalcExactMolWt(parent)
        delta = target_neutral_mass - parent_mass
        tol_da = max(0.01, target_neutral_mass * tol_ppm * 1e-6 * 1.5)

        matched_rxns = self.match_transforms(delta, tol_da=tol_da)
        if not matched_rxns:
            return []

        seen_smiles = set()
        results: List[Tuple[str, str, float]] = []

        for t in matched_rxns:
            rxn = self._compiled.get(t.name)
            if rxn is None:
                continue
            try:
                prods = rxn.RunReactants((parent,), maxProducts=max_products_per_rxn * 3)
            except Exception:
                continue

            added_for_rxn = 0
            for prod_tuple in prods:
                if not prod_tuple:
                    continue
                mol = prod_tuple[0]
                try:
                    Chem.SanitizeMol(mol)
                    prod_mass = rdMolDescriptors.CalcExactMolWt(mol)
                    ppm_err = abs(prod_mass - target_neutral_mass) / target_neutral_mass * 1e6
                    if ppm_err > tol_ppm:
                        continue
                    smi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
                    if smi not in seen_smiles:
                        seen_smiles.add(smi)
                        results.append((smi, t.name, t.prior_weight))
                        added_for_rxn += 1
                        if added_for_rxn >= max_products_per_rxn:
                            break
                except Exception:
                    continue

        return results
