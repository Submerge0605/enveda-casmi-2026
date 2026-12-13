"""Clean-Room MIT Within-Test Molecular Networking & Cross-Molecule Collision Resolution.

Original modular implementation for Enveda CASMI 2026:
1. `WithinTestMolecularNetwork`: builds a same-adduct modified-cosine graph across test-set
   molecules to (a) propagate high-confidence structural scaffold priors to neighbors and
   (b) supply high-confidence within-test natural-product anchors to `Class3BiosynthGate`.
2. `resolve_rank1_collisions`: conservatively resolves duplicate Rank-1 `metric_ik14`
   predictions across distinct molecules when one molecule has a clear confidence advantage.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from src.cv.canonicalize import canonicalize_smiles_to_ik14, deduplicate_ranked_smiles
from src.data.candidate_pool import MoleculeQuery
from src.models.formula_overlay import is_exact_rank1_locked
from src.data.spectrum_utils import fast_modified_cosine, fast_spectral_entropy_similarity


@dataclass(frozen=True)
class NetworkEdge:
    src_mol_id: str
    dst_mol_id: str
    adduct: str
    similarity: float
    matched_peaks: int
    delta_mass: float


def _smiles_to_fp(smiles: str, cache: Dict[str, object]):
    if smiles in cache:
        return cache[smiles]
    mol = Chem.MolFromSmiles(smiles)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024) if mol is not None else None
    cache[smiles] = fp
    return fp


class WithinTestMolecularNetwork:
    """Omni-Adduct same-polarity multi-spectrum hybrid Cosine+Entropy molecular network across query molecules."""

    def __init__(
        self,
        min_sim: float = 0.62,
        min_matched_peaks: int = 6,
        max_delta_mz: float = 200.0,
        frag_tol_da: float = 0.02,
        max_neighbors_per_mol: int = 10,
        cross_adduct_weight: float = 0.92,
    ) -> None:
        self.min_sim = min_sim
        self.min_matched_peaks = min_matched_peaks
        self.max_delta_mz = max_delta_mz
        self.frag_tol_da = frag_tol_da
        self.max_neighbors_per_mol = max_neighbors_per_mol
        self.cross_adduct_weight = cross_adduct_weight
        self.edges_by_mol: Dict[str, List[NetworkEdge]] = defaultdict(list)

    def build(self, queries: Sequence[MoleculeQuery]) -> Dict[str, List[NetworkEdge]]:
        self.edges_by_mol = defaultdict(list)
        # Group up to 3 richest distinct-adduct spectra per (polarity, molecule_id) sorted by neutral mass
        by_pol: Dict[str, List[Tuple[str, float, List[dict]]]] = {"pos": [], "neg": []}
        for q in queries:
            best_by_pol_add: Dict[Tuple[str, str], dict] = {}
            for sp in q.spectra:
                if len(sp["mzs"]) < self.min_matched_peaks:
                    continue
                pol = "neg" if (str(sp.get("ion_mode", "")).strip().lower().startswith("neg") or str(sp["adduct"]).endswith("-")) else "pos"
                key = (pol, str(sp["adduct"]))
                if key not in best_by_pol_add or len(sp["mzs"]) > len(best_by_pol_add[key]["mzs"]):
                    best_by_pol_add[key] = sp
            for pol in ("pos", "neg"):
                sp_list = [sp for (p, _), sp in best_by_pol_add.items() if p == pol]
                if sp_list:
                    sp_list.sort(key=lambda s: len(s["mzs"]), reverse=True)
                    by_pol[pol].append((q.molecule_id, float(q.consensus_neutral_mass), sp_list[:3]))

        best_pair: Dict[Tuple[str, str], NetworkEdge] = {}
        for pol, items in by_pol.items():
            items.sort(key=lambda x: x[1])
            n = len(items)
            for i in range(n):
                mid_i, nm_i, specs_i = items[i]
                for j in range(i + 1, n):
                    mid_j, nm_j, specs_j = items[j]
                    if mid_i == mid_j:
                        continue
                    if nm_j - nm_i > self.max_delta_mz:
                        break
                    for sp_i in specs_i:
                        pmz_i = float(sp_i["precursor_mz"])
                        add_i = str(sp_i["adduct"])
                        for sp_j in specs_j:
                            pmz_j = float(sp_j["precursor_mz"])
                            add_j = str(sp_j["adduct"])
                            same_add = add_i == add_j
                            if abs(pmz_j - pmz_i) > self.max_delta_mz + 45.0:
                                continue
                            cos, nm = fast_modified_cosine(
                                sp_i["mzs"],
                                sp_i["ints"],
                                pmz_i,
                                sp_j["mzs"],
                                sp_j["ints"],
                                pmz_j,
                                tol_da=self.frag_tol_da,
                            )
                            if cos < self.min_sim * 0.85 or nm < self.min_matched_peaks:
                                continue
                            ent, _ = fast_spectral_entropy_similarity(
                                sp_i["mzs"],
                                sp_i["ints"],
                                pmz_i,
                                sp_j["mzs"],
                                sp_j["ints"],
                                pmz_j,
                                tol_da=self.frag_tol_da,
                                allow_shift=True,
                            )
                            sim = 0.55 * float(cos) + 0.45 * float(ent)
                            if not same_add:
                                sim *= self.cross_adduct_weight
                            if sim >= self.min_sim and nm >= self.min_matched_peaks:
                                key = (mid_i, mid_j) if mid_i < mid_j else (mid_j, mid_i)
                                prev = best_pair.get(key)
                                if prev is None or sim > prev.similarity:
                                    best_pair[key] = NetworkEdge(
                                        src_mol_id=mid_i,
                                        dst_mol_id=mid_j,
                                        adduct=add_i if same_add else f"{add_i}|{add_j}",
                                        similarity=float(sim),
                                        matched_peaks=int(nm),
                                        delta_mass=float(nm_j - nm_i),
                                    )

        for edge in best_pair.values():
            self.edges_by_mol[edge.src_mol_id].append(edge)
            self.edges_by_mol[edge.dst_mol_id].append(
                NetworkEdge(
                    src_mol_id=edge.dst_mol_id,
                    dst_mol_id=edge.src_mol_id,
                    adduct=edge.adduct,
                    similarity=edge.similarity,
                    matched_peaks=edge.matched_peaks,
                    delta_mass=-edge.delta_mass,
                )
            )

        for mid in list(self.edges_by_mol.keys()):
            self.edges_by_mol[mid].sort(key=lambda e: e.similarity, reverse=True)
            self.edges_by_mol[mid] = self.edges_by_mol[mid][: self.max_neighbors_per_mol]
        return self.edges_by_mol

    def propagate_scores(
        self,
        mol_candidates: Dict[str, List[dict]],
        anchor_margin_min: float = 0.35,
        prop_weight: float = 0.30,
        top_k_rerank: int = 40,
        exact_lock_cos: float = 0.85,
        exact_lock_peaks: int = 8,
    ) -> Dict[str, List[dict]]:
        """Propagate Tanimoto structural agreement from high-confidence network neighbors (exact-lock safe)."""
        fp_cache: Dict[str, object] = {}

        # 1. Identify confident anchor predictions (Rank-1 with margin >= anchor_margin_min or strong exact hit)
        anchors: Dict[str, Tuple[str, float]] = {}
        for mid, rows in mol_candidates.items():
            if not rows:
                continue
            r1 = rows[0]
            margin = float(r1["final_score"] - rows[1]["final_score"]) if len(rows) > 1 else 2.0
            conf = 0.0
            if float(r1.get("exact_cos", 0.0)) >= 0.80 and int(r1.get("exact_match", 0)) >= 6:
                conf = 1.0
            elif margin >= anchor_margin_min:
                conf = min(1.0, margin / 1.5)
            if conf > 0.0:
                anchors[mid] = (r1["smiles"], conf)

        # 2. Compute smooth neighbor-structure agreement bonus inside top_k_rerank (protect exact-locked R1!)
        updated: Dict[str, List[dict]] = {}
        for mid, rows in mol_candidates.items():
            edges = self.edges_by_mol.get(mid)
            if not edges or not rows:
                updated[mid] = rows
                continue

            anchor_smis: List[str] = []
            anchor_wts: List[float] = []
            for e in edges:
                anc = anchors.get(e.dst_mol_id)
                if anc is None:
                    continue
                if anc[0]:
                    anchor_smis.append(anc[0])
                    anchor_wts.append(float(e.similarity * anc[1]))

            if not anchor_smis:
                updated[mid] = rows
                continue

            lock_r1 = is_exact_rank1_locked(rows, lock_cos=exact_lock_cos, lock_peaks=exact_lock_peaks, min_gap=0.08)
            head = [dict(r) for r in rows[:top_k_rerank]]
            tail = rows[top_k_rerank:]
            from src.pipeline.inference import compute_multifp_tanimoto_matrix
            tan_mat = compute_multifp_tanimoto_matrix([str(r["smiles"]) for r in head], anchor_smis)
            wts_arr = np.asarray(anchor_wts, dtype=np.float32)
            bonuses = np.max(tan_mat * wts_arr[None, :], axis=1).astype(np.float32)

            if float(np.max(bonuses)) >= 0.15 and float(np.std(bonuses)) > 1e-4:
                b_z = np.clip((bonuses - float(np.mean(bonuses))) / (float(np.std(bonuses)) + 1e-6), -2.5, 3.5)
                orig_r1_score = float(head[0]["final_score"])
                for idx_r, (r, raw_b, z_b) in enumerate(zip(head, bonuses, b_z)):
                    r["net_prop_raw"] = float(raw_b)
                    if lock_r1 and idx_r == 0:
                        continue
                    r["final_score"] = float(r["final_score"]) + prop_weight * float(z_b)
                if lock_r1:
                    max_other = max((float(r["final_score"]) for r in head[1:]), default=orig_r1_score - 1.0)
                    head[0]["final_score"] = max(orig_r1_score, max_other + 0.05)
                head.sort(key=lambda x: x["final_score"], reverse=True)
            updated[mid] = head + tail

        return updated

    def get_neighbor_anchors(
        self,
        mol_id: str,
        mol_candidates: Dict[str, List[dict]],
        min_anchor_margin: float = 0.4,
    ) -> List[Tuple[str, float]]:
        """Return [(anchor_smiles, edge_sim)] for Class 3 biosynthetic enumeration."""
        out: List[Tuple[str, float]] = []
        for e in self.edges_by_mol.get(mol_id, []):
            rows = mol_candidates.get(e.dst_mol_id)
            if not rows:
                continue
            r1 = rows[0]
            margin = float(r1["final_score"] - rows[1]["final_score"]) if len(rows) > 1 else 2.0
            if float(r1.get("exact_cos", 0.0)) >= 0.70 or margin >= min_anchor_margin:
                out.append((r1["smiles"], e.similarity))
        return out


def resolve_global_uniqueness_v11(
    mol_candidates: Dict[str, List[dict]],
    max_weak_margin: float = 0.70,
    min_conf_gap: float = 0.20,
    rank2_swap_margin: float = 0.25,
    n_passes: int = 4,
    top_k_submit: int = 25,
) -> Dict[str, List[str]]:
    """Clean-Room UNIQ 1.1 iterative cross-molecule uniqueness assignment across Rank 1-3.

    Preserves strong exact/spectral Rank-1 leaders while iteratively demoting colliding
    Rank-1 predictions on weaker ambiguous molecules and relieving Rank-2 collisions
    against locked high-confidence Rank-1 winners.
    """
    working: Dict[str, List[dict]] = {
        mid: [dict(r) for r in rows] if rows else []
        for mid, rows in mol_candidates.items()
    }

    def _ik_of(row: dict) -> str:
        return row.get("metric_ik14") or canonicalize_smiles_to_ik14(row["smiles"])

    def _mol_conf(rows: List[dict]) -> Tuple[float, float]:
        if not rows:
            return 0.0, 0.0
        r1 = rows[0]
        margin = float(r1["final_score"] - rows[1]["final_score"]) if len(rows) > 1 else 2.5
        ex_c = float(r1.get("exact_cos", 0.0))
        lock_bonus = 10.0 if is_exact_rank1_locked(rows, lock_cos=0.94, lock_peaks=10, min_gap=0.08) else 0.0
        return lock_bonus + 2.0 * ex_c + margin, margin

    # Pass A: Iterative Rank-1 collision resolution
    for _ in range(max(1, n_passes)):
        rank1_claims: Dict[str, List[Tuple[str, float, float]]] = defaultdict(list)
        for mid, rows in working.items():
            if not rows:
                continue
            ik = _ik_of(rows[0])
            if not ik:
                continue
            conf, margin = _mol_conf(rows)
            rank1_claims[ik].append((mid, conf, margin))

        changed = False
        for ik, claims in rank1_claims.items():
            if len(claims) <= 1:
                continue
            claims.sort(key=lambda x: x[1], reverse=True)
            winner_mid, winner_conf, _ = claims[0]
            for mid, conf, margin in claims[1:]:
                if mid == winner_mid:
                    continue
                if margin < max_weak_margin and (winner_conf - conf) > min_conf_gap:
                    pen = max(0.30, margin + 0.12)
                    for r in working[mid]:
                        if _ik_of(r) == ik:
                            r["final_score"] = float(r["final_score"]) - pen
                    working[mid].sort(key=lambda x: x["final_score"], reverse=True)
                    changed = True
        if not changed:
            break

    # Pass B: Gentle Rank-2 relief when Rank-2 collides with a decisive Rank-1 winner elsewhere
    locked_r1: Dict[str, Tuple[str, float]] = {}
    for mid, rows in working.items():
        if not rows:
            continue
        ik = _ik_of(rows[0])
        conf, _ = _mol_conf(rows)
        if ik and conf >= 1.40:
            prev = locked_r1.get(ik)
            if prev is None or conf > prev[1]:
                locked_r1[ik] = (mid, conf)

    for mid, rows in working.items():
        if len(rows) < 3:
            continue
        ik2 = _ik_of(rows[1])
        owner = locked_r1.get(ik2)
        if owner is not None and owner[0] != mid:
            margin_23 = float(rows[1]["final_score"] - rows[2]["final_score"])
            if margin_23 < rank2_swap_margin:
                rows[1]["final_score"] = float(rows[2]["final_score"]) - 0.05
                rows.sort(key=lambda x: x["final_score"], reverse=True)

    final_preds: Dict[str, List[str]] = {}
    for mid, rows in working.items():
        if not rows:
            final_preds[mid] = ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"]
            continue
        dedup = deduplicate_ranked_smiles([r["smiles"] for r in rows], max_rank=top_k_submit)
        final_preds[mid] = dedup or ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"]
    return final_preds


def resolve_rank1_collisions(
    mol_candidates: Dict[str, List[dict]],
    max_weak_margin: float = 0.55,
    demote_penalty: float = 0.45,
    top_k_submit: int = 25,
) -> Dict[str, List[str]]:
    """Conservatively resolve cross-molecule Rank-1 `metric_ik14` collisions.

    Only demotes a colliding Rank-1 candidate when another molecule claims the exact same
    `metric_ik14` with strictly higher confidence AND the weaker molecule has a narrow
    Rank-1 vs Rank-2 margin (`< max_weak_margin`).
    """
    rank1_claims: Dict[str, List[Tuple[str, float, float]]] = defaultdict(list)
    for mid, rows in mol_candidates.items():
        if not rows:
            continue
        r1 = rows[0]
        ik = r1.get("metric_ik14") or canonicalize_smiles_to_ik14(r1["smiles"])
        if not ik:
            continue
        margin = float(r1["final_score"] - rows[1]["final_score"]) if len(rows) > 1 else 2.0
        conf = float(r1.get("exact_cos", 0.0)) * 2.0 + margin
        rank1_claims[ik].append((mid, conf, margin))

    demote_map: Dict[str, str] = {}
    for ik, claims in rank1_claims.items():
        if len(claims) <= 1:
            continue
        claims.sort(key=lambda x: x[1], reverse=True)
        winner_mid, winner_conf, _ = claims[0]
        for mid, conf, margin in claims[1:]:
            if mid != winner_mid and margin < max_weak_margin and (winner_conf - conf) > 0.25:
                demote_map[mid] = ik

    final_preds: Dict[str, List[str]] = {}
    for mid, rows in mol_candidates.items():
        if not rows:
            final_preds[mid] = ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"]
            continue
        adj = [dict(r) for r in rows]
        demote_ik = demote_map.get(mid)
        if demote_ik is not None:
            for r in adj:
                if (r.get("metric_ik14") or canonicalize_smiles_to_ik14(r["smiles"])) == demote_ik:
                    r["final_score"] = float(r["final_score"]) - demote_penalty
            adj.sort(key=lambda x: x["final_score"], reverse=True)
        dedup = deduplicate_ranked_smiles([r["smiles"] for r in adj], max_rank=top_k_submit)
        final_preds[mid] = dedup or ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"]
    return final_preds
