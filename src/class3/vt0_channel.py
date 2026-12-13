"""Clean-Room MIT Read-Only Memmap Retriever for Host-Approved Virtual NP Tier (`ishankarnick/casmi26-vt0`).

Provides fast O(log N) mass-window retrieval over 47.7M 1-step biosynthetic natural-product
derivatives (host-approved Discussion #761952, CC BY-NC-SA 4.0) strictly via memory-mapped
NumPy arrays (`mmap_mode='r'`). Supplies novel Class 3 candidates (`vt_pc == 0`) with
parent-count prioritization and conservative Rank-1 protection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.cv.canonicalize import canonicalize_smiles_to_ik14
from src.data.external_channels import ComplianceAuditRecord, locate_first_file


class VT0VirtualNPChannel:
    """Memory-mapped read-only retriever over 47.7M 1-step natural-product derivatives."""

    def __init__(
        self,
        vt_dir: Path,
        masses: np.ndarray,
        offs: np.ndarray,
        smis_buf: np.ndarray,
        npar: np.ndarray,
        pc: np.ndarray,
        lp_e1: Optional[np.ndarray] = None,
        vt_pid: Optional[np.ndarray] = None,
        pool_ik14s: Optional[np.ndarray] = None,
    ) -> None:
        self.vt_dir = vt_dir
        self.masses = masses
        self.offs = offs
        self.smis_buf = smis_buf
        self.npar = npar
        self.pc = pc
        self.lp_e1 = lp_e1
        self.vt_pid = vt_pid
        self.pool_ik14s = pool_ik14s
        self.n_total = int(len(masses))

    @classmethod
    def from_input_root(
        cls,
        input_root: Path,
    ) -> Tuple[Optional["VT0VirtualNPChannel"], Optional[ComplianceAuditRecord]]:
        mass_p = locate_first_file(input_root, "vt_mass.npy")
        if mass_p is None:
            return None, None
        vt_dir = mass_p.parent
        req = ["vt_off.npy", "vt_smiles.npy", "vt_npar.npy", "vt_pc.npy"]
        if not all((vt_dir / fn).exists() for fn in req):
            return None, ComplianceAuditRecord(
                channel="vt0_virtual_np_47m",
                path=str(vt_dir),
                loaded_rows=0,
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status="blocked:missing_npy_files",
            )
        try:
            masses = np.load(vt_dir / "vt_mass.npy", mmap_mode="r")
            offs = np.load(vt_dir / "vt_off.npy", mmap_mode="r")
            smis_buf = np.load(vt_dir / "vt_smiles.npy", mmap_mode="r")
            npar = np.load(vt_dir / "vt_npar.npy", mmap_mode="r")
            pc = np.load(vt_dir / "vt_pc.npy", mmap_mode="r")
            lp_e1 = None
            lp_tag = ""
            lp_p = locate_first_file(input_root, "vt_lp_e1.npy")
            if lp_p is not None:
                try:
                    lp_arr = np.load(lp_p, mmap_mode="r")
                    if len(lp_arr) == len(masses):
                        lp_e1 = lp_arr
                        lp_tag = "+vtlp_e1"
                except Exception:
                    lp_e1 = None
            vt_pid = None
            pool_ik14s = None
            pid_p = locate_first_file(input_root, "vt_pid.npy")
            pool_meta_p = locate_first_file(input_root, "pool_meta.parquet")
            if pid_p is not None and pool_meta_p is not None:
                try:
                    import pandas as _pd

                    pid_arr = np.load(pid_p, mmap_mode="r")
                    if len(pid_arr) == len(masses):
                        pm = _pd.read_parquet(pool_meta_p, columns=["key"])
                        pool_ik14s = pm["key"].astype(str).str.slice(0, 14).to_numpy()
                        vt_pid = pid_arr
                        lp_tag += "+vtpid"
                except Exception:
                    vt_pid = None
                    pool_ik14s = None
            audit = ComplianceAuditRecord(
                channel="vt0_virtual_np_47m",
                path=str(vt_dir),
                loaded_rows=int(len(masses)),
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status=f"approved_host761952_mmap_readonly{lp_tag}",
            )
            return cls(vt_dir, masses, offs, smis_buf, npar, pc, lp_e1=lp_e1, vt_pid=vt_pid, pool_ik14s=pool_ik14s), audit
        except Exception as exc:
            return None, ComplianceAuditRecord(
                channel="vt0_virtual_np_47m",
                path=str(vt_dir),
                loaded_rows=0,
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status=f"blocked:{exc}",
            )

    def _decode_smiles(self, idx: int) -> str:
        s0 = int(self.offs[idx])
        s1 = int(self.offs[idx + 1])
        return bytes(self.smis_buf[s0:s1]).decode("ascii", errors="ignore").strip()

    def query_novel_candidates(
        self,
        neutral_mass: float,
        ppm_tol: float = 12.0,
        existing_ik14s: Optional[set] = None,
        max_candidates: int = 32,
        min_npar: int = 1,
        timstof_center_ppm: float = 2.0,
    ) -> List[dict]:
        """Return top novel (non-PubChem) 1-step NP derivatives in +/-ppm_tol ranked by parent support."""
        if not np.isfinite(neutral_mass) or neutral_mass <= 40.0 or self.n_total == 0:
            return []
        center_mass = neutral_mass / (1.0 + timstof_center_ppm * 1e-6)
        tol_da = center_mass * ppm_tol * 1e-6
        lo = int(np.searchsorted(self.masses, center_mass - tol_da, side="left"))
        hi = int(np.searchsorted(self.masses, center_mass + tol_da, side="right"))
        if hi <= lo:
            return []

        # High-coverage cap (20,000 rows centered at timsTOF offset) prevents truncating high-npar Class-3 hits
        if hi - lo > 20000:
            mid_i = int(np.searchsorted(self.masses, center_mass, side="left"))
            lo = max(lo, mid_i - 10000)
            hi = min(hi, mid_i + 10000)

        pc_slice = np.asarray(self.pc[lo:hi])
        npar_slice = np.asarray(self.npar[lo:hi], dtype=np.int32)
        novel_local = np.flatnonzero((pc_slice == 0) & (npar_slice >= min_npar))
        if len(novel_local) == 0:
            return []

        # Prioritize learned biosynthetic plausibility prior (vtlp_e1) + parent support, tie-broken by mass closeness
        mass_slice = np.asarray(self.masses[lo:hi], dtype=np.float64)
        ppm_abs = np.abs(neutral_mass - mass_slice[novel_local]) / max(neutral_mass, 1.0) * 1e6
        if self.lp_e1 is not None:
            lp_slice = np.asarray(self.lp_e1[lo:hi], dtype=np.float32)[novel_local].astype(np.float64)
            lp_slice = np.where(np.isfinite(lp_slice), lp_slice, -5.0)
            pri = lp_slice + 0.35 * np.log1p(npar_slice[novel_local].astype(np.float64)) - 0.04 * ppm_abs
        else:
            lp_slice = None
            pri = npar_slice[novel_local].astype(np.float64) - 0.05 * ppm_abs
        top_pos = np.argsort(pri)[::-1][: max_candidates * 2]

        out: List[dict] = []
        seen = set(existing_ik14s) if existing_ik14s else set()
        for pos in top_pos:
            loc = int(novel_local[int(pos)])
            g_idx = lo + loc
            smi = self._decode_smiles(g_idx)
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            ik = canonicalize_smiles_to_ik14(smi)
            if not ik or ik in seen:
                continue
            seen.add(ik)
            c_mass = float(self.masses[g_idx])
            ppm_err = (neutral_mass - c_mass) / max(c_mass, 1.0) * 1e6
            n_parents = int(self.npar[g_idx])
            lp_val = float(lp_slice[int(pos)]) if lp_slice is not None else 0.0
            bio_b = (
                min(0.25 + 0.25 / (1.0 + float(np.exp(-np.clip(lp_val, -6.0, 6.0)))) * 2.0 + 0.12 * float(np.log1p(n_parents)), 1.10)
                if lp_slice is not None
                else min(0.35 + 0.20 * float(np.log1p(n_parents)), 1.10)
            )
            parent_ik = ""
            if self.vt_pid is not None and self.pool_ik14s is not None:
                pid_i = int(self.vt_pid[g_idx])
                if 0 <= pid_i < len(self.pool_ik14s):
                    parent_ik = str(self.pool_ik14s[pid_i])[:14]
            out.append(
                {
                    "pool_idx": -1,
                    "metric_ik14": ik,
                    "smiles": smi,
                    "exact_mass": c_mass,
                    "formula": rdMolDescriptors.CalcMolFormula(mol),
                    "ppm_err": float(ppm_err),
                    "np_prior_prob": 0.85,
                    "lib_count": 0,
                    "n_spectra": 0,
                    "is_enveda180_only": False,
                    "doc_score": 0.0,
                    "np_bio_bonus": float(bio_b),
                    "vt_npar": n_parents,
                    "vt_lp": float(lp_val),
                    "vt_parent_ik14": parent_ik,
                    "from_vt0": True,
                    "source": "vt0_class3",
                }
            )
            if len(out) >= max_candidates:
                break
        return out


def gate_vt0_candidates_conservatively(
    mol_candidates: Dict[str, List[dict]],
    max_vt0_per_mol: int = 2,
    min_vt0_rank: int = 1,
    rank1_override_margin: float = 0.85,
    max_known_exact_for_override: float = 0.55,
) -> Dict[str, List[dict]]:
    """Conservative Class 3 slot gate for VT0 virtual candidates.

    Limits virtual candidates to at most `max_vt0_per_mol` per molecule and prevents virtual
    candidates from displacing Rank-1 known compounds unless the known pool lacks exact match
    AND the virtual candidate wins by at least `rank1_override_margin`.
    """
    out: Dict[str, List[dict]] = {}
    for mid, rows in mol_candidates.items():
        if not rows:
            out[mid] = []
            continue
        def _is_virtual_c3(r: dict) -> bool:
            return (
                r.get("source") in ("vt0_class3", "v4b_gen_class3")
                or bool(r.get("is_v4b_gen", False))
            )

        known = [r for r in rows if not _is_virtual_c3(r)]
        virt = [r for r in rows if _is_virtual_c3(r)]
        if not virt:
            out[mid] = rows
            continue
        if not known:
            out[mid] = virt[:max_vt0_per_mol]
            continue

        known.sort(key=lambda x: float(x.get("final_score", 0.0)), reverse=True)
        virt.sort(key=lambda x: float(x.get("final_score", 0.0)), reverse=True)
        top_k_score = float(known[0].get("final_score", 0.0))
        top_k_exact = float(known[0].get("exact_cos", 0.0))

        kept_virt = virt[:max_vt0_per_mol]
        # Allow Rank-1 override ONLY when known Rank-1 has no exact hit AND virtual beats it cleanly
        allow_r1 = (
            top_k_exact < max_known_exact_for_override
            and float(kept_virt[0].get("final_score", 0.0)) >= top_k_score + rank1_override_margin
        )
        if allow_r1:
            merged = known + kept_virt
            merged.sort(key=lambda x: float(x.get("final_score", 0.0)), reverse=True)
            out[mid] = merged
        else:
            # Protect Rank 1 (index 0) and merge kept_virt strictly into Ranks >= min_vt0_rank
            protected = known[: max(1, min_vt0_rank)]
            tail = known[max(1, min_vt0_rank) :] + kept_virt
            tail.sort(key=lambda x: float(x.get("final_score", 0.0)), reverse=True)
            # Ensure tail scores never exceed protected[-1] (cap BOTH final_score & z_spec!)
            cap_s = float(protected[-1].get("final_score", 0.0)) - 1e-4
            for r in tail:
                if float(r.get("final_score", 0.0)) > cap_s:
                    delta_cap = float(r["final_score"]) - cap_s
                    r["final_score"] = cap_s
                    if "z_spec" in r:
                        r["z_spec"] = float(r["z_spec"]) - delta_cap
            out[mid] = protected + tail
    return out
