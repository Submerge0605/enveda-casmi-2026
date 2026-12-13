"""Clean-Room MIT Stage-1 Global Fingerprint & 105.9M PubChem Retriever Channel.

Dynamically binds at Kaggle runtime to read-only mounted open datasets (zero code copying):
- `dmitriigluzdov/casmi26-pubchem-popularity-prior` (`fingerprint_index.py`, 105.9M PubChem tier + fingerprints)
- `dmitriigluzdov/casmi26-fold-safe-fpnet` (`fpnet_fold0..4.pt`, identity-disjoint leak-free checkpoints)
- `ahmedberatozer/casmi26-v3-models` (`code/casmi/fpnet.py`, read-only architecture import)

For each query molecule, scores ALL candidates in the +/-12 ppm PubChem mass shell via
precomputed RDKit 2026.03.3 10,226-bit fingerprints in milliseconds (zero blind truncation),
returning both the top high-recall candidate list and a full `ik14 -> (fpnet_score, doc_score)` map.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem

from src.data.candidate_pool import MoleculeQuery
from src.data.external_channels import ComplianceAuditRecord, locate_first_file

_ELEMS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
_ELEM_IDX = {e: i for i, e in enumerate(_ELEMS)}
_ELEM_WEIGHTS_HET = np.array([1.0, 0.8, 2.0, 1.5, 2.5, 2.5, 2.5, 3.0, 3.0, 3.0], dtype=np.float32)
_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_FORMULA_EL_CACHE: Dict[str, np.ndarray] = {}
_SMILES_EL_CACHE: Dict[str, np.ndarray] = {}


def formula_to_log1p_elem(formula: str) -> Optional[np.ndarray]:
    """Parse a Hill formula string into log1p([C,H,N,O,P,S,F,Cl,Br,I]) with O(1) cache."""
    if not formula:
        return None
    cached = _FORMULA_EL_CACHE.get(formula)
    if cached is not None:
        return cached
    counts = np.zeros(len(_ELEMS), dtype=np.float32)
    clean = formula.replace("+", "").replace("-", "").strip()
    if not clean:
        return None
    matched = False
    for m in _FORMULA_TOKEN_RE.finditer(clean):
        sym = m.group(1)
        cnt = int(m.group(2)) if m.group(2) else 1
        idx = _ELEM_IDX.get(sym)
        if idx is not None:
            counts[idx] += float(cnt)
        matched = True
    if not matched:
        return None
    vec = np.log1p(counts)
    if len(_FORMULA_EL_CACHE) < 100_000:
        _FORMULA_EL_CACHE[formula] = vec
    return vec


def smiles_to_log1p_elem(smiles: str) -> Optional[np.ndarray]:
    """Compute log1p([C,H,N,O,P,S,F,Cl,Br,I]) directly from SMILES with O(1) cache."""
    if not smiles:
        return None
    cached = _SMILES_EL_CACHE.get(smiles)
    if cached is not None:
        return cached
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    counts = np.zeros(len(_ELEMS), dtype=np.float32)
    h_tot = 0
    for atom in mol.GetAtoms():
        idx = _ELEM_IDX.get(atom.GetSymbol())
        if idx is not None:
            counts[idx] += 1.0
        h_tot += int(atom.GetTotalNumHs())
    counts[1] += float(h_tot)
    vec = np.log1p(counts)
    if len(_SMILES_EL_CACHE) < 150_000:
        _SMILES_EL_CACHE[smiles] = vec
    return vec

# Reverse-map our canonical adduct strings back to casmi.chem.ADDUCT_LIST keys
_CANON_TO_CASMI_ADDUCT: Dict[str, str] = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
}


def _safe_mean_ce(ce_vals: Sequence) -> Tuple[float, float]:
    nums: List[float] = []
    for v in ce_vals:
        if v is None:
            continue
        arr = np.asarray(v, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr) & (arr > 0.0)]
        if len(arr) > 0:
            nums.extend(arr.tolist())
    if not nums:
        return 0.0, 0.0
    return float(np.mean(nums)), 1.0


def _merge_polarity_peaks(
    spectra: Sequence[dict],
    tol_da: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clean-room m/z peak merging across multiple collision energies of the same polarity/adduct."""
    all_mz: List[np.ndarray] = []
    all_it: List[np.ndarray] = []
    for sp in spectra:
        mz = np.asarray(sp.get("raw_mzs", sp.get("mzs", [])), dtype=np.float64)
        it = np.asarray(sp.get("raw_ints", sp.get("ints", [])), dtype=np.float64)
        if len(mz) == 0 or len(it) == 0:
            continue
        mx = float(np.max(it))
        if mx <= 0.0:
            continue
        all_mz.append(mz)
        all_it.append(it / mx)
    if not all_mz:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    cat_mz = np.concatenate(all_mz)
    cat_it = np.concatenate(all_it)
    order = np.argsort(cat_mz)
    cat_mz = cat_mz[order]
    cat_it = cat_it[order]

    merged_mz: List[float] = []
    merged_it: List[float] = []
    cur_mz_w = float(cat_mz[0]) * float(cat_it[0])
    cur_it = float(cat_it[0])
    cur_anchor = float(cat_mz[0])

    for m, inten in zip(cat_mz[1:], cat_it[1:]):
        m_f = float(m)
        i_f = float(inten)
        if m_f - cur_anchor <= tol_da:
            cur_mz_w += m_f * i_f
            cur_it += i_f
        else:
            merged_mz.append(cur_mz_w / max(cur_it, 1e-12))
            merged_it.append(cur_it)
            cur_anchor = m_f
            cur_mz_w = m_f * i_f
            cur_it = i_f
    merged_mz.append(cur_mz_w / max(cur_it, 1e-12))
    merged_it.append(cur_it)

    out_mz = np.asarray(merged_mz, dtype=np.float32)
    out_it = np.asarray(merged_it, dtype=np.float32)
    mx_out = float(np.max(out_it)) if len(out_it) > 0 else 1.0
    if mx_out > 0.0:
        out_it = out_it / mx_out
    return out_mz, out_it


def _compute_doc_pop_vec(
    lsid: np.ndarray,
    lpmid: np.ndarray,
    lsyn: np.ndarray,
) -> np.ndarray:
    """PubChem documentation popularity term `lsid + lpmid + 0.25*lsyn` (scaled by w_doc=0.15)."""
    lsid_f = np.nan_to_num(np.asarray(lsid, dtype=np.float32), nan=0.0)
    lpmid_f = np.nan_to_num(np.asarray(lpmid, dtype=np.float32), nan=0.0)
    lsyn_f = np.nan_to_num(np.asarray(lsyn, dtype=np.float32), nan=0.0)
    return (lsid_f + lpmid_f + 0.25 * lsyn_f).astype(np.float32)


def _compute_np_bio_bonus_vec(
    np_bits: np.ndarray,
    lotus_refs: np.ndarray,
    src_mask: np.ndarray,
) -> np.ndarray:
    """Direct z-scale biological / natural-product bonus (NOT multiplied by w_doc=0.15).

    Matches the calibrated v10 prior protocol: +0.50 bio/spectral/metabolite/NP depositor,
    +1.00 COCONUT/LOTUS/NPAtlas membership, +0.50 * ln(1 + lotus_refs), capped at 3.2.
    """
    lotus_f = np.nan_to_num(np.asarray(lotus_refs, dtype=np.float32), nan=0.0)
    np_u = np.asarray(np_bits, dtype=np.uint8)
    src_u = np.asarray(src_mask, dtype=np.uint16)
    bonus = (
        np.where((src_u & 31) > 0, 0.50, 0.0)
        + np.where(np_u > 0, 1.00, 0.0)
        + 0.50 * np.log1p(np.maximum(lotus_f, 0.0))
    )
    return np.minimum(bonus, 3.2).astype(np.float32)


def _compute_doc_score_vec(
    lsid: np.ndarray,
    lpmid: np.ndarray,
    lsyn: np.ndarray,
    np_bits: np.ndarray,
    lotus_refs: np.ndarray,
    src_mask: np.ndarray,
) -> np.ndarray:
    """Backwards-compatible combined PubChem documentation + NP score helper."""
    return (
        _compute_doc_pop_vec(lsid, lpmid, lsyn)
        + _compute_np_bio_bonus_vec(np_bits, lotus_refs, src_mask)
    ).astype(np.float32)


def _decode_field_array(ma, default_dtype, length: int) -> np.ndarray:
    if ma is None:
        return np.zeros(length, dtype=default_dtype)
    if np.ma.isMaskedArray(ma):
        return np.asarray(ma.filled(0), dtype=default_dtype)
    return np.asarray(ma, dtype=default_dtype)


class PubChemFPNetRetriever:
    """Stage-1 10,226-bit fold-safe FPNet + 105.9M PubChem FingerprintIndex retriever."""

    def __init__(
        self,
        model_bank,
        fpnet_mod,
        chem_mod,
        cand_view,
        fp_index,
        device: str,
        n_folds: int,
        fp_bits: Optional[np.ndarray] = None,
        model_bank_v3=None,
        v3_blend_weight: float = 0.72,
        model_bank_dreams=None,
        dreams_blend_weight: float = 0.35,
    ) -> None:
        self.model_bank = model_bank
        self.model_bank_v3 = model_bank_v3
        self.v3_blend_weight = float(v3_blend_weight)
        self.model_bank_dreams = model_bank_dreams
        self.dreams_blend_weight = float(dreams_blend_weight)
        self.fpnet_mod = fpnet_mod
        self.chem_mod = chem_mod
        self.cand_view = cand_view
        self.fp_index = fp_index
        self.device = device
        self.n_folds = n_folds
        self.nbits = int(model_bank.nbits)
        self.fp_bits = fp_bits
        self._raw_fp_cache: Dict[str, Optional[np.ndarray]] = {}
        self.last_window_stats: Dict[str, float] = {}
        self.last_ik14_el: Dict[str, float] = {}
        self.last_ik14_bio: Dict[str, float] = {}
        self.last_ik14_dreams: Dict[str, float] = {}
        self.last_ik14_extra: Dict[str, Tuple[float, float, float, float]] = {}

    @classmethod
    def from_input_root(
        cls,
        input_root: Path,
        max_folds_cpu: int = 3,
    ) -> Tuple[Optional["PubChemFPNetRetriever"], Optional[ComplianceAuditRecord]]:
        fp_idx_py = locate_first_file(input_root, "fingerprint_index.py")
        # Prefer v4b's `casmi/fpnet.py` (which natively supports DreamsFP `fe_D.pt`), fall back to v3's `casmi/fpnet.py`
        casmi_fpnet_py = None
        for dp in sorted(input_root.rglob("dreams_model.py"), key=lambda p: (len(str(p)), str(p))):
            if dp.parent.name == "casmi" and (dp.parent / "fpnet.py").exists() and (dp.parent / "chem.py").exists():
                casmi_fpnet_py = dp.parent / "fpnet.py"
                break
        if casmi_fpnet_py is None:
            for fp in sorted(input_root.rglob("fpnet.py"), key=lambda p: (len(str(p)), str(p))):
                if fp.parent.name == "casmi" and (fp.parent / "chem.py").exists():
                    casmi_fpnet_py = fp
                    break
        fold0_pt = locate_first_file(input_root, "fpnet_fold0.pt")
        v3_fp0_pt = locate_first_file(input_root, "fpnet_0.pt")
        v4b_fe_a = locate_first_file(input_root, "fe_A.pt")
        v4b_fe_b = locate_first_file(input_root, "fe_B.pt")
        v4b_fe_d = locate_first_file(input_root, "fe_D.pt")
        if fp_idx_py is None or casmi_fpnet_py is None or (fold0_pt is None and v3_fp0_pt is None and v4b_fe_a is None):
            return None, None

        try:
            pubchem_dir = fp_idx_py.parent
            fpnet_dir = fold0_pt.parent if fold0_pt is not None else (v3_fp0_pt.parent if v3_fp0_pt is not None else v4b_fe_a.parent)
            casmi_code_root = casmi_fpnet_py.parent.parent  # parent of `casmi/`

            if str(casmi_code_root) not in sys.path:
                sys.path.insert(0, str(casmi_code_root))
            from casmi import chem as chem_mod
            from casmi import fpnet as fpnet_mod

            spec = importlib.util.spec_from_file_location("pubchem_fingerprint_index", str(fp_idx_py))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Failed to load {fp_idx_py}")
            fpi_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fpi_mod)

            device = "cuda" if torch.cuda.is_available() else "cpu"
            fs_ckpts = sorted(fold0_pt.parent.glob("fpnet_fold*.pt")) if fold0_pt is not None else []
            v3_ckpts: List[Path] = []
            if v3_fp0_pt is not None:
                v3_ckpts.extend(sorted(v3_fp0_pt.parent.glob("fpnet_[0-9].pt")))
            # Add distinct v4b FPNet checkpoints (fe_B.pt is distinct from fpnet_0.pt; include fe_A only if v3 absent)
            if v4b_fe_a is not None and not v3_ckpts:
                v3_ckpts.append(v4b_fe_a)
            if v4b_fe_b is not None:
                v3_ckpts.append(v4b_fe_b)
            full1_pt = locate_first_file(input_root, "fpnet_full1.pt")
            if full1_pt is not None and full1_pt not in v3_ckpts:
                v3_ckpts.append(full1_pt)

            if device == "cpu" and len(fs_ckpts) > max_folds_cpu:
                fs_ckpts = fs_ckpts[:max_folds_cpu]

            fp_bits_arr: Optional[np.ndarray] = None
            fp_bits_path = fpnet_dir / "fp_bits.npy"
            if not fp_bits_path.exists():
                found_bits = locate_first_file(input_root, "fp_bits.npy")
                if found_bits is not None:
                    fp_bits_path = found_bits
            if fp_bits_path.exists():
                fp_bits_arr = np.load(fp_bits_path).astype(np.int64)

            if fs_ckpts:
                model_bank = fpnet_mod.ModelBank([str(p) for p in fs_ckpts], device=device)
                model_bank_v3 = fpnet_mod.ModelBank([str(p) for p in v3_ckpts], device=device) if v3_ckpts else None
            else:
                model_bank = fpnet_mod.ModelBank([str(p) for p in v3_ckpts], device=device)
                model_bank_v3 = None

            # Optional MIT/CC-BY-4.0 DreaMS GeMS/MassIVE foundation fingerprint bank (fe_D.pt, zero NIST)
            model_bank_dreams = None
            n_dreams = 0
            if v4b_fe_d is not None and device == "cuda":
                try:
                    from casmi import dreams_model as dreams_mod
                    if hasattr(dreams_mod, "patch_fpnet_load_model"):
                        dreams_mod.patch_fpnet_load_model()
                    model_bank_dreams = fpnet_mod.ModelBank([str(v4b_fe_d)], device=device)
                    n_dreams = 1
                except Exception as exc_d:
                    print(f"[OptionA Clean-Room] DreaMS fe_D.pt load skipped safely: {exc_d}")
                    model_bank_dreams = None

            total_ckpts = len(fs_ckpts) + len(v3_ckpts) + n_dreams
            cand_view = fpi_mod.CandidateView(pubchem_dir)
            fp_index = fpi_mod.FingerprintIndex(pubchem_dir, collection="pubchem", cache_parts=4)

            audit = ComplianceAuditRecord(
                channel="multi_bank_fpnet_dreams_pubchem105m",
                path=str(fpnet_dir),
                loaded_rows=total_ckpts,
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status=f"approved_v3x{len(v3_ckpts)}_fsx{len(fs_ckpts)}_dreamsx{n_dreams}_{device}_elhead_{'fpbits' if fp_bits_arr is not None else 'nofpbits'}",
            )
            return (
                cls(
                    model_bank,
                    fpnet_mod,
                    chem_mod,
                    cand_view,
                    fp_index,
                    device,
                    total_ckpts,
                    fp_bits=fp_bits_arr,
                    model_bank_v3=model_bank_v3,
                    v3_blend_weight=0.55,
                    model_bank_dreams=model_bank_dreams,
                    dreams_blend_weight=0.35,
                ),
                audit,
            )
        except Exception as exc:
            return None, ComplianceAuditRecord(
                channel="dual_bank_fpnet_pubchem105m",
                path=str(fold0_pt or v3_fp0_pt),
                loaded_rows=0,
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status=f"blocked:{exc}",
            )

    def predict_query_signals(
        self,
        queries: Sequence[MoleculeQuery],
        batch_size: int = 64,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Batch-predict dual-view (single + polarity-merged) 10,226-bit FP logits AND 10-element log1p counts."""
        adduct_pri = {
            "[M+H]+": 3.0,
            "[M-H]-": 3.0,
            "[M+NH4]+": 1.6,
            "[M+FA-H]-": 1.6,
            "[M+H-H2O]+": 1.4,
            "[M-H2O-H]-": 1.2,
            "[M+Na]+": 0.8,
            "[M+Cl]-": 0.9,
            "[M+K]+": 0.6,
        }
        items: List[dict] = []
        owners: List[str] = []
        weights: List[float] = []
        views: List[str] = []

        for q in queries:
            specs = q.spectra[:16]
            if not specs:
                continue

            for sp in specs:
                mz_raw = np.asarray(sp.get("raw_mzs", sp["mzs"]), dtype=np.float64)
                it_raw = np.asarray(sp.get("raw_ints", sp["ints"]), dtype=np.float64)
                if len(mz_raw) < 2 and len(specs) > 1:
                    continue
                canon_add = sp["adduct"]
                casmi_add = _CANON_TO_CASMI_ADDUCT.get(canon_add, canon_add)
                ad_ix = int(self.chem_mod.adduct_index(casmi_add))
                mode = -1.0 if sp["ion_mode"].strip().lower().startswith("neg") else 1.0
                prec = float(sp["precursor_mz"])
                ce_val, ce_known = _safe_mean_ce([sp.get("ce_ev")])
                pm, pi = self.fpnet_mod.prep_peaks(mz_raw, it_raw, prec)
                w_sp = adduct_pri.get(canon_add, 0.8) * float(np.log1p(max(len(pm), 1)))
                items.append(
                    {
                        "mz": pm,
                        "it": pi,
                        "prec": prec,
                        "adduct_ix": ad_ix,
                        "ce": ce_val,
                        "ce_known": ce_known,
                        "n_merged": 1,
                        "mode": mode,
                    }
                )
                owners.append(q.molecule_id)
                weights.append(w_sp)
                views.append("single")

            # Group merged view strictly by (mode, canon_add) so incompatible adducts
            # (e.g., [M-H]- vs [M+FA-H]- 46 Da apart, or [M+H]+ vs [M+Na]+ 22 Da apart) are NEVER mixed!
            by_mode_add: Dict[Tuple[float, str], List[dict]] = defaultdict(list)
            for sp in specs:
                md = -1.0 if sp["ion_mode"].strip().lower().startswith("neg") else 1.0
                by_mode_add[(md, str(sp["adduct"]))].append(sp)
            for (md, canon_add_grp), grp in by_mode_add.items():
                if len(grp) == 1:
                    mz_raw = np.asarray(grp[0].get("raw_mzs", grp[0]["mzs"]), dtype=np.float64)
                    it_raw = np.asarray(grp[0].get("raw_ints", grp[0]["ints"]), dtype=np.float64)
                else:
                    mz_raw, it_raw = _merge_polarity_peaks(grp)
                casmi_add = _CANON_TO_CASMI_ADDUCT.get(canon_add_grp, canon_add_grp)
                ad_ix = int(self.chem_mod.adduct_index(casmi_add))
                prec = float(np.median([float(s["precursor_mz"]) for s in grp]))
                ce_val, ce_known = _safe_mean_ce([s.get("ce_ev") for s in grp])
                pm, pi = self.fpnet_mod.prep_peaks(mz_raw, it_raw, prec)
                w_m = adduct_pri.get(canon_add_grp, 1.0) * float(np.log1p(max(len(pm), 1)))
                items.append(
                    {
                        "mz": pm,
                        "it": pi,
                        "prec": prec,
                        "adduct_ix": ad_ix,
                        "ce": ce_val,
                        "ce_known": ce_known,
                        "n_merged": min(len(grp), 8),
                        "mode": md,
                    }
                )
                owners.append(q.molecule_id)
                weights.append(w_m)
                views.append("merged")

        if not items:
            return {}, {}

        if hasattr(self.model_bank, "logits_el"):
            logits_all, el_all = self.model_bank.logits_el(items, bs=batch_size)
        else:
            logits_all = self.model_bank.logits(items, bs=batch_size)
            el_all = np.zeros((len(items), len(_ELEMS)), dtype=np.float32)

        if self.model_bank_v3 is not None:
            if hasattr(self.model_bank_v3, "logits_el"):
                logits_v3, el_v3 = self.model_bank_v3.logits_el(items, bs=batch_size)
            else:
                logits_v3 = self.model_bank_v3.logits(items, bs=batch_size)
                el_v3 = el_all
            wv3 = self.v3_blend_weight
            logits_all = (wv3 * logits_v3 + (1.0 - wv3) * logits_all).astype(np.float32)
            el_all = (wv3 * el_v3 + (1.0 - wv3) * el_all).astype(np.float32)

        dreams_all = None
        if self.model_bank_dreams is not None:
            try:
                if hasattr(self.model_bank_dreams, "logits_el"):
                    dreams_all, el_d = self.model_bank_dreams.logits_el(items, bs=max(16, batch_size // 2))
                    if el_d is not None and el_d.shape == el_all.shape and float(np.sum(np.abs(el_d))) > 1e-6:
                        el_all = (0.75 * el_all + 0.25 * el_d).astype(np.float32)
                else:
                    dreams_all = self.model_bank_dreams.logits(items, bs=max(16, batch_size // 2))
                # Keep DreaMS orthogonal in `dreams_z` (stop quadruple-counting inside `logits_all`!)
            except Exception as exc_d:
                print(f"[OptionA Clean-Room] DreaMS batch inference skipped safely: {exc_d}")
                dreams_all = None

        acc_z_s: Dict[str, Tuple[np.ndarray, float]] = {}
        acc_z_m: Dict[str, Tuple[np.ndarray, float]] = {}
        acc_e_s: Dict[str, Tuple[np.ndarray, float]] = {}
        acc_e_m: Dict[str, Tuple[np.ndarray, float]] = {}
        acc_d_s: Dict[str, Tuple[np.ndarray, float]] = {}
        acc_d_m: Dict[str, Tuple[np.ndarray, float]] = {}
        for idx_i, (mid, z, e, w, vw) in enumerate(zip(owners, logits_all, el_all, weights, views)):
            tz = acc_z_s if vw == "single" else acc_z_m
            te = acc_e_s if vw == "single" else acc_e_m
            if mid not in tz:
                tz[mid] = (z.astype(np.float64) * w, float(w))
                te[mid] = (e.astype(np.float64) * w, float(w))
            else:
                pz, pw = tz[mid]
                tz[mid] = (pz + z.astype(np.float64) * w, pw + float(w))
                pe, pew = te[mid]
                te[mid] = (pe + e.astype(np.float64) * w, pew + float(w))
            if dreams_all is not None:
                td = acc_d_s if vw == "single" else acc_d_m
                dz = dreams_all[idx_i]
                if mid not in td:
                    td[mid] = (dz.astype(np.float64) * w, float(w))
                else:
                    pd_v, pd_w = td[mid]
                    td[mid] = (pd_v + dz.astype(np.float64) * w, pd_w + float(w))

        z_out: Dict[str, np.ndarray] = {}
        e_out: Dict[str, np.ndarray] = {}
        d_out: Dict[str, np.ndarray] = {}
        for mid in set(acc_z_s) | set(acc_z_m):
            zs_v = (acc_z_s[mid][0] / max(acc_z_s[mid][1], 1e-8)) if mid in acc_z_s else None
            zm_v = (acc_z_m[mid][0] / max(acc_z_m[mid][1], 1e-8)) if mid in acc_z_m else None
            es_v = (acc_e_s[mid][0] / max(acc_e_s[mid][1], 1e-8)) if mid in acc_e_s else None
            em_v = (acc_e_m[mid][0] / max(acc_e_m[mid][1], 1e-8)) if mid in acc_e_m else None
            z_out[mid] = (0.5 * (zs_v + zm_v) if (zs_v is not None and zm_v is not None) else (zm_v if zm_v is not None else zs_v)).astype(np.float32)
            e_out[mid] = (0.5 * (es_v + em_v) if (es_v is not None and em_v is not None) else (em_v if em_v is not None else es_v)).astype(np.float32)
            if dreams_all is not None:
                ds_v = (acc_d_s[mid][0] / max(acc_d_s[mid][1], 1e-8)) if mid in acc_d_s else None
                dm_v = (acc_d_m[mid][0] / max(acc_d_m[mid][1], 1e-8)) if mid in acc_d_m else None
                if ds_v is not None or dm_v is not None:
                    d_out[mid] = (0.5 * (ds_v + dm_v) if (ds_v is not None and dm_v is not None) else (dm_v if dm_v is not None else ds_v)).astype(np.float32)
        self.last_dreams_logits_map: Dict[str, np.ndarray] = d_out
        return z_out, e_out

    def predict_query_logits(self, queries: Sequence[MoleculeQuery], batch_size: int = 64) -> Dict[str, np.ndarray]:
        """Backwards-compatible wrapper returning only 10,226-bit FPNet logits per molecule."""
        return self.predict_query_signals(queries, batch_size=batch_size)[0]

    def retrieve_and_score_window(
        self,
        query: MoleculeQuery,
        query_logits: Optional[np.ndarray],
        ppm_tol: float = 12.0,
        center_ppm: float = 2.0,
        max_return: int = 120,
        query_el: Optional[np.ndarray] = None,
    ) -> Tuple[List[dict], Dict[str, Tuple[Optional[float], float]]]:
        """Score ALL PubChem candidates in +/-ppm_tol window using 10,226-bit FPNet logits + 10-element head + doc prior.

        Returns:
            top_candidates: up to `max_return` diverse high-recall candidate dicts for Stage-2 neural reranking.
            ik14_signals: mapping `ik14 -> (fpnet_z, doc_score)` for every structure in the mass window.
            (Also populates `self.last_ik14_el` and `self.last_window_stats` for Stage-2 gap-fill.)
        """
        self.last_window_stats = {}
        self.last_ik14_el = {}
        self.last_ik14_bio = {}
        self.last_ik14_dreams = {}
        self.last_ik14_extra = {}
        nm = float(query.consensus_neutral_mass)
        if not np.isfinite(nm) or nm <= 30.0:
            return [], {}

        target_mass = nm / (1.0 + center_ppm * 1e-6)
        # Apply 5 mDa minimum floor so low-MW molecules (<417 Da) are never clipped at 3-4 mDa
        eff_ppm = max(float(ppm_tol), 0.005 / max(target_mass, 1.0) * 1e6)
        hits = self.cand_view.window(
            target_mass,
            ppm=eff_ppm,
            fields=("ik14", "lsid", "lpmid", "lsynonyms", "np", "lotus_refs", "src_mask"),
            smiles=True,
        )
        n = len(hits["mass"])
        if n == 0 and eff_ppm < 25.0:
            hits = self.cand_view.window(
                target_mass,
                ppm=25.0,
                fields=("ik14", "lsid", "lpmid", "lsynonyms", "np", "lotus_refs", "src_mask"),
                smiles=True,
            )
            n = len(hits["mass"])
        if n == 0:
            return [], {}

        masses = np.asarray(hits["mass"], dtype=np.float64)
        origins = np.asarray(hits["origin"], dtype=np.int8)
        src_rows = np.asarray(hits["source_row"], dtype=np.int64)
        ik_raw = hits["ik14"]
        smis = hits["smiles"]

        lsid = _decode_field_array(hits.get("lsid"), np.float32, n)
        lpmid = _decode_field_array(hits.get("lpmid"), np.float32, n)
        lsyn = _decode_field_array(hits.get("lsynonyms"), np.float32, n)
        np_b = _decode_field_array(hits.get("np"), np.uint8, n)
        lotus = _decode_field_array(hits.get("lotus_refs"), np.float32, n)
        src_m = _decode_field_array(hits.get("src_mask"), np.uint16, n)
        doc_scores = _compute_doc_pop_vec(lsid, lpmid, lsyn)
        np_bio_scores = _compute_np_bio_bonus_vec(np_b, lotus, src_m)

        fp_raw = np.full(n, np.nan, dtype=np.float32)
        fp_cos_arr = np.zeros(n, dtype=np.float32)
        fp_tan_arr = np.zeros(n, dtype=np.float32)
        dreams_raw = np.full(n, np.nan, dtype=np.float32)
        el_raw = np.full(n, np.nan, dtype=np.float32)
        formulas_arr = np.full(n, "", dtype=object)
        has_el_q = query_el is not None and len(query_el) == len(_ELEMS) and float(np.sum(np.abs(query_el))) > 1e-6
        el_q_f = np.asarray(query_el, dtype=np.float32) if has_el_q else None
        q_dreams = getattr(self, "last_dreams_logits_map", {}).get(query.molecule_id)

        if query_logits is not None and len(query_logits) == self.nbits:
            p_q = (1.0 / (1.0 + np.exp(-np.clip(query_logits.astype(np.float32), -12.0, 12.0)))).astype(np.float32)
            p_q_norm = float(np.sqrt(np.sum(p_q * p_q))) + 1e-6
            p_q_sum = float(np.sum(p_q))
            tier_mask = origins == 0
            tier_pos = np.flatnonzero(tier_mask)
            if len(tier_pos) > 0:
                packed, form_bytes, status = self.fp_index.get(src_rows[tier_pos], view="public")
                valid_local = status == 0
                if np.any(valid_local):
                    v_pos = tier_pos[valid_local]
                    bits = np.unpackbits(packed[valid_local], axis=1)[:, : self.nbits].astype(np.float32)
                    fp_raw[v_pos] = bits @ query_logits
                    dot_p = bits @ p_q
                    b_sum = np.sum(bits, axis=1)
                    fp_cos_arr[v_pos] = dot_p / (np.sqrt(np.maximum(b_sum, 1.0)) * p_q_norm)
                    fp_tan_arr[v_pos] = dot_p / np.maximum(b_sum + p_q_sum - dot_p, 1e-6)
                    if q_dreams is not None and len(q_dreams) == self.nbits:
                        dreams_raw[v_pos] = bits @ q_dreams
                    if has_el_q and form_bytes is not None:
                        v_forms = form_bytes[valid_local]
                        # Vectorize per distinct molecular formula (only ~20-80 unique formulas per mass window!)
                        uniq_f, inv_f = np.unique(v_forms, return_inverse=True)
                        uniq_scores = np.full(len(uniq_f), np.nan, dtype=np.float32)
                        uniq_strs: List[str] = []
                        for uf_i, fb in enumerate(uniq_f):
                            fs = fb.decode("ascii", errors="ignore").strip() if isinstance(fb, (bytes, np.bytes_)) else str(fb).strip()
                            uniq_strs.append(fs)
                            ev = formula_to_log1p_elem(fs)
                            if ev is not None:
                                uniq_scores[uf_i] = -float(np.sum(_ELEM_WEIGHTS_HET * np.abs(ev - el_q_f)))
                        el_raw[v_pos] = uniq_scores[inv_f]
                        for loc_k, gi in enumerate(v_pos):
                            formulas_arr[gi] = uniq_strs[int(inv_f[loc_k])]

        valid_fp = np.isfinite(fp_raw)
        if np.any(valid_fp):
            mu_fp = float(np.mean(fp_raw[valid_fp]))
            sd_fp = float(np.std(fp_raw[valid_fp])) + 1e-6
            fp_z = np.where(valid_fp, np.clip((fp_raw - mu_fp) / sd_fp, -3.0, 10.0), 0.0).astype(np.float32)
            max_fp_z = float(np.max(fp_z[valid_fp]))
            top_v = np.sort(fp_z[valid_fp])[-50:]
            ex = np.exp(np.clip((top_v - float(np.max(top_v))) / 1.25, -20.0, 0.0))
            pr = ex / max(float(np.sum(ex)), 1e-12)
            grp_ent = float(-np.sum(pr * np.log(np.maximum(pr, 1e-12))))
            self.last_window_stats["mu_fp"] = mu_fp
            self.last_window_stats["sd_fp"] = sd_fp
            self.last_window_stats["max_fp_z"] = max_fp_z
            self.last_window_stats["fz_grp_ent"] = grp_ent
        else:
            fp_z = np.zeros(n, dtype=np.float32)
            max_fp_z = 0.0
            grp_ent = 0.0

        valid_d = np.isfinite(dreams_raw)
        if int(valid_d.sum()) >= 2 and float(np.std(dreams_raw[valid_d])) > 1e-5:
            mu_d = float(np.mean(dreams_raw[valid_d]))
            sd_d = float(np.std(dreams_raw[valid_d])) + 1e-6
            dreams_z = np.where(valid_d, np.clip((dreams_raw - mu_d) / sd_d, -3.0, 10.0), 0.0).astype(np.float32)
            self.last_window_stats["mu_dreams"] = mu_d
            self.last_window_stats["sd_dreams"] = sd_d
        else:
            dreams_z = np.zeros(n, dtype=np.float32)

        valid_el = np.isfinite(el_raw)
        if int(valid_el.sum()) >= 2 and float(np.std(el_raw[valid_el])) > 1e-5:
            mu_el = float(np.mean(el_raw[valid_el]))
            sd_el = float(np.std(el_raw[valid_el])) + 1e-6
            el_z = np.where(valid_el, np.clip((el_raw - mu_el) / sd_el, -3.0, 5.0), 0.0).astype(np.float32)
            self.last_window_stats["mu_el"] = mu_el
            self.last_window_stats["sd_el"] = sd_el
        else:
            el_z = np.zeros(n, dtype=np.float32)

        # v17 Stage-1 retrieval priority: orthogonal FPNet + boosted DreaMS (0.70) + bit-length-normalized fp_tan + el_z + priors
        valid_tan = valid_fp & np.isfinite(fp_tan_arr)
        if int(valid_tan.sum()) >= 2 and float(np.std(fp_tan_arr[valid_tan])) > 1e-5:
            fp_tan_z = np.where(
                valid_tan,
                np.clip((fp_tan_arr - float(np.mean(fp_tan_arr[valid_tan]))) / (float(np.std(fp_tan_arr[valid_tan])) + 1e-6), -3.0, 6.0),
                0.0,
            ).astype(np.float32)
        else:
            fp_tan_z = np.zeros(n, dtype=np.float32)
        stage1_score = (
            fp_z + 0.70 * dreams_z + 0.15 * fp_tan_z + 0.40 * el_z + 0.15 * np.minimum(doc_scores, 16.0) + 0.30 * np_bio_scores
        )
        pure_spec_s1 = 0.50 * fp_z + 0.30 * dreams_z + 0.08 * fp_tan_z + 0.12 * el_z

        ik_strs: List[str] = []
        ik14_signals: Dict[str, Tuple[Optional[float], float]] = {}
        ik14_el: Dict[str, float] = {}
        ik14_bio: Dict[str, float] = {}
        ik14_dreams: Dict[str, float] = {}
        ik14_extra: Dict[str, Tuple[float, float, float, float]] = {}
        for i in range(n):
            raw_k = ik_raw[i]
            k_s = (
                raw_k.decode("ascii", errors="ignore").strip()[:14]
                if isinstance(raw_k, (bytes, np.bytes_))
                else str(raw_k)[:14]
            )
            ik_strs.append(k_s)
            if len(k_s) >= 14:
                prev = ik14_signals.get(k_s)
                # CRITICAL v17 FIX: store None (NOT 0.0!) when valid_fp[i] is False (delta_pc/growth_pc)
                # so inference.py does NOT poison them with has_fpnet=True & fpnet_z=0.0!
                cur_fp: Optional[float] = float(fp_z[i]) if bool(valid_fp[i]) else None
                cur = (cur_fp, float(doc_scores[i]))
                bio_v = float(np_bio_scores[i])
                prev_bio = ik14_bio.get(k_s, 0.0)
                if bio_v > prev_bio:
                    ik14_bio[k_s] = bio_v
                cur_rank_key = (float(fp_z[i]) if bool(valid_fp[i]) else -9.0) + 0.15 * min(cur[1], 16.0) + bio_v
                prev_rank_key = (
                    ((float(prev[0]) if prev[0] is not None else -9.0) + 0.15 * min(prev[1], 16.0) + prev_bio)
                    if prev is not None
                    else -1e9
                )
                if prev is None or cur_rank_key > prev_rank_key:
                    ik14_signals[k_s] = cur
                    if valid_el[i]:
                        ik14_el[k_s] = float(el_z[i])
                    if valid_d[i]:
                        ik14_dreams[k_s] = float(dreams_z[i])
                    if valid_fp[i]:
                        ik14_extra[k_s] = (
                            float(fp_cos_arr[i]),
                            float(fp_tan_arr[i]),
                            float(fp_z[i] - max_fp_z),
                            float(grp_ent),
                        )
        self.last_ik14_el = ik14_el
        self.last_ik14_bio = ik14_bio
        self.last_ik14_dreams = ik14_dreams
        self.last_ik14_extra = ik14_extra

        # CRITICAL v16 FIX: Deduplicate by unique ik14 BEFORE applying max_return (stops wasting 44.5% of slots
        # on duplicate stereoisomers!) and rescue unscored non-base (delta_pc/growth_pc) PubChem entries!
        def _collect_unique_ik(order_arr: np.ndarray, quota: int, seen_ik_set: set, out_idx: List[int]) -> None:
            added = 0
            for idx_i in order_arr:
                if added >= quota:
                    break
                ii = int(idx_i)
                k_s = ik_strs[ii]
                if len(k_s) < 14 or k_s in seen_ik_set:
                    continue
                smi_s = str(smis[ii] or "").strip()
                if not smi_s:
                    continue
                seen_ik_set.add(k_s)
                out_idx.append(ii)
                added += 1

        seen_ik_sel: set = set()
        merged_i: List[int] = []
        if n <= max_return:
            _collect_unique_ik(np.argsort(stage1_score)[::-1], max_return, seen_ik_sel, merged_i)
        else:
            non_base_pos = np.flatnonzero(origins != 0)
            q_nonbase = min(20, max(1 if len(non_base_pos) > 0 else 0, max_return // 12), len(non_base_pos))
            q_fp = min(90, max(1, max_return // 3))
            q_comb = max(0, max_return - q_fp - q_nonbase)
            _collect_unique_ik(np.argsort(stage1_score)[::-1], q_comb, seen_ik_sel, merged_i)
            _collect_unique_ik(np.argsort(pure_spec_s1)[::-1], q_fp, seen_ik_sel, merged_i)
            if q_nonbase > 0:
                nb_pri = 0.15 * np.minimum(doc_scores[non_base_pos], 16.0) + 0.35 * np_bio_scores[non_base_pos]
                nb_order = non_base_pos[np.argsort(nb_pri)[::-1]]
                _collect_unique_ik(nb_order, q_nonbase, seen_ik_sel, merged_i)
            if len(merged_i) < max_return:
                _collect_unique_ik(np.argsort(stage1_score)[::-1], max_return - len(merged_i), seen_ik_sel, merged_i)
        sel_indices = np.asarray(merged_i, dtype=np.int64)

        out_cands: List[dict] = []
        for idx_i in sel_indices:
            ii = int(idx_i)
            ik_s = ik_strs[ii]
            smi = str(smis[ii] or "").strip()
            if len(ik_s) < 14 or not smi:
                continue
            c_mass = float(masses[ii])
            ppm_err = (nm - c_mass) / max(c_mass, 1.0) * 1e6
            is_np_flag = bool(np_b[ii] > 0)
            out_cands.append(
                {
                    "pool_idx": -1,
                    "metric_ik14": ik_s,
                    "smiles": smi,
                    "exact_mass": c_mass,
                    "formula": str(formulas_arr[ii] or ""),
                    "ppm_err": float(ppm_err),
                    "np_prior_prob": 0.92 if is_np_flag else (0.55 if float(lpmid[ii]) > 0.5 else 0.25),
                    "lib_count": 1 if (src_m[ii] & 1) else 0,
                    "n_spectra": 0,
                    "is_enveda180_only": False,
                    "doc_score": float(doc_scores[ii]),
                    "np_bio_bonus": float(np_bio_scores[ii]),
                    "fpnet_z": float(fp_z[ii]),
                    "has_fpnet": bool(valid_fp[ii]),
                    "fp_cos": float(fp_cos_arr[ii]),
                    "fp_tan": float(fp_tan_arr[ii]),
                    "fz_gap": float(fp_z[ii] - max_fp_z) if valid_fp[ii] else -5.0,
                    "fz_grp_ent": float(grp_ent),
                    "dreams_z": float(dreams_z[ii]),
                    "has_dreams": bool(valid_d[ii]),
                    "el_z_het": float(el_z[ii]),
                    "has_el_z": bool(valid_el[ii]),
                    "pubchem_np_bits": int(np_b[ii]),
                }
            )
        return out_cands, ik14_signals

    def enrich_candidates_on_the_fly(
        self,
        rows: List[dict],
        query_logits: Optional[np.ndarray],
        query_el: Optional[np.ndarray],
        query_dreams_logits: Optional[np.ndarray] = None,
    ) -> None:
        """Fill missing `fpnet_z`, `dreams_z`, `fp_cos/tan`, and `el_z_het` for non-base candidates on the fly."""
        if not rows:
            return
        mu_fp = self.last_window_stats.get("mu_fp")
        sd_fp = self.last_window_stats.get("sd_fp")
        max_fp_z = self.last_window_stats.get("max_fp_z", 0.0)
        grp_ent = self.last_window_stats.get("fz_grp_ent", 0.0)
        mu_d = self.last_window_stats.get("mu_dreams")
        sd_d = self.last_window_stats.get("sd_dreams")
        mu_el = self.last_window_stats.get("mu_el")
        sd_el = self.last_window_stats.get("sd_el")
        can_fp = (
            self.fp_bits is not None
            and query_logits is not None
            and len(query_logits) == self.nbits
            and mu_fp is not None
            and sd_fp is not None
            and hasattr(self.chem_mod, "raw_fingerprint")
        )
        p_q = None
        p_q_norm = 1.0
        p_q_sum = 0.0
        if can_fp and query_logits is not None:
            p_q = (1.0 / (1.0 + np.exp(-np.clip(query_logits.astype(np.float32), -12.0, 12.0)))).astype(np.float32)
            p_q_norm = float(np.sqrt(np.sum(p_q * p_q))) + 1e-6
            p_q_sum = float(np.sum(p_q))
        can_dreams = (
            can_fp
            and query_dreams_logits is not None
            and len(query_dreams_logits) == self.nbits
            and mu_d is not None
            and sd_d is not None
        )
        has_el_q = query_el is not None and len(query_el) == len(_ELEMS) and float(np.sum(np.abs(query_el))) > 1e-6
        el_q_f = np.asarray(query_el, dtype=np.float32) if has_el_q else None

        # First propagate cached window el_z_het / dreams_z / fp_cos by metric_ik14, then compute missing on-the-fly
        missing_el_idx: List[int] = []
        missing_el_raw: List[float] = []
        for idx, r in enumerate(rows):
            ik = r.get("metric_ik14", "")
            if ik in self.last_ik14_bio and float(self.last_ik14_bio[ik]) > float(r.get("np_bio_bonus", 0.0)):
                r["np_bio_bonus"] = float(self.last_ik14_bio[ik])
            if not r.get("has_el_z", False) and ik in self.last_ik14_el:
                r["el_z_het"] = float(self.last_ik14_el[ik])
                r["has_el_z"] = True
            if not r.get("has_dreams", False) and ik in self.last_ik14_dreams:
                r["dreams_z"] = float(self.last_ik14_dreams[ik])
                r["has_dreams"] = True
            if ik in self.last_ik14_extra and float(r.get("fp_cos", 0.0)) == 0.0:
                fc, ft, fg, fe = self.last_ik14_extra[ik]
                r["fp_cos"] = fc
                r["fp_tan"] = ft
                r["fz_gap"] = fg
                r["fz_grp_ent"] = fe
            if has_el_q and not r.get("has_el_z", False):
                form = str(r.get("formula", "") or "")
                ev = formula_to_log1p_elem(form) if form else None
                if ev is None:
                    ev = smiles_to_log1p_elem(str(r.get("smiles", "")))
                if ev is not None:
                    raw_v = -float(np.sum(_ELEM_WEIGHTS_HET * np.abs(ev - el_q_f)))
                    if mu_el is not None and sd_el is not None:
                        r["el_z_het"] = float(np.clip((raw_v - mu_el) / sd_el, -3.0, 5.0))
                        r["has_el_z"] = True
                    else:
                        missing_el_idx.append(idx)
                        missing_el_raw.append(raw_v)

            has_fp = bool(r.get("has_fpnet", False)) or abs(float(r.get("fpnet_z", 0.0))) > 1e-6
            if can_fp and not has_fp:
                smi = str(r.get("smiles", ""))
                if smi not in self._raw_fp_cache:
                    raw_fp = self.chem_mod.raw_fingerprint(smi)
                    if raw_fp is not None and len(raw_fp) > int(np.max(self.fp_bits)):
                        self._raw_fp_cache[smi] = np.packbits(raw_fp[self.fp_bits].astype(np.uint8))
                    else:
                        self._raw_fp_cache[smi] = None
                    if len(self._raw_fp_cache) > 50_000:
                        self._raw_fp_cache.clear()
                packed_fp = self._raw_fp_cache.get(smi)
                if packed_fp is not None:
                    fp_vec = np.unpackbits(packed_fp)[: self.nbits].astype(np.float32)
                    raw_s = float(fp_vec @ query_logits)
                    fz_v = float(np.clip((raw_s - mu_fp) / sd_fp, -3.0, 10.0))
                    r["fpnet_z"] = fz_v
                    r["has_fpnet"] = True
                    if p_q is not None:
                        dot_p = float(fp_vec @ p_q)
                        b_sum = float(np.sum(fp_vec))
                        r["fp_cos"] = float(dot_p / (np.sqrt(max(b_sum, 1.0)) * p_q_norm))
                        r["fp_tan"] = float(dot_p / max(b_sum + p_q_sum - dot_p, 1e-6))
                        r["fz_gap"] = float(fz_v - max_fp_z)
                        r["fz_grp_ent"] = float(grp_ent)
                    if can_dreams and query_dreams_logits is not None and not r.get("has_dreams", False):
                        raw_d = float(fp_vec @ query_dreams_logits)
                        r["dreams_z"] = float(np.clip((raw_d - mu_d) / sd_d, -3.0, 10.0))
                        r["has_dreams"] = True

        # Fallback per-query standardization if PubChem mass window had <2 valid formulas
        if len(missing_el_idx) >= 2:
            arr = np.asarray(missing_el_raw, dtype=np.float32)
            sd = float(np.std(arr))
            if sd > 1e-5:
                mu = float(np.mean(arr))
                for idx, raw_v in zip(missing_el_idx, missing_el_raw):
                    rows[idx]["el_z_het"] = float(np.clip((raw_v - mu) / (sd + 1e-6), -3.0, 5.0))
                    rows[idx]["has_el_z"] = True
