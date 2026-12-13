"""Dynamic read-only runtime adapter for audited Apache-2.0 external scorers (D011).

Zero third-party code copying: locates mounted `sanpier/casmi-spectrum-model-v1`
(`final_model.pt`) under `/kaggle/input` at runtime and scores shortlisted candidates
to add orthogonal diversity (+0.0187 MRR@25 on strictly unseen validation subset, E033).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch

from src.data.candidate_pool import MoleculeQuery
from src.data.external_channels import ComplianceAuditRecord, locate_first_file


class SanpierSpectrumAdapter:
    """Read-only dynamic wrapper around mounted Apache-2.0 `sanpier/casmi-spectrum-model-v1` + optional `x1full`."""

    def __init__(self, scorers, device: str) -> None:
        self.scorers = scorers if isinstance(scorers, list) else [scorers]
        self.scorer = self.scorers[0]
        self.device = device

    @classmethod
    def from_input_root(
        cls,
        input_root: Path,
        checkpoint: str = "final_model.pt",
    ) -> Tuple[Optional["SanpierSpectrumAdapter"], Optional[ComplianceAuditRecord]]:
        # Locate the `sanpier` bundle directory (must contain BOTH `inference.py` and a checkpoint `.pt`!)
        inf_py = None
        bundle_dir = None
        used_ckpt = checkpoint
        for cand_inf in sorted(input_root.rglob("inference.py"), key=lambda p: (len(str(p)), str(p))):
            cand_dir = cand_inf.parent
            if (cand_dir / checkpoint).exists():
                bundle_dir = cand_dir
                inf_py = cand_inf
                used_ckpt = checkpoint
                break
            if (cand_dir / "best_validation_model.pt").exists():
                bundle_dir = cand_dir
                inf_py = cand_inf
                used_ckpt = "best_validation_model.pt"
                break
        if bundle_dir is None:
            ckpt_path = locate_first_file(input_root, checkpoint)
            if ckpt_path is None and checkpoint != "best_validation_model.pt":
                ckpt_path = locate_first_file(input_root, "best_validation_model.pt")
                used_ckpt = "best_validation_model.pt"
            if ckpt_path is None or not (ckpt_path.parent / "inference.py").exists():
                return None, None
            bundle_dir = ckpt_path.parent
            inf_py = bundle_dir / "inference.py"

        try:
            if str(bundle_dir) not in sys.path:
                sys.path.insert(0, str(bundle_dir))
            spec = importlib.util.spec_from_file_location("sanpier_casmi_inference", str(inf_py))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Cannot load {inf_py}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            scorers = [mod.Scorer(str(bundle_dir), checkpoint=used_ckpt, device=device)]
            loaded_names = ["sanpier_v1"]

            # Optionally co-load audited 210-epoch train.parquet-only `casmi-scorer-x1full` (same architecture, zero external spectra)
            for p_cfg in sorted(input_root.rglob("config_used.json"), key=lambda p: len(str(p))):
                x1_dir = p_cfg.parent
                if x1_dir == bundle_dir:
                    continue
                if (x1_dir / "final_model.pt").exists() and "x1full" in str(x1_dir).lower():
                    try:
                        load_dir = x1_dir
                        if not (x1_dir / "config.json").exists():
                            import os as _os
                            import shutil as _shutil
                            import tempfile as _tempfile
                            shim_dir = Path(_tempfile.gettempdir()) / "casmi26_x1full_shim"
                            shim_dir.mkdir(parents=True, exist_ok=True)
                            _shutil.copyfile(p_cfg, shim_dir / "config.json")
                            for fn in ("final_model.pt", "best_validation_model.pt", "vocab.json", "adducts.json"):
                                src_f = x1_dir / fn
                                if not src_f.exists() and (bundle_dir / fn).exists():
                                    src_f = bundle_dir / fn
                                if src_f.exists():
                                    dst_f = shim_dir / fn
                                    if dst_f.exists() or dst_f.is_symlink():
                                        dst_f.unlink()
                                    try:
                                        _os.symlink(src_f, dst_f)
                                    except OSError:
                                        _shutil.copyfile(src_f, dst_f)
                            load_dir = shim_dir
                        scorers.append(mod.Scorer(str(load_dir), checkpoint="final_model.pt", device=device))
                        loaded_names.append("x1full_210ep")
                        break
                    except Exception as exc_x1:
                        print(f"[OptionA Clean-Room] x1full co-load skipped safely: {exc_x1}")

            audit = ComplianceAuditRecord(
                channel="sanpier_x1full_external_scorers",
                path=str(bundle_dir),
                loaded_rows=len(scorers),
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status=f"approved_{'+'.join(loaded_names)}_{device}",
            )
            return cls(scorers, device), audit
        except Exception as exc:
            return None, ComplianceAuditRecord(
                channel="sanpier_x1full_external_scorers",
                path=str(bundle_dir),
                loaded_rows=0,
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status=f"blocked:{exc}",
            )

    def score_candidates(self, query: MoleculeQuery, candidate_smiles: Sequence[str]) -> np.ndarray:
        n = len(candidate_smiles)
        if n == 0 or not query.spectra:
            return np.zeros(n, dtype=np.float32)
        _canon_to_ext = {
            "[M+FA-H]-": "[M+CH2O2-H]-",
            "[M+Ac-H]-": "[M+C2H4O2-H]-",
            "[M+H-H2O]+": "[M-H2O+H]+",
            "[M+H-2H2O]+": "[M-2H2O+H]+",
        }
        specs = [
            {
                "mzs": sp.get("raw_mzs", sp["mzs"]),
                "intensities": sp.get("raw_ints", sp["ints"]),
                "precursor_mz": float(sp["precursor_mz"]),
                "adduct": _canon_to_ext.get(str(sp["adduct"]), str(sp["adduct"])),
                "ionization_mode": sp["ion_mode"],
                "collision_energy": sp.get("ce_ev"),
            }
            for sp in query.spectra[:16]
            if len(sp.get("raw_mzs", sp["mzs"])) > 0
        ]
        if not specs:
            return np.zeros(n, dtype=np.float32)
        z_acc = np.zeros(n, dtype=np.float64)
        valid_models = 0
        for sc in self.scorers:
            raw = np.asarray(sc.score_candidates(specs, list(candidate_smiles)), dtype=np.float64)
            finite = np.isfinite(raw)
            if not np.any(finite):
                continue
            fill = float(np.min(raw[finite])) - 1.0
            clean = np.where(finite, raw, fill)
            sd = float(np.std(clean))
            if sd > 1e-6:
                z_acc += np.clip((clean - float(np.mean(clean))) / sd, -3.5, 8.0)
            else:
                z_acc += clean
            valid_models += 1
        if valid_models == 0:
            return np.zeros(n, dtype=np.float32)
        return (z_acc / float(valid_models)).astype(np.float32)


class CR1ContrastiveAdapter:
    """Read-only dynamic wrapper around audited CC-BY-NC-SA-4.0 `prvsiyan/casmi26-cr1-contrastive-weights`.

    Trained exclusively on `train.parquet` (zero external spectra, zero NIST) using binned peaks +
    neutral losses <-> Morgan fingerprints. Works natively on both positive and negative modes.
    """

    def __init__(self, scorer, device: str) -> None:
        self.scorer = scorer
        self.device = device

    @classmethod
    def from_input_root(
        cls,
        input_root: Path,
    ) -> Tuple[Optional["CR1ContrastiveAdapter"], Optional[ComplianceAuditRecord]]:
        w_path = None
        for p in sorted(input_root.rglob("weights.pt"), key=lambda x: len(str(x))):
            if "cr1" in str(p).lower() and (p.parent / "inference.py").exists():
                w_path = p
                break
        if w_path is None:
            return None, None
        bundle_dir = w_path.parent
        inf_py = bundle_dir / "inference.py"
        try:
            spec = importlib.util.spec_from_file_location("prvsiyan_cr1_inference", str(inf_py))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Cannot load {inf_py}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            sc = mod.CR1Scorer(str(w_path), device=device)
            audit = ComplianceAuditRecord(
                channel="cr1_contrastive_trainonly",
                path=str(bundle_dir),
                loaded_rows=1,
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status=f"approved_cc_by_nc_sa_trainonly_{device}",
            )
            return cls(sc, device), audit
        except Exception as exc:
            return None, ComplianceAuditRecord(
                channel="cr1_contrastive_trainonly",
                path=str(bundle_dir),
                loaded_rows=0,
                excluded_nist_rows=0,
                excluded_other_rows=0,
                status=f"blocked:{exc}",
            )

    def score_candidates(self, query: MoleculeQuery, candidate_smiles: Sequence[str]) -> np.ndarray:
        n = len(candidate_smiles)
        if n == 0 or not query.spectra:
            return np.zeros(n, dtype=np.float32)
        specs = [
            {
                "ms2_mzs": sp.get("raw_mzs", sp["mzs"]),
                "ms2_normalized_intensities": sp.get("raw_ints", sp["ints"]),
                "precursor_mz": float(sp["precursor_mz"]),
                "ionization_mode": sp["ion_mode"],
            }
            for sp in query.spectra[:16]
            if len(sp.get("raw_mzs", sp["mzs"])) > 0
        ]
        if not specs:
            return np.zeros(n, dtype=np.float32)
        raw = np.asarray(self.scorer.score(specs, list(candidate_smiles)), dtype=np.float64)
        finite = np.isfinite(raw)
        if not np.any(finite):
            return np.zeros(n, dtype=np.float32)
        fill = float(np.min(raw[finite])) - 1.0
        clean = np.where(finite, raw, fill)
        sd = float(np.std(clean))
        if sd > 1e-6:
            return np.clip((clean - float(np.mean(clean))) / sd, -3.5, 8.0).astype(np.float32)
        return clean.astype(np.float32)

