"""Stage Clean-Room MIT Option A v4 (GPU Kernel + Colab G4 Full-Capacity Models + Standardized-Z Fusion)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from scripts.stage_kaggle_release import KAGGLE_USER, build_bundle_zip

CODE_DATASET_SLUG = "casmi26-cleanroom-code-v3"
MODELS_DATASET_SLUG = "casmi26-cleanroom-models-v1"
G4_MODELS_DATASET_SLUG = "casmi26-g4-models-v1"
GPU_KERNEL_SLUG = "casmi26-clean-room-v4-gpu"

V4_RUNNER_SCRIPT = '''"""Enveda CASMI 2026 — Clean-Room MIT Option A v4 Full-Channel GPU Kernel.

Upgrades over v3 (0.277 LB):
- Scale-invariant Standardized-Z Fusion (fixes Pass-2 meta_score / exact_cos scale crush of FPNet & DocPrior)
- Dual-view weighted FPNet inference (single-spectrum + polarity-merged) + full Pass-1 ik14/doc propagation
- Precision-gated exact spectral library match bonus (exact_cos >= 0.78 & >= 8 matched peaks)
- Full-capacity Colab G4 Blackwell custom models (MultiSpec d512/L6/embed512 + ForwardMS2 0.10 Da h1024/B6, val_cos=0.5478)
- Shared bit-packed RDKit featurization cache + GPU acceleration (~12-16 min total runtime)
"""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working/casmi26_repo_v4")
G4_CKPT_DIR = Path("/kaggle/working/casmi26_g4_ckpts")
RTX_CKPT_DIR = Path("/kaggle/working/casmi26_rtx_ckpts")
for d in (WORK_DIR, G4_CKPT_DIR, RTX_CKPT_DIR):
    d.mkdir(parents=True, exist_ok=True)


def maybe_find_first(root: Path, pattern: str):
    if not root.exists():
        return None
    for depth in ("", "*", "*/*", "*/*/*", "*/*/*/*"):
        glob_pat = f"{depth}/{pattern}" if depth else pattern
        hits = sorted(root.glob(glob_pat), key=lambda p: (len(str(p)), str(p)))
        if hits:
            return hits[0]
    hits = sorted(root.rglob(pattern), key=lambda p: (len(str(p)), str(p)))
    return hits[0] if hits else None


def find_first(root: Path, pattern: str) -> Path:
    hit = maybe_find_first(root, pattern)
    if hit is None:
        raise FileNotFoundError(f"Could not find {pattern} under {root}")
    return hit


def ensure_official_rdkit() -> None:
    try:
        import rdkit
        if rdkit.__version__ == "2026.03.3":
            print("[Init] RDKit 2026.03.3 already installed.")
            return
    except Exception:
        pass
    whl = find_first(INPUT_ROOT, "rdkit-2026.3.3*.whl")
    whl_dir = whl.parent
    print(f"[Init] Installing offline rdkit==2026.3.3 for py{sys.version_info.major}.{sys.version_info.minor} from {whl_dir}")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(whl_dir), "--no-deps", "rdkit==2026.3.3"]
    )
    import rdkit
    assert rdkit.__version__ == "2026.03.3", f"Expected rdkit==2026.03.3, got {rdkit.__version__}"
    print("[Init] Verified RDKit:", rdkit.__version__)


def locate_v4_repo() -> Path:
    code_dirs = [p for p in INPUT_ROOT.rglob("*casmi26-cleanroom-code-v3*") if p.is_dir()]
    search_roots = code_dirs + [INPUT_ROOT]
    for sr in search_roots:
        z = maybe_find_first(sr, "casmi26_code_v3.zip")
        if z is not None and z.is_file():
            with zipfile.ZipFile(z, "r") as zf:
                zf.extractall(WORK_DIR)
            return WORK_DIR
        fp_ch = maybe_find_first(sr, "fpnet_channel.py")
        if fp_ch is not None and fp_ch.is_file():
            return fp_ch.parent.parent.parent
    raise FileNotFoundError("Could not locate v4 clean-room code bundle!")


def discover_checkpoints() -> tuple[list[Path], list[Path]]:
    # 1. Extract any G4 full-capacity fp16 bundle zips if present (Kaggle may also auto-extract them)
    for z in sorted(INPUT_ROOT.rglob("g4_*_fp16_bundle.zip")):
        if z.is_file():
            with zipfile.ZipFile(z, "r") as zf:
                zf.extractall(G4_CKPT_DIR)

    # Search both extracted G4_CKPT_DIR and mounted /kaggle/input for G4 full-capacity checkpoints
    g4_ms = sorted(
        {p.parent for p in list(G4_CKPT_DIR.rglob("multispec_h100_*/best_weights.pt")) + list(INPUT_ROOT.rglob("multispec_h100_*/best_weights.pt"))}
    )
    g4_fw = sorted(
        {p.parent for p in list(G4_CKPT_DIR.rglob("forward_ms2_h100_*/best_weights.pt")) + list(INPUT_ROOT.rglob("forward_ms2_h100_*/best_weights.pt"))}
    )

    if g4_ms and g4_fw:
        print("[Init] Using Colab G4 Full-Capacity Checkpoints!")
        return g4_ms, g4_fw

    # Fallback to RTX checkpoints if G4 bundle not found
    ckpt_zip = maybe_find_first(INPUT_ROOT, "casmi26_checkpoints.zip")
    if ckpt_zip is not None and ckpt_zip.is_file():
        with zipfile.ZipFile(ckpt_zip, "r") as zf:
            zf.extractall(RTX_CKPT_DIR)
        search_root = RTX_CKPT_DIR
    else:
        search_root = INPUT_ROOT

    ms_hits = g4_ms or sorted({p.parent for p in search_root.rglob("multispec_*/best_weights.pt")})
    fw_hits = g4_fw or sorted({p.parent for p in search_root.rglob("forward_ms2_*/best_weights.pt")})
    return ms_hits, fw_hits


def main() -> None:
    import torch
    print("[Init] CUDA available:", torch.cuda.is_available(), "| Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    ensure_official_rdkit()
    repo_root = locate_v4_repo()
    print("[Init] Loaded Clean-Room v4 repo from:", repo_root)

    ms_hits, fw_hits = discover_checkpoints()
    sys.path.insert(0, str(repo_root))
    os.chdir(repo_root)

    from notebooks.kaggle_optionA_cleanroom import run_optionA_cleanroom_inference

    test_pq = find_first(INPUT_ROOT, "test.parquet")
    train_pq = find_first(INPUT_ROOT, "train.parquet")
    splits_pq = maybe_find_first(INPUT_ROOT, "pool_train_compact.parquet") or find_first(INPUT_ROOT, "cv_splits.parquet")
    npx_pq = maybe_find_first(INPUT_ROOT, "pool_npx_oof.parquet")
    linear_meta = maybe_find_first(INPUT_ROOT, "meta_ranker_linear_no_e180.json")

    print("[Init] Mounted paths:")
    print("  test_pq    :", test_pq)
    print("  train_pq   :", train_pq)
    print("  multispec  :", [str(p) for p in ms_hits])
    print("  forward_ms2:", [str(p) for p in fw_hits])
    print("  meta_ranker:", linear_meta)

    run_optionA_cleanroom_inference(
        test_parquet=test_pq,
        out_csv=Path("/kaggle/working/submission.csv"),
        input_root=INPUT_ROOT,
        splits_parquet=splits_pq,
        npx_parquet=npx_pq,
        train_parquet=train_pq,
        multispec_ckpt=ms_hits if ms_hits else None,
        forward_ckpt=fw_hits if fw_hits else None,
        linear_meta_json=linear_meta,
        enable_network=True,
        enable_class3=True,
        enable_collision_resolve=True,
        enable_pubchem_tier=True,
        pubchem_max_per_query=160,
    )
    out_p = Path("/kaggle/working/submission.csv")
    assert out_p.exists() and out_p.stat().st_size > 1000, "submission.csv missing or too small!"
    print("[Done] Verified /kaggle/working/submission.csv size:", out_p.stat().st_size)


if __name__ == "__main__":
    main()
'''


def stage_v4() -> None:
    code_ds_dir = Path("artifacts/kaggle_code_v3_stage")
    kn_dir = Path("artifacts/kaggle_kernel_v4_gpu_stage")
    for d in (code_ds_dir, kn_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Refresh tiny ~120 KB code-only dataset (uploads in ~2s!)
    build_bundle_zip(code_ds_dir / "casmi26_code_v3.zip")
    ds_meta = {
        "title": "CASMI26 Clean-Room Code v3",
        "id": f"{KAGGLE_USER}/{CODE_DATASET_SLUG}",
        "licenses": [{"name": "MIT"}],
    }
    (code_ds_dir / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")

    # 2. Full-channel Clean-Room v4 GPU Kernel mounting Colab G4 Full-Capacity models + all audited open datasets
    (kn_dir / "casmi26_cleanroom_v4_gpu.py").write_text(V4_RUNNER_SCRIPT, encoding="utf-8")
    kn_meta = {
        "id": f"{KAGGLE_USER}/{GPU_KERNEL_SLUG}",
        "title": "CASMI26 Clean-Room v4 GPU",
        "code_file": "casmi26_cleanroom_v4_gpu.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "false",
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel",
            f"{KAGGLE_USER}/{MODELS_DATASET_SLUG}",
            f"{KAGGLE_USER}/{CODE_DATASET_SLUG}",
            f"{KAGGLE_USER}/{G4_MODELS_DATASET_SLUG}",
            "dmitriigluzdov/casmi26-natural-product-knowledge-table",
            "dmitriigluzdov/casmi26-pubchem-popularity-prior",
            "dmitriigluzdov/casmi26-fold-safe-fpnet",
            "ahmedberatozer/casmi26-v3-models",
            "taeyangg4/casmi26-extlib-gnps-full",
            "samartalwar/casmi-2026-spectral-library-massbankharmonized",
        ],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": [],
    }
    (kn_dir / "kernel-metadata.json").write_text(json.dumps(kn_meta, indent=2), encoding="utf-8")

    kb = (code_ds_dir / "casmi26_code_v3.zip").stat().st_size / 1024
    print(f"[Stage v4] Refreshed code dataset: {code_ds_dir} ({kb:.1f} KB)")
    print(f"[Stage v4] Staged GPU Kernel v4: {kn_dir}")


if __name__ == "__main__":
    stage_v4()
