"""Stage Clean-Room MIT Option A v3 (tiny 120 KB code-only dataset + full-channel Kaggle CPU Kernel)."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

from scripts.stage_kaggle_release import KAGGLE_USER, build_bundle_zip

CODE_DATASET_SLUG = "casmi26-cleanroom-code-v3"
MODELS_DATASET_SLUG = "casmi26-cleanroom-models-v1"
CPU_KERNEL_SLUG = "casmi26-clean-room-option-a-v1-cpu"

V3_RUNNER_SCRIPT = '''"""Enveda CASMI 2026 — Clean-Room MIT Option A v3 Full-Channel Offline Kernel.

Channels:
- 105.9M PubChem Tier + 10,226-bit FingerprintIndex + PubChem Documentation Prior
- 5-fold Identity-Disjoint fold-safe FPNet Stage-1 global full-window retriever
- Precursor-filtered train.parquet (vectorized + cached) + 198,464 NIST-clean GNPS peaks + MassBank harmonized
- Custom Clean-Room MultiSpecContrastiveScorer + ConditionalForwardMS2Verifier (0.10 Da) + Isomer Physics
- OOF RegularizedLinearRanker + Within-Test Molecular Networking + Class 3 Biosynth Gate + RDKit 2026.03.3 Dedup
"""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working/casmi26_repo_v3")
CKPT_DIR = Path("/kaggle/working/casmi26_ckpts")
WORK_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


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


def locate_v3_repo() -> Path:
    # Strictly prioritize our fresh v3 code dataset mount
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
    raise FileNotFoundError("Could not locate v3 clean-room code bundle!")


def main() -> None:
    ensure_official_rdkit()
    repo_root = locate_v3_repo()
    print("[Init] Loaded Clean-Room v3 repo from:", repo_root)

    ckpt_zip = maybe_find_first(INPUT_ROOT, "casmi26_checkpoints.zip")
    if ckpt_zip is not None and ckpt_zip.is_file():
        with zipfile.ZipFile(ckpt_zip, "r") as zf:
            zf.extractall(CKPT_DIR)
        ckpt_search_root = CKPT_DIR
    else:
        ckpt_search_root = INPUT_ROOT

    sys.path.insert(0, str(repo_root))
    os.chdir(repo_root)

    from notebooks.kaggle_optionA_cleanroom import run_optionA_cleanroom_inference

    test_pq = find_first(INPUT_ROOT, "test.parquet")
    train_pq = find_first(INPUT_ROOT, "train.parquet")
    splits_pq = maybe_find_first(INPUT_ROOT, "pool_train_compact.parquet") or find_first(INPUT_ROOT, "cv_splits.parquet")
    npx_pq = maybe_find_first(INPUT_ROOT, "pool_npx_oof.parquet")
    linear_meta = find_first(INPUT_ROOT, "meta_ranker_linear_no_e180.json")

    ms_hits = sorted({p.parent for p in ckpt_search_root.rglob("multispec_*/best_weights.pt")})
    fw_hits = sorted({p.parent for p in ckpt_search_root.rglob("forward_ms2_*/best_weights.pt")})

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
        pubchem_max_per_query=120,
    )
    out_p = Path("/kaggle/working/submission.csv")
    assert out_p.exists() and out_p.stat().st_size > 1000, "submission.csv missing or too small!"
    print("[Done] Verified /kaggle/working/submission.csv size:", out_p.stat().st_size)


if __name__ == "__main__":
    main()
'''


def stage_v3() -> None:
    code_ds_dir = Path("artifacts/kaggle_code_v3_stage")
    kn_dir = Path("artifacts/kaggle_kernel_v3_cpu_stage")
    for d in (code_ds_dir, kn_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Tiny 120 KB code-only dataset (uploads in ~3 seconds!)
    build_bundle_zip(code_ds_dir / "casmi26_code_v3.zip")
    ds_meta = {
        "title": "CASMI26 Clean-Room Code v3",
        "id": f"{KAGGLE_USER}/{CODE_DATASET_SLUG}",
        "licenses": [{"name": "MIT"}],
    }
    (code_ds_dir / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")

    # 2. Full-channel Clean-Room v3 CPU Kernel (zero queue, mounts 105.9M PubChem + 5-fold fold-safe FPNet + GNPS/MassBank)
    (kn_dir / "casmi26_cleanroom_v3_kaggle.py").write_text(V3_RUNNER_SCRIPT, encoding="utf-8")
    kn_meta = {
        "id": f"{KAGGLE_USER}/{CPU_KERNEL_SLUG}",
        "title": "CASMI26 Clean-Room Option A v1 CPU",
        "code_file": "casmi26_cleanroom_v3_kaggle.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "false",
        "enable_tpu": "false",
        "enable_internet": "false",
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel",
            f"{KAGGLE_USER}/{MODELS_DATASET_SLUG}",
            f"{KAGGLE_USER}/{CODE_DATASET_SLUG}",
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
    print(f"[Stage v3] Code dataset staged: {code_ds_dir} ({kb:.1f} KB)")
    print(f"[Stage v3] CPU Kernel v3 staged: {kn_dir}")


if __name__ == "__main__":
    stage_v3()
