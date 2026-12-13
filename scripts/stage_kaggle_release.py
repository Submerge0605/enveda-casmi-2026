"""Stage local Kaggle Dataset & Kernel release packages (flat zip layout for 100% Kaggle reliability)."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

KAGGLE_USER = "submerge0605"
DATASET_SLUG = "casmi26-cleanroom-models-v1"
KERNEL_SLUG = "casmi26-cleanroom-optiona-v1"

KAGGLE_RUNNER_SCRIPT = '''"""Enveda CASMI 2026 — Clean-Room MIT Option A Offline GPU Submission Kernel."""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working/casmi26_repo")
CKPT_DIR = Path("/kaggle/working/casmi26_ckpts")
WORK_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def maybe_find_first(pattern: str):
    for depth in ("*", "*/*", "*/*/*", "*/*/*/*"):
        hits = sorted(INPUT_ROOT.glob(f"{depth}/{pattern}"), key=lambda p: (len(str(p)), str(p)))
        if hits:
            return hits[0]
    hits = sorted(INPUT_ROOT.rglob(pattern), key=lambda p: (len(str(p)), str(p)))
    return hits[0] if hits else None


def find_first(pattern: str) -> Path:
    hit = maybe_find_first(pattern)
    if hit is None:
        raise FileNotFoundError(f"Could not find {pattern} under {INPUT_ROOT}")
    return hit


def ensure_official_rdkit() -> None:
    try:
        import rdkit
        if rdkit.__version__ == "2026.03.3":
            print("[Init] RDKit 2026.03.3 already installed.")
            return
    except Exception:
        pass
    whl = find_first("rdkit-2026.3.3*.whl")
    whl_dir = whl.parent
    print(f"[Init] Installing offline rdkit==2026.3.3 for py{sys.version_info.major}.{sys.version_info.minor} from {whl_dir}")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(whl_dir), "--no-deps", "rdkit==2026.3.3"]
    )
    import rdkit
    assert rdkit.__version__ == "2026.03.3", f"Expected rdkit==2026.03.3, got {rdkit.__version__}"
    print("[Init] Verified RDKit:", rdkit.__version__)


def main() -> None:
    ensure_official_rdkit()

    bundle_zip = maybe_find_first("casmi26_bundle.zip")
    if bundle_zip is not None and bundle_zip.is_file():
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            zf.extractall(WORK_DIR)
        repo_root = WORK_DIR
    else:
        opt_py = find_first("kaggle_optionA_cleanroom.py")
        repo_root = opt_py.parent.parent

    ckpt_zip = maybe_find_first("casmi26_checkpoints.zip")
    if ckpt_zip is not None and ckpt_zip.is_file():
        with zipfile.ZipFile(ckpt_zip, "r") as zf:
            zf.extractall(CKPT_DIR)
        ckpt_search_root = CKPT_DIR
    else:
        ckpt_search_root = INPUT_ROOT

    sys.path.insert(0, str(repo_root))
    os.chdir(repo_root)

    from notebooks.kaggle_optionA_cleanroom import run_optionA_cleanroom_inference

    test_pq = find_first("test.parquet")
    train_pq = find_first("train.parquet")
    splits_pq = maybe_find_first("pool_train_compact.parquet") or find_first("cv_splits.parquet")
    npx_pq = maybe_find_first("pool_npx_oof.parquet")
    linear_meta = find_first("meta_ranker_linear_no_e180.json")

    ms_hits = sorted({p.parent for p in ckpt_search_root.rglob("multispec_*/best_weights.pt")})
    fw_hits = sorted({p.parent for p in ckpt_search_root.rglob("forward_ms2_*/best_weights.pt")})
    ms_arg = ms_hits if ms_hits else None
    fw_arg = fw_hits if fw_hits else None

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
        multispec_ckpt=ms_arg,
        forward_ckpt=fw_arg,
        linear_meta_json=linear_meta,
        enable_network=True,
        enable_class3=True,
        enable_collision_resolve=True,
        enable_pubchem_tier=True,
    )
    out_p = Path("/kaggle/working/submission.csv")
    assert out_p.exists() and out_p.stat().st_size > 1000, "submission.csv missing or too small!"
    print("[Done] Verified /kaggle/working/submission.csv size:", out_p.stat().st_size)


if __name__ == "__main__":
    main()
'''


def build_bundle_zip(out_zip: Path) -> None:
    root = Path(".")
    include_dirs = ["src", "colab", "configs", "notebooks", "tests"]
    include_files = [
        "pyproject.toml",
        "NOTICE.md",
        "state/external_data_audit.md",
        "state/decisions.md",
        "scripts/extract_oof_v11_kaggle.py",
    ]
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for d in include_dirs:
            p_dir = root / d
            if not p_dir.exists():
                continue
            for f in sorted(p_dir.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                    zf.write(f, f.relative_to(root).as_posix())
        for fn in include_files:
            f = root / fn
            if f.is_file():
                zf.write(f, f.relative_to(root).as_posix())


def build_checkpoints_zip(out_zip: Path, ckpt_names: list[str]) -> None:
    import io
    import torch

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in ckpt_names:
            c_src = Path("checkpoints") / name
            if not c_src.exists():
                continue
            for fn in ["best_weights.pt", "desc_scaler.npz", "model_config.json", "metrics.json"]:
                f = c_src / fn
                if not f.exists():
                    continue
                if fn == "best_weights.pt":
                    # Lossless fp16 serialization (models trained in bf16; PyTorch auto-upcasts on load)
                    state = torch.load(f, map_location="cpu", weights_only=True)
                    half_state = {
                        k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
                        for k, v in state.items()
                    }
                    buf = io.BytesIO()
                    torch.save(half_state, buf)
                    zf.writestr(f"{name}/{fn}", buf.getvalue())
                else:
                    zf.write(f, f"{name}/{fn}")


def build_compact_pool_parquet(out_parquet: Path) -> None:
    import pandas as pd
    from src.cv.split import aggregate_splits_by_metric_ik14

    splits_raw = pd.read_parquet("data/processed/cv_splits.parquet")
    mol_df = aggregate_splits_by_metric_ik14(splits_raw)
    npx_df = pd.read_parquet("data/processed/pool_npx_oof.parquet")
    npx_map = dict(zip(npx_df["metric_ik14"], npx_df["npx_prob"]))
    compact = pd.DataFrame(
        {
            "metric_ik14": mol_df["metric_ik14"].astype(str),
            "canonical_smiles": mol_df["canonical_smiles"].astype(str),
            "exact_mass": mol_df["exact_mass"].astype("float64"),
            "npx_prob": mol_df["metric_ik14"].map(npx_map).fillna(0.5).astype("float32"),
            "n_libs": mol_df["n_libs"].astype("int16"),
            "n_spectra": mol_df["n_spectra"].astype("int32"),
            "is_e180_only": (mol_df["libs"] == "enveda-180").astype(bool),
        }
    )
    compact.to_parquet(out_parquet, index=False, compression="zstd")


def stage_release(forward_ckpt_name: str = "forward_ms2_v2_010da_f0") -> None:
    ds_dir = Path("artifacts/kaggle_dataset_stage")
    kn_dir = Path("artifacts/kaggle_kernel_stage")
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    if kn_dir.exists():
        shutil.rmtree(kn_dir)
    ds_dir.mkdir(parents=True, exist_ok=True)
    kn_dir.mkdir(parents=True, exist_ok=True)

    # 1. Flat-file dataset contents (fp16 compressed weights + zstd compact pool -> ~75 MB total!)
    build_bundle_zip(ds_dir / "casmi26_bundle.zip")
    build_checkpoints_zip(ds_dir / "casmi26_checkpoints.zip", ["multispec_f0_rtx", forward_ckpt_name])
    build_compact_pool_parquet(ds_dir / "pool_train_compact.parquet")
    for rel in [
        "state/meta_ranker_linear_no_e180.json",
        "state/meta_ranker_linear_f0.json",
    ]:
        src = Path(rel)
        if src.exists():
            shutil.copy2(src, ds_dir / src.name)

    ds_meta = {
        "title": "CASMI26 Clean-Room Models v1",
        "id": f"{KAGGLE_USER}/{DATASET_SLUG}",
        "licenses": [{"name": "MIT"}],
    }
    (ds_dir / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")

    # 2. Kernel contents (fast, audited NIST-clean datasets only)
    (kn_dir / "casmi26_cleanroom_kaggle.py").write_text(KAGGLE_RUNNER_SCRIPT, encoding="utf-8")
    kn_meta = {
        "id": f"{KAGGLE_USER}/{KERNEL_SLUG}",
        "title": "CASMI26 Clean-Room Option A v1",
        "code_file": "casmi26_cleanroom_kaggle.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "false",
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel",
            f"{KAGGLE_USER}/{DATASET_SLUG}",
            "dmitriigluzdov/casmi26-natural-product-knowledge-table",
            "dmitriigluzdov/casmi26-pubchem-popularity-prior",
            "taeyangg4/casmi26-extlib-gnps-full",
            "samartalwar/casmi-2026-spectral-library-massbankharmonized",
        ],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": [],
    }
    (kn_dir / "kernel-metadata.json").write_text(json.dumps(kn_meta, indent=2), encoding="utf-8")

    total_mb = sum(f.stat().st_size for f in ds_dir.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"Staged Kaggle dataset -> {ds_dir} ({total_mb:.1f} MB, flat files only)")
    print(f"Staged Kaggle kernel  -> {kn_dir}")


if __name__ == "__main__":
    stage_release()
