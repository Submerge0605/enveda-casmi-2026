"""Stage Clean-Room MIT Option A v5 (GPU Kernel + Multi-Fold Colab G4 + 2D GraphForwardMS2 + FPNet Element Head)."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import torch

from scripts.stage_kaggle_release import KAGGLE_USER, build_bundle_zip

CODE_DATASET_SLUG = "casmi26-cleanroom-code-v3"
MODELS_DATASET_SLUG = "casmi26-cleanroom-models-v1"
G4_MODELS_DATASET_SLUG = "casmi26-g4-models-v1"
GRAPH_MODELS_DATASET_SLUG = "casmi26-graph-models-v1"
GPU_KERNEL_SLUG = "casmi26-clean-room-v5-gpu"

V5_RUNNER_SCRIPT = '''"""Enveda CASMI 2026 — Clean-Room MIT Option A v5 Full-Channel GPU Kernel.

Upgrades over v4:
- Multi-fold Colab G4 Blackwell custom models (auto-discovers all multispec_h100_f* & forward_ms2_h100_010da_f* folds)
- Brand-new orthogonal 2D Molecular Graph GINE-MPNN ForwardMS2 (0.10 Da, val_cos=0.5739+, +0.0170 NP250 CV)
- Zero-cost FPNet 10-element log1p consistency head (`el_z_het`) across 105.9M PubChem mass windows & Stage-2 fusion
- On-the-fly 10,226-bit FPNet + element-consistency gap-fill for LOTUS/NPAtlas/train/delta/growth candidates
- Adduct-prioritized & polarity-diverse spectrum selection for MultiSpec & ForwardMS2 + 2x faster Stage-C physics
"""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working/casmi26_repo_v5")
G4_CKPT_DIR = Path("/kaggle/working/casmi26_g4_ckpts")
GRAPH_CKPT_DIR = Path("/kaggle/working/casmi26_graph_ckpts")
RTX_CKPT_DIR = Path("/kaggle/working/casmi26_rtx_ckpts")
for d in (WORK_DIR, G4_CKPT_DIR, GRAPH_CKPT_DIR, RTX_CKPT_DIR):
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


def locate_v5_repo() -> Path:
    code_dirs = [p for p in INPUT_ROOT.rglob("*casmi26-cleanroom-code-v3*") if p.is_dir()]
    search_roots = code_dirs + [INPUT_ROOT]
    for sr in search_roots:
        z = maybe_find_first(sr, "casmi26_code_v3.zip")
        if z is not None and z.is_file():
            with zipfile.ZipFile(z, "r") as zf:
                zf.extractall(WORK_DIR)
            return WORK_DIR
        g_mod = maybe_find_first(sr, "graph_forward_ms2.py")
        if g_mod is not None and g_mod.is_file():
            return g_mod.parent.parent.parent
    raise FileNotFoundError("Could not locate v5 clean-room code bundle!")


def discover_checkpoints() -> tuple[list[Path], list[Path], list[Path]]:
    for z in sorted(INPUT_ROOT.rglob("g4_*_fp16_bundle.zip")):
        if z.is_file():
            with zipfile.ZipFile(z, "r") as zf:
                zf.extractall(G4_CKPT_DIR)
    for z in sorted(INPUT_ROOT.rglob("graph_*_fp16_bundle.zip")):
        if z.is_file():
            with zipfile.ZipFile(z, "r") as zf:
                zf.extractall(GRAPH_CKPT_DIR)

    g4_ms = sorted(
        {p.parent for p in list(G4_CKPT_DIR.rglob("multispec_h100_*/best_weights.pt")) + list(INPUT_ROOT.rglob("multispec_h100_*/best_weights.pt"))}
    )
    g4_fw = sorted(
        {p.parent for p in list(G4_CKPT_DIR.rglob("forward_ms2_h100_*/best_weights.pt")) + list(INPUT_ROOT.rglob("forward_ms2_h100_*/best_weights.pt"))}
    )
    gfw_hits = sorted(
        {p.parent for p in list(GRAPH_CKPT_DIR.rglob("graph_forward_*/best_graph_forward.pt")) + list(INPUT_ROOT.rglob("graph_forward_*/best_graph_forward.pt"))}
    )

    if g4_ms and g4_fw:
        print(f"[Init] Using Colab G4 Full-Capacity Checkpoints! ({len(g4_ms)} MultiSpec + {len(g4_fw)} ForwardMS2 + {len(gfw_hits)} GraphForwardMS2)")
        return g4_ms, g4_fw, gfw_hits

    ckpt_zip = maybe_find_first(INPUT_ROOT, "casmi26_checkpoints.zip")
    if ckpt_zip is not None and ckpt_zip.is_file():
        with zipfile.ZipFile(ckpt_zip, "r") as zf:
            zf.extractall(RTX_CKPT_DIR)
        search_root = RTX_CKPT_DIR
    else:
        search_root = INPUT_ROOT

    ms_hits = g4_ms or sorted({p.parent for p in search_root.rglob("multispec_*/best_weights.pt")})
    fw_hits = g4_fw or sorted({p.parent for p in search_root.rglob("forward_ms2_*/best_weights.pt")})
    return ms_hits, fw_hits, gfw_hits


def main() -> None:
    import torch
    print("[Init] CUDA available:", torch.cuda.is_available(), "| Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    ensure_official_rdkit()
    repo_root = locate_v5_repo()
    print("[Init] Loaded Clean-Room v5 repo from:", repo_root)

    ms_hits, fw_hits, gfw_hits = discover_checkpoints()
    sys.path.insert(0, str(repo_root))
    os.chdir(repo_root)

    from notebooks.kaggle_optionA_cleanroom import run_optionA_cleanroom_inference

    test_pq = find_first(INPUT_ROOT, "test.parquet")
    train_pq = find_first(INPUT_ROOT, "train.parquet")
    splits_pq = maybe_find_first(INPUT_ROOT, "pool_train_compact.parquet") or find_first(INPUT_ROOT, "cv_splits.parquet")
    npx_pq = maybe_find_first(INPUT_ROOT, "pool_npx_oof.parquet")
    linear_meta = maybe_find_first(INPUT_ROOT, "meta_ranker_linear_no_e180.json")

    print("[Init] Mounted paths:")
    print("  test_pq      :", test_pq)
    print("  train_pq     :", train_pq)
    print("  multispec    :", [str(p) for p in ms_hits])
    print("  forward_ms2  :", [str(p) for p in fw_hits])
    print("  graph_forward:", [str(p) for p in gfw_hits])
    print("  meta_ranker  :", linear_meta)

    run_optionA_cleanroom_inference(
        test_parquet=test_pq,
        out_csv=Path("/kaggle/working/submission.csv"),
        input_root=INPUT_ROOT,
        splits_parquet=splits_pq,
        npx_parquet=npx_pq,
        train_parquet=train_pq,
        multispec_ckpt=ms_hits if ms_hits else None,
        forward_ckpt=fw_hits if fw_hits else None,
        graph_forward_ckpt=gfw_hits if gfw_hits else None,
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


def export_graph_models_fp16(out_ds_dir: Path) -> int:
    """Export all completed local GraphForwardMS2 checkpoints in compact fp16 zip bundle."""
    ckpt_root = Path("checkpoints")
    folds = sorted([p for p in ckpt_root.glob("graph_forward_v1_010da_f*") if (p / "best_graph_forward.pt").exists()])
    if not folds:
        return 0

    tmp_stage = out_ds_dir / "_tmp_graph_fp16"
    if tmp_stage.exists():
        shutil.rmtree(tmp_stage)
    tmp_stage.mkdir(parents=True, exist_ok=True)

    for fdir in folds:
        dst_dir = tmp_stage / fdir.name
        dst_dir.mkdir(parents=True, exist_ok=True)
        ck = torch.load(fdir / "best_graph_forward.pt", map_location="cpu", weights_only=False)
        sd_fp16 = {
            k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in ck["model_state"].items()
        }
        torch.save({"model_state": sd_fp16, "args": ck.get("args", {}), "val_cos": ck.get("val_cos", 0.0)}, dst_dir / "best_graph_forward.pt")
        if (fdir / "metrics.json").exists():
            shutil.copy2(fdir / "metrics.json", dst_dir / "metrics.json")

    zip_path = out_ds_dir / "graph_forward_fp16_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for p in sorted(tmp_stage.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(tmp_stage))
    shutil.rmtree(tmp_stage)
    mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[Stage v5] Exported {len(folds)} GraphForwardMS2 fold(s) to {zip_path} ({mb:.1f} MB)")
    return len(folds)


def stage_v5() -> None:
    code_ds_dir = Path("artifacts/kaggle_code_v3_stage")
    graph_ds_dir = Path("artifacts/kaggle_graph_models_stage")
    kn_dir = Path("artifacts/kaggle_kernel_v5_gpu_stage")
    for d in (code_ds_dir, graph_ds_dir, kn_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Refresh tiny ~130 KB code-only dataset
    build_bundle_zip(code_ds_dir / "casmi26_code_v3.zip")
    ds_meta = {
        "title": "CASMI26 Clean-Room Code v3",
        "id": f"{KAGGLE_USER}/{CODE_DATASET_SLUG}",
        "licenses": [{"name": "MIT"}],
    }
    (code_ds_dir / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")

    # 2. Export GraphForwardMS2 fp16 dataset
    n_graph = export_graph_models_fp16(graph_ds_dir)
    g_meta = {
        "title": "CASMI26 GraphForwardMS2 Models v1",
        "id": f"{KAGGLE_USER}/{GRAPH_MODELS_DATASET_SLUG}",
        "licenses": [{"name": "MIT"}],
    }
    (graph_ds_dir / "dataset-metadata.json").write_text(json.dumps(g_meta, indent=2), encoding="utf-8")

    # 3. Full-channel Clean-Room v5 GPU Kernel
    (kn_dir / "casmi26_cleanroom_v5_gpu.py").write_text(V5_RUNNER_SCRIPT, encoding="utf-8")
    ds_sources = [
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
    ]
    if n_graph > 0:
        ds_sources.insert(4, f"{KAGGLE_USER}/{GRAPH_MODELS_DATASET_SLUG}")

    kn_meta = {
        "id": f"{KAGGLE_USER}/{GPU_KERNEL_SLUG}",
        "title": "CASMI26 Clean-Room v5 GPU",
        "code_file": "casmi26_cleanroom_v5_gpu.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "false",
        "dataset_sources": ds_sources,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": [],
    }
    (kn_dir / "kernel-metadata.json").write_text(json.dumps(kn_meta, indent=2), encoding="utf-8")

    kb = (code_ds_dir / "casmi26_code_v3.zip").stat().st_size / 1024
    print(f"[Stage v5] Refreshed code dataset: {code_ds_dir} ({kb:.1f} KB)")
    print(f"[Stage v5] Staged GPU Kernel v5: {kn_dir} ({len(ds_sources)} datasets)")


if __name__ == "__main__":
    stage_v5()
