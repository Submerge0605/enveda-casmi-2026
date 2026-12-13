"""Stage Kaggle GPU utility kernel for Track B full-11-channel OOF extraction (`casmi26-oof-extract-v11-gpu`)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from scripts.stage_kaggle_release import KAGGLE_USER
from scripts.stage_v6_release import CODE_DATASET_SLUG, G4_MODELS_DATASET_SLUG, GRAPH_MODELS_DATASET_SLUG, MODELS_DATASET_SLUG

OOF_RUNNER_SCRIPT = '''"""Enveda CASMI 2026 — Track B Full-11-Channel OOF Extraction Kernel (Zero-NIST)."""
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working/casmi26_repo_oof")
G4_CKPT_DIR = Path("/kaggle/working/casmi26_g4_ckpts")
GRAPH_CKPT_DIR = Path("/kaggle/working/casmi26_graph_ckpts")
for d in (WORK_DIR, G4_CKPT_DIR, GRAPH_CKPT_DIR):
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
            return
    except Exception:
        pass
    whl = find_first(INPUT_ROOT, "rdkit-2026.3.3*.whl")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(whl.parent), "--no-deps", "rdkit==2026.3.3"]
    )
    import rdkit
    assert rdkit.__version__ == "2026.03.3"
    print("[Init] Verified RDKit:", rdkit.__version__)


def locate_repo() -> Path:
    code_dirs = [p for p in INPUT_ROOT.rglob("*casmi26-cleanroom-code-v3*") if p.is_dir()]
    for sr in code_dirs + [INPUT_ROOT]:
        z = maybe_find_first(sr, "casmi26_code_v3.zip")
        if z is not None and z.is_file():
            with zipfile.ZipFile(z, "r") as zf:
                zf.extractall(WORK_DIR)
            return WORK_DIR
        g_mod = maybe_find_first(sr, "extract_oof_v11_kaggle.py")
        if g_mod is not None and g_mod.is_file():
            return g_mod.parent.parent
    raise FileNotFoundError("Could not locate clean-room code bundle")


def discover_checkpoints():
    for z in sorted(INPUT_ROOT.rglob("g4_*_fp16_bundle.zip")):
        if z.is_file():
            with zipfile.ZipFile(z, "r") as zf:
                zf.extractall(G4_CKPT_DIR)
    for z in sorted(INPUT_ROOT.rglob("graph_*_fp16_bundle.zip")):
        if z.is_file():
            with zipfile.ZipFile(z, "r") as zf:
                zf.extractall(GRAPH_CKPT_DIR)

    g4_ms = sorted({p.parent for p in list(G4_CKPT_DIR.rglob("multispec_h100_*/best_weights.pt")) + list(INPUT_ROOT.rglob("multispec_h100_*/best_weights.pt"))})
    g4_fw = sorted({p.parent for p in list(G4_CKPT_DIR.rglob("forward_ms2_h100_*/best_weights.pt")) + list(INPUT_ROOT.rglob("forward_ms2_h100_*/best_weights.pt"))})
    gfw_all = sorted({p.parent for p in list(GRAPH_CKPT_DIR.rglob("graph_forward_*/best_graph_forward.pt")) + list(INPUT_ROOT.rglob("graph_forward_*/best_graph_forward.pt"))})
    gms_raw = sorted({p.parent for p in list(GRAPH_CKPT_DIR.rglob("graph_multispec_*/best_graph_multispec.pt")) + list(INPUT_ROOT.rglob("graph_multispec_*/best_graph_multispec.pt"))})
    gms_hits = []
    for p in gms_raw:
        mp = p / "metrics.json"
        if mp.exists():
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                if float(m.get("best_val_loss", 0.0)) > 1.5:
                    continue
            except Exception:
                pass
        gms_hits.append(p)
    gfw_v2 = [p for p in gfw_all if "graph_forward_v2" in p.name or "graph_forward_g4" in p.name]
    gfw_hits = gfw_v2 if len(gfw_v2) >= 3 else gfw_all
    print(f"[Init] Checkpoints: {len(g4_ms)} MS, {len(g4_fw)} FW, {len(gfw_hits)} GraphFWv2, {len(gms_hits)} GraphMS")
    return g4_ms, g4_fw, gfw_hits, gms_hits


def main() -> None:
    import torch
    print("[Init] CUDA:", torch.cuda.is_available(), "| Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    ensure_official_rdkit()
    repo_root = locate_repo()
    ms_hits, fw_hits, gfw_hits, gms_hits = discover_checkpoints()
    sys.path.insert(0, str(repo_root))
    os.chdir(repo_root)

    from scripts.extract_oof_v11_kaggle import run_oof_v11_extraction

    train_pq = find_first(INPUT_ROOT, "train.parquet")
    splits_pq = maybe_find_first(INPUT_ROOT, "pool_train_compact.parquet") or find_first(INPUT_ROOT, "cv_splits.parquet")
    npx_pq = maybe_find_first(INPUT_ROOT, "pool_npx_oof.parquet")

    run_oof_v11_extraction(
        input_root=INPUT_ROOT,
        train_parquet=train_pq,
        splits_parquet=splits_pq,
        npx_parquet=npx_pq,
        ms_hits=ms_hits,
        fw_hits=fw_hits,
        gfw_hits=gfw_hits,
        gms_hits=gms_hits,
        out_parquet=Path("/kaggle/working/oof_v11_full11ch.parquet"),
        n_ext_np=220,
        n_ext_gen=180,
        n_enveda_oof=250,
        top_n_save=40,
    )
    out_p = Path("/kaggle/working/oof_v11_full11ch.parquet")
    assert out_p.exists() and out_p.stat().st_size > 10_000
    print("[Done] Verified /kaggle/working/oof_v11_full11ch.parquet size:", out_p.stat().st_size)


if __name__ == "__main__":
    main()
'''


def stage_oof_v11() -> None:
    ds_sources = [
        "metric/rdkit-2026-3-3-wheel",
        f"{KAGGLE_USER}/{MODELS_DATASET_SLUG}",
        f"{KAGGLE_USER}/{CODE_DATASET_SLUG}",
        f"{KAGGLE_USER}/{G4_MODELS_DATASET_SLUG}",
        f"{KAGGLE_USER}/{GRAPH_MODELS_DATASET_SLUG}",
        "dmitriigluzdov/casmi26-natural-product-knowledge-table",
        "dmitriigluzdov/casmi26-pubchem-popularity-prior",
        "dmitriigluzdov/casmi26-fold-safe-fpnet",
        "ahmedberatozer/casmi26-v3-models",
        "taeyangg4/casmi26-extlib-gnps-full",
        "samartalwar/casmi-2026-spectral-library-massbankharmonized",
        "sanpier/casmi-spectrum-model-v1",
        f"{KAGGLE_USER}/casmi26-gms-rtx-v1",
        "ahmedberatozer/casmi26-v4b-models",
        "ahmedberatozer/casmi26-iceberg",
        "ahmedberatozer/casmi26-glacier",
        "ishankarnick/casmi-scorer-x1full",
        "taeyangg4/casmi26-fr3to25-clean",
        "ishankarnick/casmi26-vt0",
    ]
    d = Path("artifacts/kaggle_oof_v11_stage")
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    code_file = "casmi26_oof_extract_v11_gpu.py"
    (d / code_file).write_text(OOF_RUNNER_SCRIPT, encoding="utf-8")
    kn_meta = {
        "id": f"{KAGGLE_USER}/casmi26-oof-extract-v11-gpu",
        "title": "CASMI26 OOF Extract V11 GPU",
        "code_file": code_file,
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
    (d / "kernel-metadata.json").write_text(json.dumps(kn_meta, indent=2), encoding="utf-8")
    print(f"[Stage OOF-v11] Staged {kn_meta['id']} at {d} ({len(ds_sources)} datasets)")


if __name__ == "__main__":
    stage_oof_v11()
