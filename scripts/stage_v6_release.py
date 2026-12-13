"""Stage Clean-Room MIT Option A v6 (Full 5-Fold G4 + 5-Fold GraphForwardMS2 v2 + Spectral Entropy + Broad Analog + Sanpier)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from scripts.stage_kaggle_release import KAGGLE_USER, build_bundle_zip

CODE_DATASET_SLUG = "casmi26-cleanroom-code-v3"
MODELS_DATASET_SLUG = "casmi26-cleanroom-models-v1"
G4_MODELS_DATASET_SLUG = "casmi26-g4-models-v1"
GRAPH_MODELS_DATASET_SLUG = "casmi26-graph-models-v1"

V6_RUNNER_SCRIPT = '''"""Enveda CASMI 2026 — Clean-Room MIT Option A v6 Full 5-Fold Master Ensemble.

Upgrades over v5:
- Full 5-Fold Colab G4 Blackwell MultiSpec (d512/L6) + 5-Fold ForwardMS2 (h1024/B6 0.10 Da)
- Full 5-Fold 2D Molecular Graph GINE-MPNN GraphForwardMS2 v2 (auto-prefers v2 checkpoints if present)
- Hybrid Cosine + Spectral Entropy Similarity (Li et al., Nature Methods 2021) for exact & analog retrieval
- Cross-adduct same-polarity exact matching + broad +-150 Da NP analog sweep
- Orthogonal dynamic read-only Apache-2.0 SanpierSpectrumAdapter (train.parquet-only, zero NIST)
- Full-Window Anchored Fusion + 10-Element log1p Head + On-the-Fly Gap-Fill + Analog Tanimoto Prop
"""
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working/casmi26_repo_v6")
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


def locate_repo() -> Path:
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
    raise FileNotFoundError("Could not locate v6 clean-room code bundle!")


def discover_checkpoints() -> tuple[list[Path], list[Path], list[Path], list[Path]]:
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
    gfw_all = sorted(
        {p.parent for p in list(GRAPH_CKPT_DIR.rglob("graph_forward_*/best_graph_forward.pt")) + list(INPUT_ROOT.rglob("graph_forward_*/best_graph_forward.pt"))}
    )
    gms_raw = sorted(
        {p.parent for p in list(GRAPH_CKPT_DIR.rglob("graph_multispec_*/best_graph_multispec.pt")) + list(INPUT_ROOT.rglob("graph_multispec_*/best_graph_multispec.pt"))}
    )
    gms_hits = []
    for p in gms_raw:
        mp = p / "metrics.json"
        if mp.exists():
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                if float(m.get("best_val_loss", 0.0)) > 1.5:
                    print(f"[Init] Skipping unconverged GraphMultiSpec checkpoint {p.name} (val_loss={m.get('best_val_loss')})")
                    continue
            except Exception:
                pass
        gms_hits.append(p)
    # Prefer full-capacity v2 checkpoints if present; fall back cleanly to v1
    gfw_v2 = [p for p in gfw_all if "graph_forward_v2" in p.name or "graph_forward_g4" in p.name]
    gfw_hits = gfw_v2 if len(gfw_v2) >= 3 else gfw_all

    if g4_ms and g4_fw:
        print(f"[Init] Using Colab G4 Checkpoints! ({len(g4_ms)} MultiSpec + {len(g4_fw)} ForwardMS2 + {len(gfw_hits)} GraphForwardMS2 + {len(gms_hits)} GraphMultiSpec)")
        return g4_ms, g4_fw, gfw_hits, gms_hits

    ckpt_zip = maybe_find_first(INPUT_ROOT, "casmi26_checkpoints.zip")
    if ckpt_zip is not None and ckpt_zip.is_file():
        with zipfile.ZipFile(ckpt_zip, "r") as zf:
            zf.extractall(RTX_CKPT_DIR)
        search_root = RTX_CKPT_DIR
    else:
        search_root = INPUT_ROOT

    ms_hits = g4_ms or sorted({p.parent for p in search_root.rglob("multispec_*/best_weights.pt")})
    fw_hits = g4_fw or sorted({p.parent for p in search_root.rglob("forward_ms2_*/best_weights.pt")})
    return ms_hits, fw_hits, gfw_hits, gms_hits


def main() -> None:
    import torch
    print("[Init] CUDA available:", torch.cuda.is_available(), "| Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    ensure_official_rdkit()
    repo_root = locate_repo()
    print("[Init] Loaded Clean-Room v6 repo from:", repo_root)

    ms_hits, fw_hits, gfw_hits, gms_hits = discover_checkpoints()
    sys.path.insert(0, str(repo_root))
    os.chdir(repo_root)

    from notebooks.kaggle_optionA_cleanroom import run_optionA_cleanroom_inference

    test_pq = find_first(INPUT_ROOT, "test.parquet")
    train_pq = find_first(INPUT_ROOT, "train.parquet")
    splits_pq = maybe_find_first(INPUT_ROOT, "pool_train_compact.parquet") or find_first(INPUT_ROOT, "cv_splits.parquet")
    npx_pq = maybe_find_first(INPUT_ROOT, "pool_npx_oof.parquet")
    linear_meta = maybe_find_first(INPUT_ROOT, "meta_ranker_linear_no_e180.json")

    print("[Init] Mounted paths:")
    print("  test_pq        :", test_pq)
    print("  train_pq       :", train_pq)
    print("  multispec      :", [str(p) for p in ms_hits])
    print("  forward_ms2    :", [str(p) for p in fw_hits])
    print("  graph_forward  :", [str(p) for p in gfw_hits])
    print("  graph_multispec:", [str(p) for p in gms_hits])
    print("  meta_ranker    :", linear_meta)

    purespec_v17 = Path("configs/purespec_v17_meta.json")
    purespec_v16 = Path("configs/purespec_v16_meta.json")
    purespec_v15 = Path("configs/purespec_v15_meta.json")
    purespec_v14 = Path("configs/purespec_v14_meta.json")
    purespec_cfg = (
        purespec_v17
        if purespec_v17.exists()
        else (purespec_v16 if purespec_v16.exists() else (purespec_v15 if purespec_v15.exists() else (purespec_v14 if purespec_v14.exists() else None)))
    )
    use_v17 = purespec_v17.exists()
    # In v17, prune near-noise MultiSpec (0.044 OOF MRR) & trim 9x GraphMultiSpec -> 2 folds (saves ~20m visible / ~45m hidden!)
    eff_ms = None if use_v17 else (ms_hits if ms_hits else None)
    eff_gms = (gms_hits[:2] if len(gms_hits) > 2 else gms_hits) if use_v17 else (gms_hits if gms_hits else None)
    run_optionA_cleanroom_inference(
        test_parquet=test_pq,
        out_csv=Path("/kaggle/working/submission.csv"),
        input_root=INPUT_ROOT,
        splits_parquet=splits_pq,
        npx_parquet=npx_pq,
        train_parquet=train_pq,
        multispec_ckpt=eff_ms,
        forward_ckpt=fw_hits if fw_hits else None,
        graph_forward_ckpt=gfw_hits if gfw_hits else None,
        graph_multispec_ckpt=eff_gms if eff_gms else None,
        linear_meta_json=linear_meta,
        aprior_json=Path("configs/aprior_cleanroom.json"),
        lgbm_meta_json=purespec_cfg,
        enable_network=True,
        enable_class3=True,
        enable_collision_resolve=True,
        enable_pubchem_tier=True,
        enable_iceberg_glacier=True,
        enable_v4b_backbone=use_v17,
        w_v4b_post=0.48 if use_v17 else 0.0,
        w_cr1=0.14 if use_v17 else 0.0,
        w_formula_overlay=0.14 if use_v17 else 0.0,
        enable_as355=use_v17,
        enable_class3_agreement=use_v17,
        ice_budget_s=6000,
        gl_budget_s=3600,
        pubchem_max_per_query=240,
    )
    out_p = Path("/kaggle/working/submission.csv")
    assert out_p.exists() and out_p.stat().st_size > 1000, "submission.csv missing or too small!"
    print("[Done] Verified /kaggle/working/submission.csv size:", out_p.stat().st_size)


if __name__ == "__main__":
    main()
'''


def stage_v6(mode: str = "both", version_tag: str = "v6") -> None:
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
    ]
    ver_num = int("".join(ch for ch in version_tag if ch.isdigit()) or "6")
    if ver_num >= 8:
        ds_sources.extend([
            f"{KAGGLE_USER}/casmi26-gms-rtx-v1",
            "ahmedberatozer/casmi26-v4b-models",
            "ahmedberatozer/casmi26-iceberg",
            "ahmedberatozer/casmi26-glacier",
        ])
    if ver_num >= 9:
        ds_sources.extend([
            "ishankarnick/casmi-scorer-x1full",
            "taeyangg4/casmi26-fr3to25-clean",
            "ishankarnick/casmi26-vt0",
        ])
    if ver_num >= 17:
        ds_sources.extend([
            "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
            "aryanawasthiteykik/casmi26-gnps-community-cc0",
            "ishankarnick/casmi26-vtlp",
            "prvsiyan/casmi26-cr1-contrastive-weights",
        ])
    if ver_num >= 18:
        ds_sources.append("ishankarnick/casmi26-vtpid")

    targets = []
    if mode in ("both", "gpu"):
        targets.append((f"artifacts/kaggle_kernel_{version_tag}_gpu_stage", f"casmi26-clean-room-{version_tag}-gpu", f"CASMI26 Clean-Room {version_tag.upper()} GPU", f"casmi26_cleanroom_{version_tag}_gpu.py", "true"))
    if mode in ("both", "cpu"):
        targets.append((f"artifacts/kaggle_kernel_{version_tag}_cpu_stage", f"casmi26-clean-room-{version_tag}-cpu", f"CASMI26 Clean-Room {version_tag.upper()} CPU", f"casmi26_cleanroom_{version_tag}_cpu.py", "false"))

    for stage_dir, slug, title, code_file, enable_gpu in targets:
        d = Path(stage_dir)
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
        (d / code_file).write_text(V6_RUNNER_SCRIPT, encoding="utf-8")
        kn_meta = {
            "id": f"{KAGGLE_USER}/{slug}",
            "title": title,
            "code_file": code_file,
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": enable_gpu,
            "enable_tpu": "false",
            "enable_internet": "false",
            "dataset_sources": ds_sources,
            "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
            "kernel_sources": [],
        }
        (d / "kernel-metadata.json").write_text(json.dumps(kn_meta, indent=2), encoding="utf-8")
        print(f"[Stage {version_tag}] Staged {title} ({slug}) at {d} ({len(ds_sources)} datasets, gpu={enable_gpu})")


if __name__ == "__main__":
    import sys as _sys
    vtag = _sys.argv[1] if len(_sys.argv) > 1 else "v6"
    stage_v6("both", version_tag=vtag)
