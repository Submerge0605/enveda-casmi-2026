"""Colab G4 Blackwell 5-Fold Full-Capacity GraphMultiSpecContrastiveScorer Runner + Auto-Upload."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import torch


def main() -> None:
    repo = Path("/content/casmi26")
    os.chdir(repo)
    drv_ckpt = Path("/content/drive/MyDrive/Enveda_CASMI_2026/checkpoints")
    drv_ckpt.mkdir(parents=True, exist_ok=True)
    up_dir = Path("/content/kaggle_graph_ms_upload")
    up_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = "."

    for fold in range(5):
        nm = f"graph_multispec_g4_f{fold}"
        out_dir = repo / "checkpoints" / nm
        drv_dir = drv_ckpt / nm
        if (drv_dir / "best_graph_multispec.pt").exists() and not (out_dir / "best_graph_multispec.pt").exists():
            shutil.copytree(drv_dir, out_dir, dirs_exist_ok=True)
        if (out_dir / "best_graph_multispec.pt").exists():
            print(f"[Skip] {nm} already exists:", json.loads((out_dir / "metrics.json").read_text()))
            continue

        t0 = time.time()
        print(f"\n=== Starting {nm} (d512/L6 SpecTransformer <-> 6L/384d GINE, 18 ep, bs=256) ===", flush=True)
        subprocess.check_call(
            [
                "python", "-u", "colab/train_graph_multispec.py",
                "--val_fold", str(fold),
                "--out_dir", str(out_dir),
                "--epochs", "18",
                "--batch_size", "256",
                "--lr", "4e-4",
                "--d_model", "512",
                "--n_layers", "6",
                "--gnn_dim", "384",
                "--n_gnn_layers", "6",
                "--embed_dim", "512",
                "--enveda180_keep", "0.35",
                "--max_specs_per_mol", "8",
                "--n_hard_negs", "6",
                "--num_workers", "4",
            ],
            env=env,
        )
        shutil.copytree(out_dir, drv_dir, dirs_exist_ok=True)
        metrics = json.loads((out_dir / "metrics.json").read_text())
        print(f"[Saved] {nm} -> Drive in {(time.time()-t0)/60:.1f}m | {metrics}", flush=True)

    # Export all 5 folds in fp16 alongside existing GraphForwardMS2 v2 bundle OR into dedicated dataset
    zpath = up_dir / "graph_multispec_g4_fp16_bundle.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for fold in range(5):
            nm = f"graph_multispec_g4_f{fold}"
            src = repo / "checkpoints" / nm
            ck = torch.load(src / "best_graph_multispec.pt", map_location="cpu", weights_only=False)
            sd_fp16 = {
                k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
                for k, v in ck["model_state"].items()
            }
            tmp_pt = Path(f"/tmp/{nm}_fp16.pt")
            torch.save({"model_state": sd_fp16, "args": ck.get("args", {}), "val_loss": ck.get("val_loss", 0.0)}, tmp_pt)
            zf.write(tmp_pt, f"{nm}/best_graph_multispec.pt")
            tmp_pt.unlink()
            if (src / "metrics.json").exists():
                zf.write(src / "metrics.json", f"{nm}/metrics.json")

    print(f"[Exported] {zpath.name} ({zpath.stat().st_size/1e6:.1f} MB) ready!", flush=True)
    # Also copy into /content/kaggle_graph_upload so casmi26-graph-models-v1 holds BOTH GraphForwardMS2 v2 AND GraphMultiSpec!
    g_up = Path("/content/kaggle_graph_upload")
    if (g_up / "graph_forward_g4_v2_fp16_bundle.zip").exists():
        shutil.copy2(zpath, g_up / zpath.name)
        print("[Upload] Updating submerge0605/casmi26-graph-models-v1 with 5x GraphForwardMS2 v2 + 5x GraphMultiSpec...", flush=True)
        subprocess.check_call(
            [
                "kaggle", "datasets", "version", "-p", str(g_up),
                "-m", "5-Fold G4 GraphForwardMS2 v2 (6L/384d/1024h) + 5-Fold G4 GraphMultiSpec (d512/L6 + 6L/384d GINE)",
                "--dir-mode", "zip",
            ]
        )
        print("[ALL DONE] 5-Fold GraphMultiSpec trained & uploaded!", flush=True)


if __name__ == "__main__":
    main()
