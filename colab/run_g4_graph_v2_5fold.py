"""Colab G4 Blackwell 5-Fold Full-Capacity GraphForwardMS2 v2 Runner + Auto-Upload."""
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
    g_up_dir = Path("/content/kaggle_graph_upload")
    g_up_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = "."

    for fold in range(5):
        nm = f"graph_forward_g4_v2_f{fold}"
        out_dir = repo / "checkpoints" / nm
        drv_dir = drv_ckpt / nm
        if (drv_dir / "best_graph_forward.pt").exists() and not (out_dir / "best_graph_forward.pt").exists():
            shutil.copytree(drv_dir, out_dir, dirs_exist_ok=True)
        if (out_dir / "best_graph_forward.pt").exists():
            print(f"[Skip] {nm} already exists:", json.loads((out_dir / "metrics.json").read_text()))
            continue

        t0 = time.time()
        print(f"\n=== Starting {nm} (6L/384d/1024h + LayerNorm, 20 ep, bs=512) ===", flush=True)
        subprocess.check_call(
            [
                "python", "-u", "colab/train_graph_forward.py",
                "--val_fold", str(fold),
                "--out_dir", str(out_dir),
                "--epochs", "20",
                "--batch_size", "512",
                "--lr", "6e-4",
                "--gnn_dim", "384",
                "--n_gnn_layers", "6",
                "--head_dim", "1024",
                "--bin_width", "0.10",
                "--enveda180_keep", "0.25",
                "--max_specs_per_mol", "6",
                "--use_desc_norm",
                "--num_workers", "4",
            ],
            env=env,
        )
        shutil.copytree(out_dir, drv_dir, dirs_exist_ok=True)
        metrics = json.loads((out_dir / "metrics.json").read_text())
        print(f"[Saved] {nm} -> Drive in {(time.time()-t0)/60:.1f}m | {metrics}", flush=True)

    # Export all 5 folds in fp16 and upload to submerge0605/casmi26-graph-models-v1
    zpath = g_up_dir / "graph_forward_g4_v2_fp16_bundle.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for fold in range(5):
            nm = f"graph_forward_g4_v2_f{fold}"
            src = repo / "checkpoints" / nm
            ck = torch.load(src / "best_graph_forward.pt", map_location="cpu", weights_only=False)
            sd_fp16 = {
                k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
                for k, v in ck["model_state"].items()
            }
            tmp_pt = Path(f"/tmp/{nm}_fp16.pt")
            torch.save({"model_state": sd_fp16, "args": ck.get("args", {}), "val_cos": ck.get("val_cos", 0.0)}, tmp_pt)
            zf.write(tmp_pt, f"{nm}/best_graph_forward.pt")
            tmp_pt.unlink()
            if (src / "metrics.json").exists():
                zf.write(src / "metrics.json", f"{nm}/metrics.json")

    (g_up_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "CASMI26 GraphForwardMS2 Models v1",
                "id": "submerge0605/casmi26-graph-models-v1",
                "licenses": [{"name": "MIT"}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Upload] {zpath.name} ({zpath.stat().st_size/1e6:.1f} MB) -> submerge0605/casmi26-graph-models-v1", flush=True)
    subprocess.check_call(
        [
            "kaggle", "datasets", "version", "-p", str(g_up_dir),
            "-m", "All 5 full-capacity Colab G4 GraphForwardMS2 v2 folds F0..F4 (6L/384d/1024h + LayerNorm)",
            "--dir-mode", "zip",
        ]
    )
    print("[ALL DONE] 5-Fold Full-Capacity GraphForwardMS2 v2 trained & uploaded!", flush=True)


if __name__ == "__main__":
    main()
