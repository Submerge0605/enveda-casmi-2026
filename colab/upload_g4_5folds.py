"""Export all 5 Colab G4 Blackwell folds (F0..F4) in fp16 and upload to submerge0605/casmi26-g4-models-v1."""
from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import torch


def main() -> None:
    repo = Path("/content/casmi26")
    drv_ckpt = Path("/content/drive/MyDrive/Enveda_CASMI_2026/checkpoints")
    drv_ckpt.mkdir(parents=True, exist_ok=True)
    up_dir = Path("/content/kaggle_g4_upload")
    up_dir.mkdir(parents=True, exist_ok=True)

    for fold in range(5):
        zpath = up_dir / f"g4_fold{fold}_fp16_bundle.zip"
        if zpath.exists() and zpath.stat().st_size > 100_000_000:
            print(f"[Skip] {zpath.name} already staged ({zpath.stat().st_size/1e6:.1f} MB)", flush=True)
            continue
        names = [f"multispec_h100_f{fold}", f"forward_ms2_h100_010da_f{fold}"]
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for nm in names:
                src = repo / "checkpoints" / nm
                if not (src / "best_weights.pt").exists():
                    src = drv_ckpt / nm
                assert (src / "best_weights.pt").exists(), f"Missing checkpoint: {nm}"
                dst_drv = drv_ckpt / nm
                if not (dst_drv / "best_weights.pt").exists():
                    shutil.copytree(src, dst_drv, dirs_exist_ok=True)
                for fn in ("best_weights.pt", "desc_scaler.npz", "model_config.json", "metrics.json"):
                    fp = src / fn
                    if not fp.exists():
                        continue
                    if fn == "best_weights.pt":
                        sd = torch.load(fp, map_location="cpu", weights_only=True)
                        half_sd = {
                            k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
                            for k, v in sd.items()
                        }
                        tmp_pt = Path(f"/tmp/{nm}_fp16.pt")
                        torch.save(half_sd, tmp_pt)
                        zf.write(tmp_pt, f"{nm}/{fn}")
                        tmp_pt.unlink()
                    else:
                        zf.write(fp, f"{nm}/{fn}")
        print(f"[Export] {zpath.name}: {zpath.stat().st_size/1e6:.1f} MB", flush=True)

    (up_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "CASMI26 Colab G4 Full-Capacity Models v1",
                "id": "submerge0605/casmi26-g4-models-v1",
                "licenses": [{"name": "MIT"}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[Upload] Uploading all 5 G4 folds F0..F4 to submerge0605/casmi26-g4-models-v1...", flush=True)
    subprocess.check_call(
        [
            "kaggle", "datasets", "version", "-p", str(up_dir),
            "-m", "All 5 full-capacity Colab G4 folds F0..F4 (MultiSpec d512/L6 + ForwardMS2 h1024/B6 0.10Da)",
            "--dir-mode", "zip",
        ]
    )
    print("[DONE] All 5 G4 folds uploaded!", flush=True)


if __name__ == "__main__":
    main()
