# Colab Pro (A100 / H100) 并行训练指南（Clean-Room MIT 零 NIST）

这两套模型同时服务 **Track A（主线冲榜 `v18-gpu`）** 与 **Track B（100% 原生可复现溯源基线 `v18-pure`）**：
1. `colab/train_hard_isomer_h100.py`：**同分子式 32 异构体双向 Cross-Attention 精排器**（直击 ~98% 同分子式错误，严格 5 折 `inchikey14` + 骨架互斥）。
2. `colab/train_neg_mode_verifier_h100.py`：**负离子专用 0.10 Da 碎片+中性丢失双头前向验证器**（覆盖 `266k+` `timsTOF` 负离子谱，填补 `ICEBERG 2.1 / GLACIER` 覆盖不到的 `7.25%` 负离子盲区）。

## Colab Pro 一键运行命令（A100 / H100，`--bf16`）

假设已将 `train.parquet`、`cv_splits.parquet` 挂载至 `/content/drive/MyDrive/casmi26/`，并将仓库同步至 `/content/casmi26`：

```bash
# 1. 安装依赖（与 Kaggle 一致使用 RDKit 2026.03.3）
pip install -q rdkit==2026.3.3 pyarrow

# 2. 训练同分子式 32 异构体 Cross-Attention 精排器（5 折，H100 每折约 25-35 分钟）
cd /content/casmi26
for FOLD in 0 1 2 3 4; do
  python colab/train_hard_isomer_h100.py \
    --train_parquet /content/drive/MyDrive/casmi26/train.parquet \
    --splits_parquet /content/drive/MyDrive/casmi26/cv_splits.parquet \
    --out_dir /content/drive/MyDrive/casmi26/hard_isomer_v1_bundle/hard_isomer_v1_f${FOLD} \
    --fold ${FOLD} --epochs 25 --batch_size 24 --n_isomers 32 --d_model 256 --bf16
done

# 3. 训练负离子专用双头前向 MS2 验证器（5 折，H100 每折约 12-18 分钟）
for FOLD in 0 1 2 3 4; do
  python colab/train_neg_mode_verifier_h100.py \
    --train_parquet /content/drive/MyDrive/casmi26/train.parquet \
    --splits_parquet /content/drive/MyDrive/casmi26/cv_splits.parquet \
    --out_dir /content/drive/MyDrive/casmi26/neg_fwd_v1_bundle/neg_fwd_v1_f${FOLD} \
    --fold ${FOLD} --epochs 30 --batch_size 128 --hid_dim 1024 --bf16
done
```

训练完成后将两个 `*_bundle` 目录直接打包上传为 Kaggle 私有数据集（如 `submerge0605/casmi26-isomer-neg-h100-v1`），即可在 `v18` 双轨推理中一键接入。
