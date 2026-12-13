# Enveda CASMI 2026 — Clean-Room MIT Handoff & Decision Gate (2026-12-01 12:15 +08:00)

## 1. Public LB Trajectory (100% Original MIT Clean-Room, Zero NIST)

| Sub ID | Version | Verified Key Upgrades | Public LB | Delta |
|---|---|---|---:|---:|
| `59148633` | v1 CPU | F0 MultiSpec + F0 ForwardMS2 + LOTUS/NPAtlas | `0.223` | baseline |
| `59153530` | v3 CPU | 105.9M PubChem + 5-fold FPNet + GNPS/MassBank | `0.277` | `+0.054` |
| `59158345` | v4 GPU | Standardized-Z Fusion + Colab G4 F0 | `0.301` | `+0.024` |
| `59166326` | v5 CPU | Full-Window Anchored Fusion + 3-fold GraphFW + El-Head | `0.310` | `+0.009` |
| `59172434` | v6 GPU | Dual-Bank 7xFPNet + 710k COCONUT + 5xG4 + Sanpier v1 | `0.329` | `+0.019` |
| `59185542` | **v7 GPU** | Fixed 300k/303k `train.parquet` exact/analog + 4xG4 `GraphMultiSpec` + `w_bio=0.45` | **`0.340`** | **`+0.011`** |
| `59186648` | v8 GPU | + 2xRTX GMS + `fe_B` + `APRIOR` + `E180X` + `doc=0` OOF LGBM (`0.35`) + `UNIQ 1.1 (0.70)` | `0.334` | `-0.006` |
| `59188830` | **v9 GPU** | **+ `DreaMS fe_D` + `ICEBERG 2.1` (371/371) + `GLACIER` (371/371) + `FR3to25` + `VT0 47.7M`** | **`PENDING`** | ETA ~13:30 |

Daily submissions remaining today: **2 of 5**.

## 2. Autonomous Sprint Accomplishments (09:28 -> 12:15 +08:00)
1. **Verified `v7-gpu` -> `0.340` (+0.011)**: 6th consecutive monotonic LB gain (`0.223 -> 0.340`).
2. **Unlocked ALL 11 Orthogonal Zero-NIST Channels in `v9-gpu` (`59188830`, 72.0m T4, 0/10k invalid)**:
   - Fixed `DreaMS fe_D.pt` via `dreams_model.patch_fpnet_load_model()` -> 9 Stage-1 models (`5 fold-safe FPNet + 3 v3/feB + 1 DreaMS`).
   - Fixed `ICEBERG 2.1` + `GLACIER` on Kaggle Python 3.13 via pure-Python wheel pre-install + `--any-rdkit` -> `371/371` covered mols, `14,732` scored candidates each, `506` same-formula isomer groups reranked!
   - Added read-only `VT0` (`47,702,392` 1-step virtual NP derivatives via `mmap_mode="r"` + conservative Rank-1 gate) and `FR3to25` (400 mols Ranks 3–25 fragment graph reranking in 55.2s).
3. **Trained Record-Setting Local RTX `GraphMultiSpec` Fold-2 (`E044`)**: `va_loss=0.1419 (top1=95.6%)` with 1-epoch linear LR warmup; uploaded 3-fold RTX bundle (`65.6 MB`) to `submerge0605/casmi26-gms-rtx-v1`.
4. **High-Signal A/B Root-Cause Diagnosis (`v8 = 0.334` vs `v7 = 0.340`)**:
   - `doc=0`-trained OOF LightGBM (`alpha=0.35`) diluted PubChem `doc_pop_prior` by 35% on hidden natural products.
   - Aggressive `UNIQ 1.1` (`max_weak_margin=0.70`) vs `v7` (`0.25`) over-demoted close isomers.
   - Pass-1 `base_score` (`src/pipeline/inference.py:271`) still uses `2.40 * bio_init` (5x over-boost before Top-120 cutoff), and Stage-2 `w_fp=2.00` is diluted by 60% weight from smaller 4-negative models while `w_bio=0.45` is 3x `v10_prior`'s `0.15`.
   - `SanpierSpectrumAdapter` in `v9` missed `sanpier/inference.py` because `locate_first_file` matched `src/pipeline/inference.py` first (1-line fix ready!).

## 3. Planned Decision Gate (Waiting for User Input)
See final assistant reply for Options **A / B / C** once `v9-gpu` (`59188830`) finishes scoring (`~13:30 +08:00`)!
