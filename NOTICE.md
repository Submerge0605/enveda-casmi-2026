# License, Clean-Room Provenance & Third-Party Attribution Notice

## 1. Repository Code License (MIT)
All original source code in this repository (`src/`, `colab/`, `notebooks/`, `tests/`) is written cleanly from scratch for the Kaggle **Enveda CASMI 2026 - Molecule ID From Mass Spectra** competition and released under the **MIT License** in compliance with Kaggle Winner License requirements.

No third-party Kaggle Notebook code is copied verbatim into our submission pipeline.

## 2. Strict Competition Compliance Safeguards
- **Zero NIST Policy**: Neither the NIST spectral library nor any model, feature table, or dataset derived from NIST is used. Legacy public datasets known to contain unfiltered NIST rows (`takumuhata/casmi26-extlib`) or undocumented weights (`agentili/casmi26-fr-reranker-blend`) are permanently excluded.
- **Mandatory Automated Filters**:
  - When loading `taeyangg4/casmi26-extlib-gnps-full`, our loader enforces `EXTLIB_NIST_CLEAN = True` to drop all 117 NIST-sourced records prior to indexing.
  - When loading `samartalwar/casmi-2026-spectral-library-massbankharmonized`, our loader enforces `~is_casmi_subset` filtering.
- **No Un-Provenanced LLMs**: Zero general-purpose LLMs are invoked anywhere in training or inference.
- **Official Metric Pin**: `rdkit==2026.03.3` with stereo-stripped `TautomerEnumerator().Canonicalize()` + `InChIKey[:14]`.

## 3. Audited Open External Data & Pretrained Weight Channels (Option A Clean-Room)
The following publicly shared Kaggle Datasets (all publicly available to all competition participants, audited in `state/external_data_audit.md`) may be mounted strictly as modular data/prior/checkpoint channels during Kaggle offline inference:

| Dataset / Asset | Provenance / License | Role in Clean-Room Pipeline |
|---|---|---|
| `enveda-CASMI26-molecule-id-mass-spectra` | Competition Host (`CC BY-NC 4.0`) | Official `train.parquet` (2.54M spectra) and `test.parquet` |
| `metric/rdkit-2026-3-3-wheel` | Kaggle Metrics (`BSD-3-Clause`) | Offline `rdkit==2026.03.3` wheel |
| `dmitriigluzdov/casmi26-natural-product-knowledge-table` | LOTUS 2026-04-13 (`CC BY 4.0`, Rutz et al., eLife 2022) + NPAtlas v2024_09 (`CC BY-NC 4.0`, van Santen et al., NAR 2022) | Natural-product membership, mass index & pathway prior |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` | PubChem (U.S. NLM Public Domain, Kim et al., NAR 2025) + LOTUS (`CC BY 4.0`) + NPAtlas (`CC BY-NC 4.0`) + COCONUT | 105.9M mass-sorted PubChem candidate pool & documentation prior |
| `dmitriigluzdov/casmi26-fold-safe-fpnet` | Identity-disjoint 5-fold FPNet on `train.parquet` (competition data terms + Apache 2.0 scripts) | Leak-free Stage-1 10,226-bit fingerprint retriever channel |
| `ahmedberatozer/casmi26-v3-models` | Public competition dataset (read-only `casmi.fpnet` architecture import, zero code copied) | Architecture loader for `fold-safe-fpnet` checkpoints |
| `taeyangg4/casmi26-extlib-gnps-full` | `CC BY-NC-SA 4.0` (GNPS/MassBank/MoNA/MSnLib) | External MS/MS overlay (**strictly with `EXTLIB_NIST_CLEAN=True`**) |
| `samartalwar/casmi-2026-spectral-library-massbankharmonized` | `CC BY-NC-SA 4.0` (MassBank harmonized) | External MS/MS overlay (**strictly with `~is_casmi_subset`**) |
| `sanpier/casmi-spectrum-model-v1` | `Apache 2.0` (public `train.py` & `model.py`) | Optional auxiliary neural scorer channel |
| `ishankarnick/casmi-scorer-x1full` | `CC BY-NC-SA 4.0` (210-ep `train.parquet`-only, `external_paths=[]`, zero NIST) | Optional auxiliary neural scorer co-loaded with `sanpier-v1` |
| `taeyangg4/casmi26-fr3to25-clean` | `CC BY-NC-SA 4.0` (clean retrain `fr_train_clean_v1.py`, SHA256 provenance, zero NIST) | Optional Ranks 3–25 fragment-graph reranker (preserves Ranks 1–2) |
| `ahmedberatozer/casmi26-v4b-models` | DreaMS (`fe_D.pt`, Bushuiev et al., Nature Biotech 2025, `MIT / CC-BY-4.0`, GeMS/MassIVE zero-NIST) + `fe_A/B.pt` (read-only dynamic binding, zero third-party code copied) | Stage-1 DreaMS + FPNet 10,226-bit fingerprint retriever channel |
| `ahmedberatozer/casmi26-iceberg` | ICEBERG 2.1 `msg_all` (Coley Group `ms-pred`, `MIT License`, MassSpecGym open-source checkpoint, zero-NIST) | Isolated subprocess post-ranker physical bond-breakage DAG isomer verifier |
| `ahmedberatozer/casmi26-glacier` | GLACIER `glacier.JointModel` (Coley Group `ms-pred`, `MIT License`, MassSpecGym open-source checkpoint, zero-NIST) | Isolated subprocess post-ranker physical fragmentation isomer verifier |
| `popwenman/casmi26-scorer-train-v80` | `Apache 2.0` (open Kaggle kernel on `train.parquet`) | Optional auxiliary neural scorer channel |
| `ishankarnick/casmi26-vt0` | `CC BY-NC-SA 4.0` (1-step virtual NP tier) | Optional conservative (`kmax=1`) Class 3 fallback pool |

## 4. Original Research & Modeling Contributions
1. **Zero-Leakage Connected-Component CV (`src/cv/split.py`)**: Resolves 1.584% tautomer key shifts and 2-hop chains across all 275,810 training structures.
2. **`MultiSpecContrastiveScorer` (`src/models/multispec_scorer.py`)**: Molecule-level cross-spectrum Attention Pooling Transformer with dual m/z + neutral-loss Fourier channels trained via Hard-Negative Isomer InfoNCE (`arXiv:2602.16507v2`).
3. **`ConditionalForwardMS2Verifier` (`src/models/forward_ms2.py`)**: FiLM-conditioned bidirectional (m/z + reverse neutral-loss) forward MS/MS spectrum predictor for Top-80 isomer verification.
4. **35-SMARTS Biosynthetic Class 3 Engine (`src/class3/`)**: Mass-delta and neutral-loss gated forward/reverse enzymatic natural-product enumeration.
5. **OOF Meta-Ranker & Counterfactual Auditing (`src/models/meta_ranker.py`, `src/pipeline/run_golden_eval.py`)**: Strictly out-of-fold calibrated listwise fusion verified with mass-matched counterfactual spectrum-swap tests (`arXiv:2611.28096v1`).
