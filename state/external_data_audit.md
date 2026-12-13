# External Data & Model Provenance Audit (17-Asset Full Public 0.511 Inventory)

> **Strict Competition Policy (Host update 2026-10-17, Discussions #750330, #748270, #760387, #761952)**:
> - Permitted: Open-source external data/weights including non-commercial licenses (`CC BY-NC`, `CC BY-SA`) **only if** provenance is traceable and training code/data are publicly documented & reproducible.
> - **Strictly Prohibited (Disqualification)**: NIST spectral library and any dataset, feature table, or model checkpoint trained on or derived from NIST; un-provenanced general open-weights LLMs (e.g., Qwen).

| Kaggle Slug | Size | Provenance / License | Role | NIST Clean? | Status |
|---|---:|---|---|---|---|
| `enveda-CASMI26-molecule-id-mass-spectra` | 3.04 GB | Host (`CC BY-NC 4.0`) | Official `train.parquet` (2.54M spectra) & `test.parquet` | YES | Approved |
| `metric/rdkit-2026-3-3-wheel` | 148.9 MB | Kaggle Metrics (BSD-3-Clause) | Offline `rdkit==2026.3.3` wheels | YES | Approved |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` | 80.42 GB | PubChem & LOTUS metadata/FPs | 106M PubChem tier + DocPrior | YES | Approved |
| `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` | 20.08 GB | `CC BY-NC-SA 4.0` (COCONUT/ChEBI/LMSD/ICEBERG/GLACIER/DreaMS) | Stage 1 retrieval pools & models (note: `fpnet_full1` is full-train, never use for local CV) | YES | Approved (infer only) |
| `ishankarnick/casmi26-vt0` | 4.54 GB | `CC BY-NC-SA 4.0` (47.7M 1-step pool derivatives) | Virtual natural-product tier (`kmax=1`) | YES | Approved (#761952) |
| `dmitriigluzdov/casmi26-fold-safe-fpnet` | 1.07 GB | 5 identity-disjoint FPNet checkpoints on `train.parquet` | Leak-free fingerprint scoring | YES | Approved |
| `ishankarnick/casmi26-vtlp` | 286.2 MB | `CC BY-NC-SA 4.0` (LOO pool route prior) | VT0 route prior logits | YES | Approved |
| `dmitriigluzdov/casmi26-natural-product-panel-benchmark` | 233.1 MB | `enveda-np-examples` (250 timsTOF NPs) | Local benchmark reference | YES | Approved |
| `taeyangg4/casmi26-extlib-gnps-full` | 210.9 MB | `CC BY-NC-SA 4.0` (198,581 GNPS/MassBank/MoNA/MSnLib) | External MS/MS overlay | **MUST FILTER 117 NIST rows** (`EXTLIB_NIST_CLEAN=True`) | Approved w/ filter |
| `dmitriigluzdov/casmi26-natural-product-knowledge-table` | 136.0 MB | 153,964 LOTUS + NPAtlas structures | NP membership & biosynthetic pathways | YES | Approved |
| `sanpier/casmi-spectrum-model-v1` | 55.9 MB | `Apache 2.0` (includes `train.py`/`model.py`) | Public neural scorer v1 | YES | Approved |
| `samartalwar/casmi-2026-spectral-library-massbankharmonized` | 47.9 MB | `CC BY-NC-SA 4.0` (139,744 MassBank; filter `~is_casmi_subset`) | External MassBank overlay (+124k spectra) | YES | Approved |
| `popwenman/casmi26-scorer-train-v80` | 36.6 MB | `Apache 2.0` open Kaggle kernel (`train.parquet`) | 80-epoch neural scorer v80 | YES | Approved |
| `sanpier/catalogue-experiment-saner` | 25.6 MB | Saner Turhaner calibration artifacts | Stage 1 combiner reference | YES | Approved |
| `ishankarnick/casmi-scorer-x1full` | 11.9 MB | `CC BY-NC-SA 4.0` (210-ep on `train.parquet`, zero external spectra) | VT0 neural reranker | YES | Approved |
| `bgunshui/casmi26-scorer-v2-model` | 11.9 MB | 80-ep `SpectrumCandidateModel` on 2.43M `train.parquet` | VT0 neural reranker | YES (check train code link) | Conditional |
| `taeyangg4/casmi26-fr3to25-clean` | 3.2 MB | `CC BY-NC-SA 4.0` (FRNet retrained on `train.parquet` + public DBs) | Ranks 3–25 fragment reranker | YES | Approved |
| `ahmedberatozer/casmi26-v4b-models` | ~1.2 GB | DreaMS `fe_D.pt` (Bushuiev et al., Nat Biotechnol 2025, `MIT / CC-BY-4.0`, pretrained on GeMS/MassIVE zero-NIST) + `fe_A/B.pt` (read-only dynamic binding, zero third-party code copied) | Stage-1 DreaMS + FPNet 10,226-bit fingerprint retriever | YES | Approved (v8+) |
| `ahmedberatozer/casmi26-iceberg` | 63.8 MB | ICEBERG 2.1 `msg_all` (Coley Group `ms-pred`, `MIT License`, MassSpecGym open-source weights) | Isolated subprocess post-ranker DAG isomer verifier | YES | Approved (v8+) |
| `ahmedberatozer/casmi26-glacier` | 58.3 MB | GLACIER `glacier.JointModel` (Coley Group `ms-pred`, `MIT License`, MassSpecGym open-source weights) | Isolated subprocess post-ranker fragmentation isomer verifier | YES | Approved (v8+) |
| `takumuhata/casmi26-extlib` *(legacy)* | 264.7 MB | Unfiltered GNPS+MassBank+MoNA | **DO NOT USE** (contains unfiltered NIST rows) | **NO** | **BANNED** |
| `agentili/casmi26-fr-reranker-blend` *(legacy)* | 3.2 MB | Undocumented weights provenance | **DO NOT USE** (replaced by `casmi26-fr3to25-clean`) | Unverified | **BANNED** |
