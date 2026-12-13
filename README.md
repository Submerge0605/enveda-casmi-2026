# Enveda CASMI 2026 — Clean-Room MIT Solution

100% original MIT-licensed clean-room codebase (**Zero NIST**, **71/71 pytest passing**, **86 Python files / 19,634 LOC**) for the Kaggle **Enveda CASMI 2026 - Molecule ID From Mass Spectra** competition.

## Highlights

- **Public LB Trajectory**: Progressed across **19 complete Kaggle offline submissions** from **`0.223`** (`v1`) to peak **`0.423`** (`v18b-gpu`, `+0.200` net gain), with final stabilized submission **`0.417`** (`v20-gpu`).
- **Local Zero-Leakage Golden Val**: Built connected-component tautomer-deduplicated 5-fold CV (`rdkit==2026.03.3`, merging 1,625 tautomer twins across 275,810 structures). Class 2 NP250 MRR@25 improved from `0.2956` (mass-only baseline) to **`0.8902`**, with Counterfactual Mass-Matched Spectrum Swap delta leaping 12x (`+0.0254 -> +0.3318`).
- **4 Orthogonal Custom PyTorch Architectures (Zero PyG Dependency)**:
  1. `MultiSpecContrastiveScorer` (`src/models/multispec_scorer.py`): Multi-scale Fourier (`0.005–2000 Da`) + Pre-LN Transformer + `float32` cross-spectrum attention pooling + Hard-Negative Isomer InfoNCE.
  2. `ConditionalForwardMS2Verifier` (`src/models/forward_ms2.py`): FiLM-conditioned bidirectional (`m/z` + reverse neutral loss) `0.10 Da` (11,700-bin) forward MS/MS predictor.
  3. `GraphForwardMS2Verifier v2` (`src/models/graph_forward_ms2.py`): Pure-PyTorch 6-layer conditioned GINE-MPNN (`43.17M` params, 5-fold mean `val_cos = 0.5741`).
  4. `GraphMultiSpecContrastiveScorer` (`src/models/graph_multispec.py`): Peak-Attention Transformer paired with 6-layer 2D GINE-MPNN (`val_loss = 0.1336`, `95.8%` Top-1 on hard isomers).
- **High-Speed Retrieval & Biosynthetic Class 3 Engine**:
  - 100%-coverage `0.02 Da` CSR Fragment + Neutral-Loss inverted peak index (`+0.0831` local MRR, `17x` speedup to `8.1 ms/mol`) + 4-FP multi-topology analog propagation (`Morgan2 + Morgan3 + AtomPair + MACCS`).
  - 35 bidirectional enzymatic SMARTS reactions (`src/class3/biosynth_enum.py`) + SMARTS chemical stability filter (`0.04%` NP false-positive rate).
- **Strict Zero-NIST Compliance**: Automated `EXTLIB_NIST_CLEAN = True` guard drops all 117 NIST records from GNPS and enforces `~is_casmi_subset` on MassBank (full audit in [NOTICE.md](NOTICE.md) and [state/external_data_audit.md](state/external_data_audit.md)).

## Documentation & Deliverables

- [比赛全景复盘报告 (Markdown)](docs/CASMI2026_Retrospective.md)
- [比赛全景复盘报告 (交互式 HTML 可视化)](docs/CASMI2026_Retrospective.html)
- [面向 LLM 架构背景读者的新手入门指南 (Markdown)](docs/CASMI2026_Beginner_Guide_For_LLM_Engineers.md)
- [完整 62 组实验台账 (E001–E062)](state/experiments.md)
- [外部资产与合规声明](NOTICE.md)

## Repository Structure

```text
├── docs/          # Retrospective reports (MD & interactive HTML) and LLM-to-MS/MS beginner guide
├── src/           # Core library (41 files, 10,156 LOC): CV, inverted index, 4 neural models, Class 3, inference
├── scripts/       # OOF extraction, meta-ranker training, and Kaggle dataset/kernel staging (15 files)
├── colab/         # Multi-fold G4 Blackwell / H100 training pipelines (9 files)
├── notebooks/     # Clean-Room Option A Kaggle offline inference driver (2 files)
├── configs/       # Pure-text LightGBM boosters, APRIOR JSON weights, adduct & fold configs
├── state/         # Experiment log (E001–E062), decision log, EDA & CV summaries, compliance audit
├── tests/         # 71 automated pytest unit & regression tests (19 files)
├── NOTICE.md      # Full third-party dataset provenance & Zero-NIST compliance statement
└── pyproject.toml # Pinned dependencies (Python 3.12, rdkit==2026.03.3)
```

## Quick Verification

```bash
uv sync
uv run pytest -q
```

## License

All original source code and documentation in this repository are released under the [MIT License](LICENSE). Third-party open datasets mounted during Kaggle offline inference retain their respective licenses as documented in [NOTICE.md](NOTICE.md).
