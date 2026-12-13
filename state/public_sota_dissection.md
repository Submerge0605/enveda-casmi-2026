# Public SOTA (0.511) Dissection & Gold-Medal Gap Analysis

*Source: Direct source-code parsing of `casmi26-0-511-what-moved-the-board-77-arms.ipynb`, `spectra-to-structures-deep-eda-molecular-clues.ipynb`, and `analog-propagation-casmi-2026-baseline.ipynb` (2026-11-30).*

## 1. Leaderboard Landscape (as of 2026-11-28 10:01 UTC)
- **Silver Line (Rank 301)**: `0.510`
- **Public SOTA Fork Ceiling**: `0.511`
- **Gold Line (Rank 22)**: `0.524` (+0.013 above public 0.511, ~3–4 molecules moved from Rank 2 to Rank 1 on Public LB)
- **Leaderboard #1**: `0.562` (+0.051 above public 0.511 -> confirms huge headroom for genuine model improvements)

## 2. Truth from 77 Single-Knob Arms (205 Submissions)
- Out of 77 single-knob tweaks on the fixed public base:
  - Only **5** gained `>+0.002` (max `+0.006`).
  - **42** dropped score (worst `-0.047`).
- Conclusion: Tuning heuristics on the 12-layer public stack overfits the ~125-molecule Public LB and invites Private LB shake-up.

## 3. The 7 Real Structural Gains in Public 0.511
1. **0.465 Multi-Channel Retrieval Base**: 2.54M train entropy search + analog propagation + 712k COCONUT/PubChem/ChEBI/LIPID MAPS candidate pool + GLACIER/ICEBERG fusion.
2. **0.465 -> 0.472 Dual-Neural Scorers (`v1 + v80`) + Leader-Safe RRF**: Asymmetric fusion (`w_top=0.25` protecting Rank-1 library hits, `w_mid=0.75` lifting Ranks 2–25).
3. **0.472 -> 0.481 Physical Fragmentation + timsTOF Mass Calibration + Official `InChIKey14` Dedup**: $\le 2$-bond cleavage (`parallax_physical`), `-1.5 ppm` timsTOF center, tautomer-canonical dedup + LOTUS backfill.
4. **0.481 -> 0.495 Within-Test Molecular Network (`Omni-Adduct N-1c`) + Dual-Mode Neutral Mass Sync + NIST-Clean `ExtLib`**: Same-adduct modified-cosine graph across test molecules ($\lambda=0.35$), `[M+H]+`/`[M-H]-` neutral mass sync, and provenance-filtered GNPS external library (`EXTLIB_NIST_CLEAN=True`).
5. **0.495 -> 0.500 `P5 Tail` + `FR 3-25` + `APRIOR` + `UNIQ 1.1`**: Transformable analog prioritization, fragment-graph reranking on Ranks 3–25, empirical adduct-pattern prior, and cross-molecule Rank-1 collision resolution.
6. **0.500 -> 0.505 `NPX` + `E180X`**: LightGBM natural-product likeness classifier (stereo-free Morgan counts + descriptors) + demotion of `enveda-180` synthetic decoys.
7. **0.505 -> 0.511 `VT0` (`kmax=1`)**: 47.7M offline 1-step virtual natural products filtered by ppm window, conservatively capped at 1 insertion per molecule.

## 4. Our Gold-Medal Differentiation Blueprint (Targeting 0.525+)
1. **Molecule-Level Multi-Spectrum Contrastive Scorer (H100/A100)**: Public scorers (`v1`, `v80`, `x1full`) score spectra independently and optimize weak/general negatives. Our `MultiSpecContrastiveScorer` aggregates all collision energies & adducts per `molecule_id` via Attention Pooling, adds explicit neutral-loss Fourier channels, and trains with **Hard-Negative Isomer InfoNCE** (50%+ same-formula negatives, grounded in NeurIPS 2026 `arXiv:2602.16507v2`).
2. **timsTOF-Conditioned Bidirectional Forward MS/MS Verifier (H100/A100)**: Scores Top-80 same-formula isomers via forward + reverse neutral-loss fragmentation prediction conditioned on exact adduct & collision energy.
3. **High-Purity Biosynthetic Class 3 Engine**: Instead of noisy 47.7M brute-force derivatives, pairs exact $\Delta M$ + observed MS2 neutral loss with 27 enzymatic natural-product SMARTS reactions, triggered from both `train.parquet` and high-confidence **within-test network anchors**.
4. **Leak-Free OOF Meta-Ranker**: Replaces brittle cascaded rank-only heuristics with per-molecule standardized continuous features + regularized listwise linear/LambdaRank fusion validated on 1,500+ Golden Val molecules + counterfactual spectrum-dependence auditing (`arXiv:2611.28096v1`).
