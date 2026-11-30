# Multi-target QSAR pipeline for HDAC inhibitors

Multi-task regression of inhibitory potency (pIC50) against the **nine human HDAC
isoforms**, with a focus on Class I (HDAC1, 2, 3, 8). The pipeline predicts all nine
targets from a SMILES string, is evaluated **out-of-distribution** through a
cluster-based split, and ends with activity imputation and a Class I selectivity score.

The model is a **D-MPNN** (Yang et al. 2019) trained as a multi-task regressor with an
uncertainty-weighted loss and a self-supervised pre-trained encoder, compared against a
single-task LightGBM fingerprint baseline and fused with it by a per-isoform Ridge
meta-learner.

## Installation

```bash
pip install -r requirements.txt
```

Install `torch` and `torch-geometric` with the build matching your CUDA version. The
`hdbscan` package is optional: it is only used for the DBCV score when the split is
recomputed from scratch.

## Running

Open `main.ipynb` and run the cells in order. All required data ships with the
repository. The D-MPNN requires a GPU; everything else runs on CPU.

After the run, `figures.ipynb` regenerates the per-isoform figures and the validation
loss curves. All artefacts are written to `outputs/`, one subfolder per stage:

| Folder | Contents |
|---|---|
| `outputs/split/` | UMAP split visualisation, split-difficulty comparison, random-split baseline metrics. |
| `outputs/baseline/` | LightGBM test metrics and out-of-fold predictions. |
| `outputs/dmpnn/` | Per-seed CV history, CV results, OOF predictions, fold weights and task weights (`seed<N>_*`), `seed_summary.csv`, `seed_protocol_comparison.csv`, `ensemble_oof.npz`, test metrics and parity plot of the aggregated predictor, loss curves. |
| `outputs/stacking/` | Per-isoform metrics and parity plot of the stacked model. |
| `outputs/comparison/` | Per-isoform tables, ranking metrics and final comparison of the three models. |
| `outputs/screening/` | Scored dataset, BitterDB predictions and top-compound figures. |
| `outputs/applicability/` | Error-vs-similarity calibration on development data (`calibration.*`), the same curve on the held-out test set as an external check (`calibration_test_check.*`), domain-annotated screening library. |
| `outputs/model/` | `inference_bundle.pt`. |

Standalone inference on new molecules:

```bash
python s7_inference.py --bundle outputs/model/inference_bundle.pt --in compounds.csv \
                       --smiles-col smiles --out predictions.csv --device cuda
```

## Data and the reference split

| Path | Contents |
|---|---|
| `data.xlsx` | 7,517 molecules with pIC50 on the nine HDAC isoforms (ChEMBL). |
| `bitter.csv` | 1,041 bitter compounds (BitterDB), external control library. |
| `split/*_set_multitarget.csv` | Reference partition: train 6,063 / val 794 / test 660, 1,242 groups. |
| `pretrained/ssl_encoder_dmpnn.pt` | Pre-trained D-MPNN encoder (11 tensors, `hidden_dim=160`). |

**The split is versioned on purpose.** UMAP + HDBSCAN do not return the same partition
across versions of numpy, scikit-learn and scipy: recomputing it on a different stack
yields 1,199 groups and 755 test molecules instead of 1,242 and 660, and every
downstream number changes. The first cell loads `split/` when present and only
recomputes the split in its absence.

The chemical-group id of each molecule is stored in the `Cluster` column.

## Repository layout

The modules are numbered in the order in which `main.ipynb` uses them; `main.ipynb`
itself holds no function definitions — every function lives in `s0`-`s9` and is just
called from the notebook. Inside each file the functions appear in call order, with the
entry point called by the notebook last.

| File | Role |
|---|---|
| `main.ipynb` | End-to-end pipeline: split, baseline, split comparison, D-MPNN, stacking, per-isoform analysis, inference, selectivity screening. |
| `figures.ipynb` | Regenerates the paper figures and the validation loss curves from the artefacts in `outputs/`. |
| `s0_config.py` | Shared constants: isoforms, target columns, SMILES and group columns, Class I isoforms, underpowered-n threshold. |
| `s1_split.py` | Morgan fingerprints, UMAP + HDBSCAN clustering, best-of-N KS split, distribution plots, split-vs-random UMAP visualization. |
| `s2_metrics.py` | Pooled and per-isoform metrics, parity plots, ranking metrics and EF@10%, the LightGBM/D-MPNN/stacking comparison table. |
| `s3_baseline.py` | LightGBM baseline (`run_lgbm_baseline`): test predictions and out-of-fold predictions. |
| `s4_dmpnn.py` | Graph featurisation, 25 global descriptors, augmentation, and the D-MPNN model. |
| `s5_training.py` | Shared grouped k-fold generation, training with SWA and early stopping over several seeds (`train_dmpnn`), global seeding, seed ensembling (`ensemble_view`) and protocol comparison, fold-ensemble prediction. |
| `s6_stacking.py` | Per-isoform non-negative Ridge meta-learner on out-of-fold predictions. |
| `s7_inference.py` | Inference bundle export and prediction on new SMILES (also a command-line tool). |
| `s8_screening.py` | Class I selectivity score, BitterDB cleaning, zinc-binding-group detection and drug-likeness, top-compound tables. |
| `s9_applicability.py` | Applicability domain: nearest-neighbour similarity, error-vs-similarity calibration, prediction clipping, screening-library annotation (`run_applicability`). |

## Method summary

- **Split.** Feature-based Morgan fingerprints (radius 3, 2048 bit) → UMAP on the
  Jaccard distance → HDBSCAN. Noise points become singleton groups, so no data is
  discarded and structurally isolated molecules cannot leak. Among candidate group
  splits, the one whose per-isoform pIC50 distributions overlap most closely is
  retained (largest aggregated Kolmogorov–Smirnov p-value). Median nearest-neighbour
  Tanimoto similarity from test to training: **0.63**, against 0.81 for a random split.
  Selecting the most distribution-balanced of the candidate partitions makes the test set
  the most representative of those sampled, so its figures are an upper bound for an
  arbitrary group split; the cross-validated figures are the conservative estimate.
- **Folds.** The five cross-validation folds are generated once (best of 30 size-balanced
  greedy assignments, scored by the same KS criterion) and **shared by the baseline and
  the graph model**, so both sets of out-of-fold predictions entering the stacking live on
  the same partition.
- **Baseline.** Nine independent single-task LightGBM regressors on Morgan fingerprints.
- **Graph model.** D-MPNN, `hidden_dim=160`, four message-passing layers, Set2Set
  readout, 25 RDKit global descriptors standardised per fold. Target z-scoring per
  isoform (estimated on the fold training set only) are active, and the deployed
  predictor averages every fold of every seed (3 x 5 = 15 models) rather than selecting
  one seed;
  the fingerprint is deliberately not appended to the global block. The global
  descriptors are concatenated to the graph embedding **after** the Set2Set readout,
  inside the prediction head, so no whole-molecule feature enters message passing.
- **Atom and bond features.** The descriptor list is the standard one: 26 atom features
  (atom type, degree, total H, aromaticity, in-ring, hybridisation, formal charge,
  chirality, membership of 3- to 7-membered rings, total valence, radical electrons) and
  8 bond features (bond type, conjugation, in-ring, stereochemistry). The implementation
  reports `node_in_features=29` and `edge_in_features=10` because `one_hot_encoding`
  appends a trailing "other" slot to each one-hot block, in particular three on atoms (atom type,
  hybridisation, chirality) and two on bonds (bond type, stereochemistry). Since every
  block sums to exactly one, those five columns are linearly dependent on the rest and
  add no representational capacity: their contribution is absorbable into the bias, and
  the bond-type slot is identically zero across this dataset. The encoding is therefore
  informationally equivalent to the 26/8 formulation, only over-parameterised by five
  redundant columns.
- **Training.** AdamW (lr 5e-4, weight decay 0.01), gradient clipping at 1.0, plateau
  scheduler (floor 1e-6), at most 120 epochs with early stopping at 18, edge dropout 0.10
  and node masking 0.05 resampled every epoch. SWA is scheduled from epoch 90, i.e. three
  quarters of the *maximum* budget, so folds that early-stop before then never reach the
  averaging phase: in the published run ten of the fifteen folds are single-epoch models.
- **Aggregation.** Fold predictions de-standardised and averaged with weights
  proportional to the inverse validation MSE, then a non-negative per-isoform Ridge
  meta-learner fitted on out-of-fold predictions. The meta-learner input is the
  concatenation of both models' nine predictions (18 features), so each isoform may borrow
  from the predicted profile across the family; coefficients are constrained non-negative
  and the ridge penalty is chosen per isoform by inner cross-validation.
- **Applicability domain.** Nearest-neighbour Tanimoto similarity to the training set on
  the same Morgan fingerprints used by the split, with the threshold calibrated on
  measured error rather than assumed, **on development out-of-fold data only**. The
  held-out test set is calibrated separately and used purely as an external check, so it
  never informs the domain. Predictions are clipped to the development-set pIC50 range and
  the clipped rows are flagged.

## Results

On the held-out out-of-distribution test set (published run):

| Model | R² (pooled) | MSE | Spearman | macro-R² |
|---|---|---|---|---|
| LightGBM (baseline) | 0.372 | 0.797 | 0.596 | 0.231 |
| D-MPNN (3-seed ensemble) | 0.473 | 0.669 | 0.683 | 0.387 |
| Stacking (D-MPNN + LightGBM) | 0.485 | 0.654 | 0.677 | 0.387 |

The D-MPNN is the headline result: it beats a strong single-task baseline by **+0.101**
pooled R² and rescues isoforms the baseline cannot predict at all (HDAC9: −0.078 →
**+0.495**). Stacking refines the pooled estimate by a further +0.012 and the Class I band
by +0.005, but is flat on macro-R² and marginally behind on Spearman — the graph model
already captures what the fingerprint representation has to contribute.

Dispersion across the three seeds, each a five-fold ensemble
(`outputs/dmpnn/seed_protocol_comparison.csv`):

| protocol | CV OOF R² | test R² | MSE | Spearman |
|---|---|---|---|---|
| seed 0 | 0.392 | 0.467 | 0.676 | 0.679 |
| seed 1 | 0.385 | 0.476 | 0.666 | 0.687 |
| seed 2 | 0.381 | 0.456 | 0.690 | 0.668 |
| **seed ensemble (3)** | **0.420** | **0.473** | **0.669** | **0.683** |

Single seeds: 0.466 ± 0.010, spread 0.020. The ensemble is carried forward because it
involves no selection step at all.

**Why the split matters.** With the same baseline, the same molecules and the same
split sizes, changing only the partitioning criterion:

| | random split | cluster-based split |
|---|---|---|
| median NN similarity | ~0.81 | ~0.63 |
| R² (pooled, LightGBM) | **0.653** | **0.372** |
| MSE | 0.468 | 0.797 |
| Spearman | 0.811 | 0.596 |

A random split inflates R² by **+0.281**. This is reproduced by the split-comparison cell of `main.ipynb` (cell 6).

## Applicability domain

The domain threshold is **measured, not assumed**, and measured on development data
alone. Out-of-fold predictions are binned by nearest-neighbour Tanimoto similarity to the
training set — computed with each molecule's own cluster excluded, so a compound cannot be
supported by its own group — and the error is computed in each bin
(`outputs/applicability/calibration.csv` and `calibration.png`):

| NN-Tanimoto | n (observations) | RMSE | R² |
|---|---|---|---|
| 0.15–0.25 | 91 | 1.454 | −0.084 |
| 0.25–0.35 | 696 | 1.210 | 0.042 |
| 0.35–0.45 | 1916 | 1.109 | 0.252 |
| 0.45–0.55 | 2776 | 0.830 | 0.463 |
| 0.55–0.65 | 3102 | 0.829 | 0.463 |
| 0.65–0.80 | 3906 | 0.758 | 0.519 |
| 0.80–1.00 | 1338 | 0.716 | 0.531 |

Below 0.45 the RMSE exceeds one pIC50 unit and below 0.35 R² is indistinguishable from zero: the ranking is uninformative there. 
**The threshold is set at 0.45.**

The held-out test set is calibrated separately and never enters the threshold, so the
domain definition is independent of it (`calibration_test_check.csv`). As an external
check it reproduces the same monotonic relation, RMSE falling from 0.99 in the 0.25–0.45
range to 0.64 above 0.80, with per-bin R² rising to 0.63; its similarity never drops below
0.27, so it could not populate the low-similarity bins in any case, which is the second
reason the out-of-fold predictions are the ones that fix the threshold.

**Applied to the BitterDB control library:**

| | value |
|---|---|
| compounds | 1041 |
| median NN-Tanimoto to training | **0.253** |
| inside the domain (≥ 0.45) | **63 (6.1%)** |
| predictions clipped to the development range | 5 |
| predicted mean Class I > 6 (1 µM) | 4 |
| **in domain *and* predicted > 6** | **0** |

94% of the library sits outside the domain, and no compound is both inside the domain and
predicted active, since the most potent in-domain prediction is 5.71. The unfiltered top-15 by
selectivity score has a median NN-Tanimoto of 0.26, roughly a third of the training
similarity the test set enjoys, so that ranking is not interpretable as a hit list.

Two artefacts of the unfiltered pipeline that the domain filter removes: predictions fell
as low as **pIC50 −9.11**, which is not physically meaningful, and the selectivity score
`mean(Class I) − max(others)` structurally penalises pan-HDAC chemotypes, since a
hydroxamate raises both terms and nets out near zero.

## Reproducibility notes

- The split, the LightGBM baseline and the split comparison are **deterministic** and
  reproduce exactly from the shipped artefacts.
- `set_global_seed` seeds python, numpy, torch and cuDNN, and the training DataLoader is
  given a seeded generator and `worker_init_fn`, so the per-epoch graph augmentation is
  reproducible.
- **D-MPNN training is still not bit-reproducible**: the scatter operation in message
  passing uses `atomicAdd` on CUDA, whose accumulation order is not fixed, and early
  stopping and SWA turn small numerical differences into different stopping epochs. The
  observed spread across seeds is 0.020 pooled R² (0.466 ± 0.010), of the same order as
  the differences between some of the architectures compared during selection. Report
  **the ensemble together with the single-seed dispersion**, never a single best run:
  `N_SEEDS` and `DMPNN_AGG` are set in the configuration cell (cell 7), and the training
  cell (cell 8) evaluates every seed, writes `seed_summary.csv` and
  `seed_protocol_comparison.csv`, and carries forward either the 15-model ensemble
  (`DMPNN_AGG='ensemble'`, the default) or the best-CV single seed
  (`DMPNN_AGG='selected'`).
- The loss-curve figures come from the published run, so the curves are truncated at
  different epochs: each fold stops at its best epoch plus the early-stopping patience of
  18, and only a fold that survives to epoch 90 enters the SWA phase and runs to the full
  budget. In the published run five of the fifteen folds reach it. The curves flatten
  rather than turn upwards, which is the point of the figure.
- Feature dimensions are `node_in_features=29` and `edge_in_features=10`, and the global
  block holds 25 RDKit descriptors. These are the dimensions encoded in the pre-trained
  checkpoint (`W_i` is `160 × 39`, `W_o` is `160 × 189`), so the trailing one-hot slots
  described under *Atom and bond features* cannot be dropped without re-deriving the
  checkpoint.
- **Zinc-binding-group detection** (`s8_screening.py`) assigns each molecule a single
  ZBG: `zbg_hit` returns the *first* match in the priority order of `ZBG_SMARTS`, so a
  molecule bearing several groups is counted once, under the highest-priority one. Use
  `zbg_all_hits` for per-chemotype prevalence, where a molecule may count in several
  groups. The two give materially different tables (e.g. catechol: 235 independent
  matches against 35 first-hits, the rest being masked by a hydroxamic acid elsewhere in
  the molecule), so any reported percentage must state which convention it uses.
