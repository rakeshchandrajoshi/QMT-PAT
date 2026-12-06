# QMT-PAT

**Task-structured quantum–classical residual learning for patient-level multi-task gastritis classification**

This repository contains the final selected QMT-PAT configuration from the revised five-fold, five-seed experiment. It includes the patient-attention anchor, the complete quantum residual model, the implemented training objective, training and inference scripts, and aggregate results for this model only.

## Architecture

1. **Image features:** 768-dimensional, fold-specific fine-tuned ViT-B/16 embeddings. Fold-specific ViT feature caches serve as the input to this implementation.
2. **Patient-attention anchor:** masked four-head attention with four task-specific query vectors, trained once per fold and frozen during Stage 3.
3. **Quantum residual module:** four 24-angle encoders, a 16-qubit three-layer variational circuit, 48 analytic observables, and task-specific readout, context fusion and centred residual correction heads. Auxiliary classifiers support training.

The four outputs, in fixed order, are:

| Task | Classes, in index order |
|---|---|
| H. pylori status | negative, positive |
| Atrophy presence | non_atrophic, atrophic |
| Atrophy distribution | normal, antrum_predominant, corpus_predominant, antrum_and_corpus |
| Gastritis type | normal, type_A, type_B |

The anchor has 597,643 parameters. Stage 3 has 570,886 nominal trainable parameters (570,550 surrounding classical parameters and 336 circuit parameters). The latter count describes the implemented tensors, not independently identifiable quantum dimensions. The adjacent encoded Z-bias and first Euler Z angle are redundant; the last layer's final Z rotations are observationally inactive under the specified measurements. The circuit is retained as trained.

## Repository contents

```text
QMT-PAT/
├── README.md
├── requirements.txt
├── .gitignore
├── model.py        # PatientAttention, QuantumCore, QMT_PAT, exact loss and selected settings
├── data.py         # Patient-level splits, feature bags, sampling, masks, weights
├── metrics.py      # Evaluation and random-seed utilities
├── train.py        # Train and evaluate the selected final configuration only
├── predict.py      # Single-patient inference from cached embeddings
├── pytest.ini
├── tests/
│   └── test_model.py
└── results/
    ├── per_task_fold_seed_metrics.csv
    ├── seed_means.csv
    └── summary.csv
```

## Installation

The source experiment uses Python and PyTorch with PennyLane. The following commands configure an isolated environment:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The quantum simulator is PennyLane `lightning.qubit` on CPU, with analytic expectations (`shots=None`) and adjoint differentiation. The recorded PennyLane version is 0.45.1. The dependency specification pins the recorded PennyLane version and specifies compatible dependencies for the remaining packages. Stage 2 can use CUDA if available. Stage 3 runs on CPU.

## Input data format

Training operates on authorized EGID patient-level fold assignments and fold-specific ViT embeddings using the following directory layout:

```text
EGID_PROJECT/
├── data/
│   ├── image_index.csv
│   └── patient_folds.csv
└── features/
    └── vitb16_ft_published/
        ├── fold0.pt
        ├── fold1.pt
        ├── fold2.pt
        ├── fold3.pt
        └── fold4.pt
```

- `image_index.csv`: one row per image. Required columns: `patient_id`, `H_pylori_infection_status`, `Presence_of_atrophy`, `Distribution_of_atrophy`, `Gastritis_type`. Use the literal class strings listed above. All images of one patient must have the same labels.
- `patient_folds.csv`: one row per patient, with columns `Patient_ID` and `fold` (integer 0–4). Training uses the supplied patient-level assignments directly.
- `foldN.pt`: a trusted local PyTorch tensor of shape `(number_of_image_rows, 768)`, or a dictionary containing it under `features`. Every row must correspond exactly to the same row of `image_index.csv`. Each cache must have been produced by the matching fold-specific ViT encoder, without fitting on that fold's validation or test patients.
- Optional anchor checkpoints: `fold0.pt` through `fold4.pt` in a separate directory. Each must be a compatible state dictionary or a dictionary with `state_dict` or `model_state_dict`.

The repository distributes source code and aggregate metrics. Patient records, images, fold assignments, feature caches and trained weights are external inputs. Use trusted local `.pt` files.

## Final training protocol

For test fold `f`, validation is `(f + 1) % 5` and the remaining three folds are training folds. The same frozen anchor is used across all five Stage 3 seeds in a fold. Training samples up to 32 images per patient uniformly without replacement; evaluation retains up to 108 images at deterministic evenly spaced indices. Patient batch size is eight. Padding is excluded from attention.

The fixed fold-specific core learning rates are those selected in the source notebook using validation balanced accuracy, with validation macro-F1 as secondary criterion. The training script uses these selected settings directly.

| Test fold | Quantum core initial LR | Surrounding classical initial LR |
|---:|---:|---:|
| 0 | 0.003 | 0.0003 |
| 1 | 0.0003 | 0.0003 |
| 2 | 0.01 | 0.0003 |
| 3 | 0.01 | 0.0003 |
| 4 | 0.0003 | 0.0003 |

Stage 3 seeds: `42, 1042, 2042, 3042, 4042`. Anchor base seed: 42. Stage 3 uses AdamW (weight decay 0.0003), four helper-only warm-up epochs, up to 24 joint epochs, patience seven and global gradient clipping at 3.0. Cosine annealing advances during joint training only (minimum LR 0.000001). Validation BA selects the checkpoint, with macro-F1 as tie-breaker within the notebook's 0.0001 BA tolerance. Initialization and per-epoch RNG offsets follow the executed notebook.

The class-wise focal loss sums `-weight * smoothed_target * (1 - probability)**1.5 * log_probability` across classes and averages over patients. Label smoothing is 0.02. Class weights use the square root of inverse class frequency on training patients only, mean-normalized and clipped to [0.70, 1.60]. The warm-up objective is the mean helper loss; the joint objective is the mean final focal loss plus 0.25 times the mean helper focal loss and 0.002 times the task-averaged mean squared centred residual logits.

Run all 25 fold–seed configurations of the final model:

```bash
python train.py --root /path/to/EGID_PROJECT --output outputs/final_qmt_pat
```

By default the anchor is retrained once per fold, as in the supplied revised experiment. To use the matching saved anchor weights instead, specify `--anchor-dir /path/to/anchor_checkpoints`. For a single fold and seed, use `--folds 0 --seeds 42` and a fresh output directory. Partial runs do not constitute the full five-fold, five-seed endpoint.

Training writes fold-specific anchor weights, Stage 3 weights and training histories, and aggregate test metrics to the requested output folder. It will refuse a nonempty output folder to avoid mixing results. All selected seeds are fitted before test evaluation within a fold.

## Inference

Use the matching encoder, anchor and Stage 3 weights from the **same fold**. Input is one patient's nonempty `(N_images, 768)` embedding tensor (`.pt` or `.npy`), in the original image order.

```bash
python predict.py \
  --features patient_features.pt \
  --anchor outputs/final_qmt_pat/anchors/fold0.pt \
  --checkpoint outputs/final_qmt_pat/checkpoints/fold0_seed42.pt
```

The script prints JSON containing the predicted class and probabilities for each diagnostic task. It returns the four unconstrained predictions of the proposed model. No hierarchy postprocessing or seed ensemble is applied.

## Reported final-model results

The included CSVs contain aggregate scores regenerated from the final selected model predictions and checked against the corresponding fold–seed metrics. These are archived results of the executed experiment.

| Metric | Mean ± sample SD |
|---|---:|
| Balanced accuracy | 0.8081 ± 0.0126 |
| Accuracy | 0.8019 ± 0.0067 |
| Macro-F1 | 0.7994 ± 0.0085 |
| AUROC | 0.9155 ± 0.0032 |
| Average precision (reported AUPRC) | 0.8956 ± 0.0052 |

Metrics are averaged equally across tasks and folds for each seed, then summarized across the five seed means (sample SD, not SD over 25 runs). Binary AUPRC uses positive-class average precision; multiclass AUPRC uses macro one-vs-rest average precision. The original patient folds had been examined before the revised experiment; this remains an exploratory internal benchmark, not an independent confirmatory evaluation. The three atrophy-related labels have deterministic relationships within EGID. This software is for research, not clinical diagnosis.

## Checks

```bash
python -m pip install pytest
python -m pytest -q
```

Tests cover anchor shape/parameter count and padding masks, focal loss, patient sampling and class weights, fold splitting, selected configuration, and quantum forward/backward and parameter counts. The quantum test requires PennyLane and Lightning. Packaging validation: four nonquantum tests passed; Python syntax and CLI entry points were checked. The quantum runtime test is backend-dependent and was skipped in the packaging environment. The reported performance originates from the archived experiment.

## Provenance and release scope

Model and training functions originate from the executed `QMT_PAT_Final_5Fold_5Seed (2).ipynb`, retaining its final selected quantum branch and state-dictionary names. The implementation corresponds to the revised experiment, with 570,550 surrounding Stage 3 parameters. Its scope is patient-level training and inference from fold-specific ViT embeddings, with archived internal cross-validation results.
