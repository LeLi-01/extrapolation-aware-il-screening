# Extrapolation-aware machine-learning screening of ionic liquids for thiol pre-removal in biological desulfurization
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.ces.2026.125983-blue)](https://doi.org/10.1016/j.ces.2026.125983)

[中文说明](README.zh-CN.md) · [Citation](#citation) · [License](#license)

A reproducible research codebase for the paper *"Extrapolation-aware machine-learning screening of ionic liquids for thiol pre-removal in biological desulfurization"* (Chemical Engineering Science, under revision).

This repository implements the full computational workflow: (1) cleaning a compiled H₂S–ionic-liquid (IL) solubility dataset, (2) RDKit descriptor-based feature engineering, (3) random-split and leave-one-ionic-liquid-out cross-validation (LOIO-CV) of four regression models, and (4) reliability-calibrated virtual screening of 72 candidate ILs (the Tier–Range–LOIO framework).

> **Note.** The models predict **H₂S solubility** (mole fraction), which is used only as a *proxy* indicator for screening thiol pre-absorption ILs. They do **not** directly predict thiol solubility or thiol/H₂S selectivity.

---

## Contents

- [Overview](#overview)
- [Key results](#key-results)
- [Repository structure](#repository-structure)
- [Software environment](#software-environment)
- [Data sources](#data-sources)
- [Installation](#installation)
- [Reproducing the computational workflow](#reproducing-the-computational-workflow)
- [Testing](#testing)
- [Citation](#citation)
- [License](#license)
- [Reproducibility notes](#reproducibility-notes)

---

## Overview

Thiols coexisting with H₂S in energy gases inhibit biological desulfurization (BDS) by suppressing sulfur-oxidizing bacteria and altering the surface properties of biogenic sulfur nanoparticles. This work proposes an IL-based pre-absorption strategy to intercept thiols upstream of the BDS unit, and uses H₂S-in-IL solubility data as a data-rich proxy system to screen candidate IL absorbents before expensive thiol-specific experiments.

Because the central scientific question is **whether models trained on known ILs can generalize to structurally unseen ILs**, the workflow pairs conventional random splitting with **LOIO-CV** (grouping by IL identity so that each fold tests an IL never seen during training), and evaluates candidate reliability with three orthogonal signals:

1. **Tier** — chemical-space distance between a candidate IL and the training set;
2. **Range** — inter-model prediction disagreement across XGBoost, RF, SVR, and GPR;
3. **LOIO-CV back-testing** — IL-level generalization of chemically related reference systems.

## Key results

Random-split vs. LOIO-CV performance (all values in mole fraction; LOIO-CV metrics are global across 1,280 points / 26 ILs):

| Model   | Random-split R² (mean ± std) | LOIO-CV R² | R² gap | Random-split RMSE | LOIO-CV RMSE |
|---------|------------------------------|------------|--------|-------------------|--------------|
| XGBoost | 0.9790 ± 0.0057              | 0.7224     | 0.2566 | 0.0242            | 0.0896       |
| RF      | 0.9657 ± 0.0078              | 0.6720     | 0.2937 | 0.0309            | 0.0974       |
| SVR     | 0.8845 ± 0.0338              | 0.7292     | 0.1553 | 0.0564            | 0.0885       |
| GPR     | 0.8821 ± 0.0248              | 0.7267     | 0.1554 | 0.0573            | 0.0889       |

The Tier–Range–LOIO screening of 72 candidates (51 known-ion new combinations + 21 new-anion combinations) identified `[HMIM][L-lactate]` and `[BMIM][L-lactate]` as high-reliability proxy-screening candidates, and `[BMIM][TFA]` as a secondary candidate.

## Repository structure

```
project/
├── README.md / README.zh-CN.md     # this file / Chinese version
├── CITATION.cff                    # citation metadata
├── requirements.txt                # pinned Python dependencies
├── data/
│   ├── zhao_data.csv               # cleaned dataset (1,280 points, 26 ILs)
│   └── Hydrogen sulfide ... .xlsx  # raw compiled dataset (see Data sources)
├── models/                         # generated assets (*.pkl / *.npy), NOT committed
│   ├── vs_models.pkl               # the four trained models
│   ├── scaler.pkl / *.npy          # scaler + feature masks + feature matrices
├── outputs/                        # evaluation & screening results (CSV)
│   ├── loio_cv_model_comparison.csv
│   ├── loio_cv_*_per_il.csv
│   ├── random_split_model_comparison.csv
│   └── virtual_screening_full_{303,313}K.csv
├── src/
│   ├── preprocess.py               # data cleaning + SMILES mapping + RDKit descriptors
│   ├── evaluate.py                 # random-split baseline + LOIO-CV
│   ├── train.py                    # final 4-model training + asset persistence
│   ├── predict.py                  # 72-candidate virtual screening (Tier–Range–LOIO)
│   └── inference.py                # unified inference API
└── tests/
    ├── test_inference.py
    └── test_predict.py
```

## Software environment

Developed and tested with **Python 3.13** (macOS, arm64). All dependencies are pinned in `requirements.txt`:

| Package      | Version    |
|--------------|------------|
| numpy        | 2.1.3      |
| pandas       | 2.2.3      |
| scikit-learn | 1.6.1      |
| xgboost      | 2.1.1      |
| rdkit        | 2025.3.6   |
| shap         | 0.51.0     |
| matplotlib   | 3.10.0     |
| joblib       | 1.4.2      |
| openpyxl     | 3.1.5      |
| pytest       | 8.3.4      |

Python 3.10 or later should work; RDKit descriptors are version-sensitive, so **RDKit must be pinned to 2025.3.6** to reproduce the exact feature order (217 descriptors per ion). `src/inference.py` verifies the runtime descriptor order against the saved `models/descriptor_names.npy` anchor and refuses to run on a mismatch.

> `shap` and `matplotlib` support the SHAP interpretability analysis and result plotting. The Streamlit web interface is developed separately and is **not** part of this reproducible release.

## Data sources

- **`data/zhao_data.csv`** — the cleaned modeling dataset (1,280 rows, 26 ILs). Columns: `No, ID, CID, Cation, AID, Anion, T(K), P(bar), Solubility, Method, Reference, IL_ID`. Compiled from published H₂S-in-IL solubility measurements; the `Reference` column indexes the manuscript's reference list (13 distinct sources).
- **`data/Hydrogen sulfide solubility in ionic liquids (ILs).xlsx`** — the raw compiled spreadsheet (sheet `Database`) from which `zhao_data.csv` is derived. It aggregates third-party published experimental solubility data.

**Data usage and redistribution note.** The underlying H₂S–IL solubility measurements are third-party published experimental data, aggregated and cited via the `Reference` column (which indexes the manuscript's reference list). The MIT License in this repository applies **only to the self-developed source code**; the third-party data is redistributed here for reproducibility and follows its original license terms.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

The trained model assets (`models/*.pkl`, `models/*.npy`) are **not** committed. To run inference you must first regenerate them with the pipeline below.

## Reproducing the computational workflow

All pipeline scripts are run from the **project root**. Each stage consumes the previous stage's outputs.

### 1. Data cleaning and feature engineering

Reads the raw Excel, cleans and deduplicates it, maps SMILES, computes RDKit descriptors, and writes the feature matrices and masks.

```bash
python src/preprocess.py
# → data/zhao_data.csv
# → models/{X_raw.npy, y_raw.npy, IL_ID.npy, nan_cols_mask.npy, var_mask.npy}
```

> Requires the raw compiled dataset `data/Hydrogen sulfide solubility in ionic liquids (ILs).xlsx`.

### 2. Model evaluation (random split + LOIO-CV)

```bash
python src/evaluate.py
# → outputs/random_split_model_comparison.csv
# → outputs/loio_cv_{XGBoost,RF,SVR,GPR}_per_il.csv
# → outputs/loio_cv_model_comparison.csv
# → outputs/loio_vs_random_comparison.csv
# → outputs/multimetric_comparison.csv
```

### 3. Final model training and persistence

Trains the four models on the full dataset and saves the assets used by inference and screening.

```bash
python src/train.py
# → models/{X_scaled.npy, scaler.pkl, vs_models.pkl}
```

### 4. Virtual screening of 72 candidate ILs

Runs the Tier–Range–LOIO screening at 303.15 K and 313.15 K, 1.0 bar.

```bash
python src/predict.py
# → outputs/virtual_screening_full_303K.csv
# → outputs/virtual_screening_full_313K.csv
```

## Testing

```bash
python -m pytest -q
```

## Citation

Please cite this work using `CITATION.cff`. The journal DOI will be added upon acceptance.

## License

The source code is licensed under the MIT License (see `LICENSE`). Third-party data in `data/` is redistributed for reproducibility and follows its original license terms.

## Reproducibility notes

The canonical `src/` pipeline is self-contained and path-robust (all paths are derived from `__file__`). The following points should be resolved before public release:

- **Raw data.** `data/Hydrogen sulfide solubility in ionic liquids (ILs).xlsx` aggregates third-party published experimental data and is redistributed here for reproducibility, with source attribution via the `Reference` column. The MIT License covers only the source code, not the third-party data.
- **Model assets.** `*.pkl` and `*.npy` are gitignored; a fresh clone must run steps 1–3 to regenerate them. This was verified end-to-end from a clean checkout (no pre-existing assets).
- **Out-of-release components.** The Streamlit web interface and the COSMO-RS absorption–regeneration process module, together with the paper-figure generation scripts (SHAP waterfall, parity plots, radar charts, descriptor distributions, hyperparameter sensitivity), are developed and versioned separately and are intentionally **excluded** from this reproducible release.
