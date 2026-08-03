# Competing Risks Benchmark

This repository contains a benchmarking framework for competing risks prediction models. It provides a common pipeline for data preprocessing, nested cross-validation, model fitting, hyper-parameter optimisation, evaluation, and model interpretation across classical regression, machine learning, and deep learning methods implemented in R and Python.

The benchmark was designed to support fair and reproducible comparisons through identical data partitions, common tuning criteria, unified performance metrics, and consistent evaluation workflows across all models. In addition to calibration, discrimination, overall prediction error, clinical utility, computational runtime, and individual-level prediction agreement, the framework includes model-agnostic interpretability analyses based on permutation importance and CifSHAP$(t)$.

## Repository structure

```text
.
├── BenchResults/    Benchmark outputs, predictions, metrics, and figures (generated when running scripts)
├── Datasets/        Input datasets
├── R/               R models, metrics, utilities, benchmarking functions, and CifSHAP$(t)$ implementation
├── Scripts/         Dataset-specific analyses in Rmarkdown
├── docker/          Dockerfiles for the R and Python environments
├── python/          Python models, metrics, Jupyter Notebooks and CifSHAP$(t)$ implementation
├── .dockerignore
├── .gitignore
└── README.md
```

## Benchmark workflow

The benchmark includes the following steps:

1. Dataset preprocessing and variable-type specification.
2. Generation of stratified nested cross-validation partitions.
3. Hyper-parameter optimisation within the inner cross-validation folds.
4. Model fitting and out-of-sample prediction in the outer folds.
5. Evaluation of calibration, discrimination, overall prediction error, and clinical utility.
6. Comparison of individual-level predictions across models.
7. Global feature ranking using permutation importance.
8. Time-dependent, cause-specific feature attribution using CifSHAP$(t)$.

All inner and outer cross-validation splits were generated once in R and saved as Parquet and JSON files (although it can be generated in python). Both the R and Python implementations use these predefined partitions, ensuring that every model is trained, tuned, and evaluated on identical observations.

## Models

The benchmark includes models implemented in R and Python:

- R: csCPH, FGR, FGRP, and RSF
- Python: DeSurv and DeepHit

Additional models can be integrated into the benchmark by implementing the required functions for model fitting and prediction.

## Model interpretation

### Permutation importance

Permutation importance quantifies the change in predictive performance after randomly permuting a covariate. In this benchmark, importance is measured using the increase in the Integrated Brier Score for the cause of interest. This provides a global assessment of each covariate's contribution to predictive performance over the follow-up period.

### CifSHAP$(t)$

CifSHAP$(t)$ extends time-dependent SHAP explanations to competing risks by decomposing an individual's predicted cumulative incidence function into a baseline prediction and feature-specific contributions for each cause and time point. It supports both individual-level explanations and global summaries obtained by aggregating feature contributions across individuals and over time.

## Docker

To ensure computational reproducibility, Docker images are provided for both the R and Python environments. The images are built from the Dockerfiles in the `docker/` directory. The R environment restores package versions from `R/renv.lock`.

### R environment

Build the image:

```bash
docker build -f docker/r-Dockerfile -t benchmark-r .
```

Run the container:

```bash
docker run --rm -it benchmark-r
```

### Python environment

Build the image:

```bash
docker build -f docker/py-Dockerfile -t benchmark-python .
```

Run the container:

```bash
docker run --rm -it benchmark-python
```

For systems requiring the `linux/amd64` platform:

```bash
docker build --platform linux/amd64 -f docker/py-Dockerfile -t benchmark-python .
docker run --rm -it --platform linux/amd64 benchmark-python
```

## Software environments

- R package versions are recorded in `R/renv.lock`.
- Python dependencies are installed through the Python Docker image.
- Cross-language data exchange uses Parquet and JSON files.

