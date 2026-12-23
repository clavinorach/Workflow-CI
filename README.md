# Machine Learning Workflow CI

An educational MLOps repository demonstrating a repeatable classification-training workflow through MLflow and GitHub Actions. It includes a training script, a Conda environment, data preprocessing outputs, search parameters, and historical evaluation artifacts.

## Stack

Python 3.10 · scikit-learn · MLflow · Optuna · Pandas · NumPy · GitHub Actions

## Structure

- `MLProject/modelling.py` — training entry point
- `MLProject/MLproject` — MLflow project definition and train entry point
- `MLProject/conda.yaml` — pinned environment specification
- `MLProject/preprocess_dataset/` — prepared datasets
- `MLProject/artifacts/` — recorded evaluation results
- `.github/workflows/modelling.yml` — CI workflow

## Local usage

```bash
conda env create -f MLProject/conda.yaml
conda activate mlp-env
cd MLProject
mlflow run . -e train --env-manager local
```

The recorded artifacts are historical outputs, not a claim of fresh evaluation. If using a remote experiment tracker, configure your own credentials outside version control. Review dataset usage rights before redistributing prepared datasets. This repository is an educational MLOps exercise; no current training run was performed as part of this documentation update.
