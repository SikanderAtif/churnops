# ChurnOps

A containerised MLOps pipeline for telecom customer churn prediction on AWS.
The focus is pipeline reliability and reproducibility rather than peak accuracy.

**Team:** 22l-6841, 22l-6632, 22i-0896

**Live service:** [http://52.62.41.43](http://52.62.41.43) (test page) and [http://52.62.41.43/docs](http://52.62.41.43/docs) (interactive API docs)

![ChurnOps cloud architecture](docs/architecture.png)

## How it fits together

1. **Train:** a six-stage DVC pipeline trains a LightGBM baseline and a CatBoost champion (tuned with Optuna), logs everything to MLflow, registers both models, and exports the selected one as a serving bundle.
2. **Version:** DVC pushes the data, models and serving bundle to S3. `dvc.lock` in git pins the exact hashes.
3. **Ship:** on every push to `main`, GitHub Actions runs the tests, pulls the serving bundle from S3, builds the API image, smoke-tests it, pushes it to ECR, and deploys it to EC2 with automatic rollback.
4. **Serve:** a FastAPI service returns churn probabilities over HTTP, with a browser test page and interactive docs.

## Repository layout

```
├── .github/workflows/ci-cd.yml   # test → build → push to ECR → deploy to EC2
├── docker/
│   ├── api.Dockerfile            # inference image (multi-stage, non-root)
│   ├── train.Dockerfile          # pipeline runner
│   └── mlflow.Dockerfile         # tracking server + model registry
├── docker-compose.yml            # api + mlflow, plus trainer (profile "train")
├── docs/                         # architecture diagram, deployment guide
├── dvc.yaml / params.yaml        # pipeline definition and configuration
├── requirements.txt              # full (training + tests)
├── requirements-serve.txt        # pinned, minimal (inference image)
├── scripts/                      # bootstrap, EC2 setup/deploy, sample request
├── src/
│   ├── data/                     # schema, ingest, validate, preprocess
│   ├── models/                   # train_baseline, tune_champion, evaluate, register, export
│   ├── serving/                  # FastAPI app, schemas, model loader, test page
│   ├── features.py               # feature prep shared by training and serving
│   └── metrics.py, common.py
└── tests/                        # data, metrics and API tests
```

## Pipeline

| Stage | Script | Outputs |
|---|---|---|
| validate | `src/data/validate.py` | `reports/validation.json` (schema, categories, ranges, missing values, duplicates) |
| preprocess | `src/data/preprocess.py` | `data/processed/{train,val,test}.parquet`, `feature_spec.json` |
| train_baseline | `src/models/train_baseline.py` | `models/baseline/`, `metrics/baseline.json` |
| tune_champion | `src/models/tune_champion.py` | `models/champion/`, `metrics/champion.json` |
| evaluate | `src/models/evaluate.py` | `metrics/test.json`, `reports/model_comparison.md` |
| register | `src/models/register.py` | MLflow registry versions with `@champion` / `@challenger` aliases |
| export | `src/models/export.py` | `models/serving/` (model, feature spec, metadata with threshold and lineage) |

Decision thresholds are chosen on validation data to maximise churn-class F1 with recall of at least 0.70. The model with the best validation F1 that meets the recall floor is selected.

## Results

Telco Customer Churn (IBM), 7,043 customers, 26.5% churn; 70/15/15 stratified split.

| Model | Split | F1 | Recall | Precision | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| LightGBM baseline | test | 0.602 | 0.746 | 0.505 | 0.834 | 0.643 |
| **CatBoost + Optuna (champion)** | test | **0.642** | **0.757** | **0.558** | **0.847** | **0.659** |

## Running locally

Requires Python 3.12. First-time setup (DVC, S3 remote, data) is covered by `scripts/bootstrap.sh`; see Phase 1 below.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
dvc pull            # fetch data and models from S3
dvc repro           # rerun any stage whose inputs changed
pytest -q
uvicorn src.serving.app:app --reload     # API at http://localhost:8000
```

### With Docker Compose

```bash
docker compose up -d --build                      # API on :8000, MLflow UI on :5000
docker compose --profile train run --rm trainer   # run the pipeline, logging to the MLflow container
docker compose --profile train run --rm trainer dvc repro -f   # force a full retrain
docker compose down
```

The trainer mounts the project folder and your `~/.aws` credentials, so it reads and writes the same DVC workspace and can `dvc push` to S3.

## Using the API

| Endpoint | Purpose |
|---|---|
| `GET /` | Browser test page |
| `GET /docs` | Interactive API documentation |
| `POST /predict` | Score one customer |
| `POST /predict/batch` | Score up to 1,000 customers |
| `GET /health` | Liveness check (used by Docker and the deploy script) |
| `GET /model` | Model version, threshold, data hash, git commit and test metrics |

Try it against the live service (or replace the address with `localhost:8000` for a local run):

```bash
curl -X POST http://52.62.41.43/predict \
  -H "Content-Type: application/json" \
  -d @scripts/sample_customer.json
```

```json
{"churn_probability": 0.91, "will_churn": true, "risk_level": "high", "threshold": 0.55, "model_version": "churnops-churn-classifier/v4"}
```

Inputs are validated against the dataset's schema: unknown categories, out-of-range numbers, and missing or extra fields return HTTP 422. `TotalCharges` may be `null` for customers in their first month.

## CI/CD

`.github/workflows/ci-cd.yml` runs on every push and pull request:

| Job | Runs on | What it does |
|---|---|---|
| Test | every push and PR | `pytest`, including API tests against a small model trained on the fly |
| Build, smoke-test and push | pushes to `main` | `dvc pull export` from S3, build the image, start it and call `/health` and `/predict`, push to ECR tagged with the git SHA and `latest` |
| Deploy | pushes to `main`, when `EC2_HOST` is set | SSH to EC2, pull the new image, swap containers, roll back to the previous image if the health check fails |

AWS and GitHub setup is in [docs/deployment.md](docs/deployment.md).

## Phase 1: first-time data and DVC setup

```bash
aws configure
bash scripts/bootstrap.sh <your-bucket-name>
dvc repro
dvc push
```

`bootstrap.sh` runs `git init` and `dvc init` if needed, downloads the dataset, tracks it with `dvc add`, and sets the S3 remote.

To inspect experiments and the registry from a local (non-Docker) run:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Roadmap

1. ✅ Data cleaning, validation, baseline and champion models
2. ✅ MLflow experiment tracking, model registry, DVC data versioning
3. ✅ FastAPI service and Docker images
4. ✅ AWS deployment (ECR, EC2) and GitHub Actions CI/CD
5. Drift monitoring, retraining trigger and final report