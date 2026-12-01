# Tiffin Relay Delivery Time Prediction

**SCSE3040 MLOps Mini-Project**  
**Group ID:** G160  
**Problem ID:** MP191  
**Client:** Kochi Dabba Relay Union  
**Batch:** 79 | **Faculty:** Ravi Pratap  

---

## 1. Project Overview

The Kochi Dabba Relay Union operates a relay delivery network transporting home-cooked tiffins from residential kitchens to office desks across Kochi. To minimize delays, improve runner allocation across routes, and provide reliable arrival estimates to customers, this project implements an end-to-end MLOps pipeline for predicting `delivery_min` (total delivery duration in minutes from pick-up to destination desk).

- **Task Type:** Tabular Regression
- **Target Variable:** `delivery_min`
- **Primary Evaluation Metric:** Mean Absolute Error (MAE, in minutes)
- **Supporting Metrics:** Root Mean Squared Error (RMSE) and Coefficient of Determination ($R^2$)

---

## 2. Team Information

| Enrolment No. | Name | Role Assignment |
| :--- | :--- | :--- |
| **S24CSEU0869** | DAMMATIPRANEETHVISHNU | Data Lead (DVC, Validation, Cleaning) |
| **S24CSEU0702** | ARYANDANGI | Model Lead & Acting Data Lead (Architecture, Training) |
| **S24CSEU0784** | GaganTiwari | Service Lead (FastAPI, Schemas) |
| **S24CSEU0155** | VaibhavChaudhary | Ops Lead (CI/CD, Containerization) |
| **S24CSEU2151** | YuvrajSingh | Quality & Documentation Lead |

*(Roster verified against `GROUP.md`.)*

---

## 3. Project Roadmap and Completion Status

- [x] **Stage 1 — Data Engineering (Complete):** Raw data cryptographic verification, DVC tracking (`train.csv.dvc`, `later.csv.dvc`), seven automated data-quality detectors, reusable data-cleaning pipeline, and `reports/findings.yaml` data-issues documentation.
- [x] **Stage 2 — ML Pipeline and Experiment Tracking (Complete):** Leak-free `ColumnTransformer` preprocessing, seven candidate model configurations across Linear, Random Forest, and Gradient Boosting families, SQLite-backed MLflow tracking (`mlflow.db`), Model Registry setup, and Version 1 champion serialization.
- [x] **Stage 3 — Production Engineering and Deployment (Complete):** FastAPI serving (`GET /health`, `POST /predict`), Pydantic validation enforcing client business rules, defensive non-finite prediction safeguard, structured single-line JSON logging to `stdout`, production `Dockerfile` and `.dockerignore`, Kubernetes manifests (`k8s/deployment.yaml`, `k8s/service.yaml`), and GitHub Actions CI (`.github/workflows/ci.yml`).
- [x] **Stage 4 — Monitoring, Retraining, Promotion and Holdout Inference (Complete):** PSI drift detection on all six numerical features, route-zone MAE evaluation, chronological 70/30 retraining and challenger comparison on `later.csv`, governed promotion of Version 2 (`hgb_conservative_v2`) to `@champion` with Version 1 rollback backup preserved, and final batch holdout predictions (`predictions/holdout_predictions.csv`).

---

## 4. Problem Analysis and Data Quality

### Protected Datasets

Raw datasets reside in `data/raw/` and are kept byte-for-byte immutable. `train.csv` and `later.csv` are tracked via DVC pointer files (`train.csv.dvc`, `later.csv.dvc`), and `holdout_features.csv` is tracked in Git:

| File | Shape | Purpose | SHA-256 Checksum | Tracking |
| :--- | :--- | :--- | :--- | :--- |
| `data/raw/train.csv` | 1,000 × 11 | Historical training data (Jan–Jun 2026); contains real-world data issues. | `e93ccf33c9481256feec9ddd6c095016597672095b80852755ee1dca6eb2e672` | DVC |
| `data/raw/later.csv` | 300 × 11 | Post-deployment data (Jul–Aug 2026); clean monitoring and retraining set. | `0e32e36d7add8436b314859eb4d16ed228dad5f85a428924cdbbde6ed2212808` | DVC |
| `data/raw/holdout_features.csv` | 250 × 10 | Final evaluation features (Sep 2026); target column absent. | `77a6518ca85c9585547c09d631ccbafe5e67ea0db6e9ef840b20bb2b0357807f` | Git |

### Seven Data-Quality Detectors (`src/mp191/data_validation.py`)

All seven data issues specified in `STUDENT_HANDBOOK.md` §7 were checked programmatically and recorded in `reports/findings.yaml`:

| # | Detector | Present | Verified Details | Summary |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **`leaking_column`** | **True** | `column: delivery_min` | Target is recorded post-event, absent from `holdout_features.csv`, and strictly isolated from input features. |
| 2 | **`unit_mixup`** | **True** | `column: distance_km`, `group_value: Suburb`, `factor: 1000` | Suburb route distances in `train.csv` were recorded in meters (1,100–20,000 m) instead of kilometers (1.1–20.0 km). |
| 3 | **`sentinel_value`** | **False** | `null` | No sentinel placeholder codes (such as `-999`, `-1`, or `9999`) were found in numeric features. |
| 4 | **`duplicate_rows`** | **False** | `null` | Zero exact duplicate rows exist (`df.duplicated().sum() == 0`). |
| 5 | **`stuck_sensor`** | **True** | `column: rider_age`, `start_date: 2026-05-02`, `end_date: 2026-05-19` | `rider_age` stayed constant at `23` for 105 consecutive rows across this 18-day window. |
| 6 | **`target_typos`** | **True** | `count: 13` | Exactly 13 `delivery_min` values (247.0–763.0 min) were typed 10× too large above the normal upper range. |
| 7 | **`spelling_variants`** | **False** | `null` | Both categorical columns (`transport`, `route_zone`) have 3 clean levels matching `later.csv`. |

### Data Cleaning Procedures (`src/mp191/data_cleaning.py`)

1. **Cryptographic Verification:** Validates binary SHA-256 checksums (`TRAIN_SHA256`, `LATER_SHA256`) before reading raw CSVs.
2. **Unit Correction:** Divides `distance_km` by `1000.0` where `route_zone == "Suburb"` and `distance_km > 100.0`.
3. **Target Typo Correction (training data only):** Divides `delivery_min` by `10.0` where `delivery_min >= 200.0`.
4. **Stuck Sensor Imputation (training data only):** Replaces `rider_age == 23` strictly within `2026-05-02` to `2026-05-19` with the median valid rider age outside that window (`38`), preserving legitimate 23-year-old riders outside the window and retaining all 1,000 rows.

---

## 5. Repository Architecture

*(Only files actually present in the repository are listed. DVC tracks raw datasets via `.dvc/` and `.dvc` pointer files rather than a separate `dvc.yaml`.)*

```text
G160_MP191/
├── .dvc/                                # DVC configuration and local cache rules
├── .github/
│   └── workflows/
│       └── ci.yml                       # GitHub Actions CI workflow (MP191 CI)
├── app/
│   ├── __init__.py
│   └── main.py                          # FastAPI service (/health, /predict, JSON logging)
├── data/
│   └── raw/
│       ├── .gitignore                   # Ignores DVC-tracked raw CSVs
│       ├── holdout_features.csv         # Protected holdout features (250 rows, Git-tracked)
│       ├── later.csv                    # Post-deployment dataset (300 rows, DVC-tracked)
│       ├── later.csv.dvc                # DVC pointer for later.csv
│       ├── train.csv                    # Historical training dataset (1,000 rows, DVC-tracked)
│       └── train.csv.dvc                # DVC pointer for train.csv
├── k8s/
│   ├── deployment.yaml                  # Kubernetes Deployment (mp191-api, 2 replicas)
│   └── service.yaml                     # Kubernetes Service (mp191-svc, ClusterIP 80 -> 8000)
├── models/
│   ├── metadata.json                    # Active Version 2 champion metadata & provenance
│   ├── metadata_v1.json                 # Preserved Version 1 rollback metadata
│   ├── model.joblib                     # Active Version 2 production pipeline artifact
│   └── model_v1.joblib                  # Preserved Version 1 rollback pipeline artifact
├── predictions/
│   └── holdout_predictions.csv          # Final 250 holdout predictions (record_id,prediction)
├── reports/
│   ├── challenger/
│   │   └── challenger_v2.joblib         # Isolated Stage 4 Step 2 challenger artifact
│   ├── findings.yaml                    # Authoritative findings report for marking tool
│   ├── monitoring_report.json           # Detailed PSI and route-zone monitoring output
│   └── retraining_report.json           # Chronological split and challenger evaluation report
├── src/
│   └── mp191/
│       ├── __init__.py
│       ├── data_cleaning.py             # SHA-256 verification and cleaning transformations
│       ├── data_validation.py           # Seven data-quality issue detectors
│       ├── drift.py                     # Standalone PSI drift helper function
│       ├── evaluate.py                  # Regression metrics helper (MAE, RMSE, R²)
│       ├── features.py                  # Leak-free ColumnTransformer feature pipeline
│       ├── group_mae.py                 # Route-zone MAE calculation helper
│       ├── monitoring.py                # PSI drift detection and route-zone MAE evaluation
│       ├── predict.py                   # Reproducible holdout batch prediction pipeline
│       ├── promote.py                   # Governed v2 registration, alias switch & promotion
│       ├── retrain.py                   # Chronological 70/30 split & challenger evaluation
│       └── train.py                     # Stage 2 7-model training & MLflow tracking
├── tests/
│   ├── __init__.py
│   ├── test_api.py                      # 17 FastAPI TestClient, schema & safeguard tests
│   ├── test_cleaning.py                 # 7 data-cleaning & hash-verification tests
│   ├── test_drift.py                    # 2 PSI drift helper unit tests
│   ├── test_monitoring.py               # 13 PSI & group-performance monitoring tests
│   ├── test_pipeline.py                 # 8 feature pipeline, model & MLflow tests
│   ├── test_predict.py                  # 12 holdout prediction integrity & schema tests
│   ├── test_retraining.py               # 13 split, threshold & rollback-preservation tests
│   └── test_validation.py               # 7 data-quality detector tests
├── .dockerignore                        # Docker build context exclusions
├── .dvcignore                           # DVC ignore patterns
├── .gitignore                           # Git ignore rules
├── Dockerfile                           # Production container image definition
├── GROUP.md                             # Group G160 roster
├── PROBLEM.md                           # Client problem specification
├── README.md                            # Project documentation
├── STUDENT_HANDBOOK.md                  # Course requirements and grading rubric
├── mlflow.db                            # Local SQLite MLflow tracking & registry database
├── params.yaml                          # Central configuration parameters
└── requirements.txt                     # Pinned Python dependencies
```

---

## 6. Machine Learning Pipeline

### Feature Preprocessing (`src/mp191/features.py`)

A scikit-learn `ColumnTransformer` (`remainder="drop"`) is wrapped inside every model `Pipeline` so preprocessing is fitted strictly on training folds without leakage:

- **Numerical Features (6):** `distance_km`, `tiffins`, `handovers`, `wait_at_station_min`, `rider_age`, `temp_c`
  - Pipeline: `SimpleImputer(strategy="median")` followed by `StandardScaler()`
- **Categorical Features (2):** `transport`, `route_zone`
  - Pipeline: `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- **Leakage Prevention:** `record_id` and `date` are explicitly excluded from `X`; `delivery_min` is extracted strictly as target `y`.

### Stage 2 Candidate Models & MLflow Tracking (`src/mp191/train.py`, `src/mp191/evaluate.py`)

Seven model configurations were trained on an 80/20 split (`random_seed=42`, read from `params.yaml`) of cleaned `train.csv` and tracked in MLflow (`sqlite:///mlflow.db`, experiment `mp191-tiffin-delivery`) with `data_sha256`, hyperparameters, `mae`, `val_mae`, `val_rmse`, `val_r2`, `train_mae`, and serialized pipelines:

| Configuration | Family | Val MAE (min) | Val RMSE (min) | Val $R^2$ | Stage 2 Role |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `ridge_l2_regularized` ($\alpha=1.0$) | Linear | **2.2989** | 2.9987 | 0.9357 | **Version 1 Champion** |
| `linear_regression_ols` | Linear | 2.3015 | 3.0000 | 0.9357 | Candidate |
| `hgb_baseline` | Gradient Boosting | 2.9046 | 3.7407 | 0.9000 | Candidate |
| `hgb_conservative` | Gradient Boosting | 2.9234 | 3.7184 | 0.9012 | Candidate |
| `hgb_deep_fast` | Gradient Boosting | 3.0348 | 3.8750 | 0.8927 | Candidate |
| `rf_deep_capacity` | Random Forest | 3.4442 | 4.4739 | 0.8569 | Candidate |
| `rf_shallow_conservative` | Random Forest | 3.9216 | 4.9282 | 0.8264 | Candidate |

---

## 7. Model Governance and Final Champion

The MLflow Model Registry (`mp191-delivery-predictor` in `mlflow.db`) maintains full version lineage with two registered versions (`Version 1` and `Version 2`, both `READY`):

### Active Production Champion (Version 2)
- **Model Configuration:** `hgb_conservative_v2` (`HistGradientBoostingRegressor`: `max_iter=150`, `max_depth=4`, `learning_rate=0.05`, `random_state=42`)
- **MLflow Registered Model:** `mp191-delivery-predictor`
- **Registered Version:** `2`
- **MLflow Alias:** `@champion`
- **MLflow Run ID:** `4b623b1d5cc24361abfb1e5a86cf0d9e`
- **Production Artifact:** `models/model.joblib` (SHA-256: `043410048a2687179f23e63730d339c8d176c68c8bebbcf169d64c0123af5501`)
- **Metadata File:** `models/metadata.json`
- **Check-Set Performance (last 30% / 90 rows of `later.csv`):** MAE = **4.5656 min**, RMSE = 6.5676 min, $R^2$ = 0.8856

### Preserved Rollback Champion (Version 1)
- **Model Configuration:** `ridge_l2_regularized` (`Ridge(alpha=1.0, random_state=42)`)
- **MLflow Registered Version:** `1` (Run ID: `89f7dded820240088b22162a244960bb`)
- **Rollback Artifact:** `models/model_v1.joblib` (SHA-256: `5c0ded1f487863fc567b4cc62133abb37463cd9ee6f4841ed19341701dac9704`)
- **Rollback Metadata:** `models/metadata_v1.json`
- **Check-Set Performance (last 30% / 90 rows of `later.csv`):** MAE = **8.3251 min**, RMSE = 12.8393 min, $R^2$ = 0.5629

### Promotion Decision
- **Rule (`PROBLEM.md` §7):** Promote v2 only if its MAE on the final chronological 30% of `later.csv` is at least **8.0%** lower than v1's MAE.
- **Observed Improvement:** $(8.3251 - 4.5656) / 8.3251 \times 100\% = \mathbf{45.16\%}$ (3.7595 min absolute MAE reduction).
- **Decision:** **`promote`** — registered as Version 2, reassigned `@champion`, updated `models/model.joblib`, `models/metadata.json`, and `reports/findings.yaml`, while preserving Version 1 backups for rollback.
- **Holdout Isolation:** `data/raw/holdout_features.csv` was never used for retraining, hyperparameter tuning, or model selection.

---

## 8. Production API (`app/main.py`)

The FastAPI service loads the active champion pipeline once from `models/model.joblib` (resolved relative to the repository root) and exposes two endpoints:

### `GET /health`
- Returns HTTP `200 OK` with `{"status": "ok"}`.

### `POST /predict`
- **Request Schema (`PredictionRequest`):** Requires all eight operational features (`distance_km`, `tiffins`, `handovers`, `wait_at_station_min`, `rider_age`, `temp_c`, `transport`, `route_zone`) with `ConfigDict(extra="forbid")`, rejecting forbidden/leaking fields (`record_id`, `date`, `delivery_min`) or unexpected keys with HTTP `422`.
- **Client Business Rules (enforced in Pydantic `Field`):**
  1. `temp_c <= 75.0` — values above 75°C are rejected with HTTP `422`.
  2. `wait_at_station_min >= 0.0` — negative wait times are rejected with HTTP `422`.
- **Non-Finite Prediction Safeguard:** Verifies `math.isfinite(raw_pred)` before returning; rejects `NaN`, `+inf`, or `-inf` with HTTP `500` (`{"detail": "Error processing prediction request"}`).
- **Response Format:** HTTP `200 OK` with `{"delivery_min": <float rounded to 2 decimal places>}`.
- **Structured JSON Logging:** Uses a custom `JSONFormatter` writing one single-line JSON log record per prediction to `sys.stdout` (never to a file), recording `timestamp`, `level`, `logger`, `message`, `event`, `status`, `delivery_min`, `duration_ms`, `route_zone`, and `transport`, with no personal customer details.

Example request payload:
```json
{
  "distance_km": 11.5,
  "tiffins": 30,
  "handovers": 3,
  "wait_at_station_min": 10.0,
  "rider_age": 35,
  "temp_c": 32.0,
  "transport": "scooter",
  "route_zone": "Central"
}
```

---

## 9. Docker, Kubernetes, and CI

### Docker (`Dockerfile`, `.dockerignore`)
- **Base Image:** `python:3.10-slim`
- **Security:** Creates and switches to non-root user `appuser`.
- **Dependencies & Artifacts:** Installs pinned `requirements.txt`, copies `app/`, `src/`, `models/model.joblib`, and `models/metadata.json`.
- **Port & Healthcheck:** Exposes port `8000`, defines a `HEALTHCHECK` against `http://localhost:8000/health`, and launches `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
- **Build Context Hygiene:** `.dockerignore` excludes `.git/`, `.venv/`, `tests/`, `data/`, `.dvc/`, `mlflow.db`, `mlruns/`, `reports/`, and `predictions/`.

### Kubernetes (`k8s/deployment.yaml`, `k8s/service.yaml`)
- **Deployment (`mp191-api`):**
  - `replicas: 2`
  - Image: `mp191-api:1.0` (`imagePullPolicy: IfNotPresent`)
  - Container port: `8000` (`name: http`)
  - Security context: `runAsNonRoot: true`, `runAsUser: 1000`, `allowPrivilegeEscalation: false`
  - Resource requests/limits: `100m`/`500m` CPU, `256Mi`/`512Mi` memory
  - Probes on `/health` (port `http`):
    - Readiness probe: `initialDelaySeconds: 5`, `periodSeconds: 10`, `timeoutSeconds: 3`, `failureThreshold: 3`
    - Liveness probe: `initialDelaySeconds: 15`, `periodSeconds: 20`, `timeoutSeconds: 5`, `failureThreshold: 3`
- **Service (`mp191-svc`):**
  - Type: `ClusterIP`
  - Selector: `app: mp191-api`
  - Port mapping: Service port `80` -> `targetPort: 8000` (`TCP`)

### GitHub Actions CI (`.github/workflows/ci.yml`)
- Workflow name: `MP191 CI`
- Triggers on `push` and `pull_request` targeting `main`
- Runs on `ubuntu-latest` with Python `3.10` and `pip` cache
- Installs `requirements.txt` and executes `python -m pytest tests/ -v`

---

## 10. Monitoring and Retraining

### Data Drift Detection — PSI (`src/mp191/monitoring.py`, `reports/monitoring_report.json`)

Population Stability Index (PSI) was computed between cleaned `train.csv` (reference, $n=1,000$) and cleaned `later.csv` (comparison, $n=300$) using 10 reference decile bins with zero-frequency smoothing ($\varepsilon = 10^{-4}$; discrete integer `handovers` collapses duplicate quantile edges to 4 effective bins):

| Feature | Effective Bins | PSI | Drift Classification |
| :--- | :---: | ---: | :--- |
| `distance_km` | 10 | 0.0569 | No significant drift (stable) |
| `tiffins` | 10 | 0.0275 | No significant drift (stable) |
| `handovers` | 4 | 0.0023 | No significant drift (stable) |
| `wait_at_station_min` | 10 | 0.0279 | No significant drift (stable) |
| `rider_age` | 10 | 0.1307 | Moderate drift (slight shift) |
| **`temp_c`** | **10** | **3.7099** | **Significant drift (most drifted feature)** |

### Subgroup Performance of Version 1 on `later.csv`

| `route_zone` | Records ($n$) | v1 MAE (min) | Finding |
| :--- | :---: | ---: | :--- |
| **`Central`** | **71** | **22.9833** | **Worst-served group** |
| `Old City` | 124 | 4.1674 | Minor degradation |
| `Suburb` | 105 | 3.6972 | Minor degradation |
| **Overall `later.csv`** | **300** | **8.4559** | Degraded vs. train val MAE (2.2989) |

### Chronological Retraining & Challenger Evaluation (`src/mp191/retrain.py`, `reports/retraining_report.json`)

- `later.csv` was sorted deterministically by `["date", "record_id"]`.
- **Augmented Training Set (1,210 rows):** Cleaned `train.csv` (1,000 rows, `2026-01-01` to `2026-06-30`) + first 70% of cleaned `later.csv` (210 rows, `2026-07-01` to `2026-08-13`).
- **Common Evaluation Check Set (90 rows):** Final 30% of cleaned `later.csv` (`2026-08-13` to `2026-08-31`), with zero record ID overlap and preprocessors fitted strictly on the 1,210 training rows.

| Model | Check MAE (min) | Check RMSE (min) | Check $R^2$ | MAE Improvement vs. v1 | Meets $\ge 8\%$ Rule |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Ridge v1 (Reference Champion) | 8.3251 | 12.8393 | 0.5629 | Baseline | — |
| `ridge_retrained_v2` | 5.6859 | 8.9865 | 0.7859 | +31.70% | Yes |
| `linear_ols_v2` | 5.6771 | 8.9722 | 0.7865 | +31.81% | Yes |
| `hgb_baseline_v2` | 4.7474 | 6.7618 | 0.8788 | +42.97% | Yes |
| **`hgb_conservative_v2` (Selected)** | **4.5656** | **6.5676** | **0.8856** | **+45.16%** | **Yes (Promoted)** |

---

## 11. Holdout Batch Predictions (`src/mp191/predict.py`)

- **Input:** `data/raw/holdout_features.csv` (250 rows, `R50001`–`R50250`, SHA-256 verified before inference)
- **Model Used:** Promoted Version 2 `@champion` pipeline (`models/model.joblib`)
- **Output:** `predictions/holdout_predictions.csv` (SHA-256: `8d4196ec1b70b80af34bf414c9a3d7c7456834ebebea16346f86422c25b0a9d8`)
- **Schema & Verification:**
  - Exact two-column header: `record_id,prediction` (251 lines total: 1 header + 250 predictions)
  - Strict sequential `record_id` alignment with `holdout_features.csv` and zero duplicates
  - Zero missing, null, `NaN`, or infinite predictions
  - All 250 predictions are strictly positive floats (range: `36.71`–`117.30` min; mean: `72.07` min)
  - Ground-truth holdout targets are unavailable and never accessed or estimated

---

## 12. Installation and Execution Instructions (Windows PowerShell)

### 12.1 Environment Setup (Read-Only / Local Setup)

```powershell
# Create and activate Python 3.10 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install pinned dependencies
pip install -r requirements.txt
```

### 12.2 Read-Only Verification & Local Inspection Commands

These commands verify integrity, run automated tests, and inspect data quality without modifying artifacts or registries:

```powershell
# Run the complete automated test suite (79 tests across 8 modules)
.venv\Scripts\python.exe -m pytest tests/ -v

# Execute the 7 data-quality validation detectors (read-only)
.venv\Scripts\python.exe -m src.mp191.data_validation

# Verify data cleaning transformations in memory (read-only)
.venv\Scripts\python.exe -m src.mp191.data_cleaning

# Check DVC tracking status
.venv\Scripts\dvc.exe status

# Verify raw dataset SHA-256 checksums
Get-FileHash -Algorithm SHA256 data\raw\*.csv | Format-List

# Check Git working tree
git status --short
```

### 12.3 Local API, Docker, and Kubernetes Commands

```powershell
# Start the FastAPI prediction service locally on port 8000
.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000

# Build the production Docker image
docker build -t mp191-api:1.0 .

# Run the containerized FastAPI service on port 8000
docker run --rm -p 8000:8000 mp191-api:1.0

# Apply Kubernetes manifests (requires a configured Kubernetes cluster; no cluster is required for marking)
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

### 12.4 State-Changing Pipeline Commands (Caution)

> **Warning:** The commands below write reports, log new MLflow runs to `mlflow.db`, overwrite model artifacts, or regenerate prediction CSVs. Do not run them on a verified submission state unless intentionally reproducing or updating pipeline outputs.

```powershell
# [STATE-CHANGING] Stage 2: Retrain 7 baseline models, log runs to mlflow.db, and overwrite models/model.joblib & metadata.json
.venv\Scripts\python.exe -m src.mp191.train

# [STATE-CHANGING] Stage 4 Step 1: Recompute PSI & route-zone MAE, write reports/monitoring_report.json, update reports/findings.yaml
.venv\Scripts\python.exe -m src.mp191.monitoring

# [STATE-CHANGING] Stage 4 Step 2: Retrain challengers on 1,210 rows, log runs to mlflow.db, write reports/retraining_report.json & reports/challenger/challenger_v2.joblib, update reports/findings.yaml
.venv\Scripts\python.exe -m src.mp191.retrain

# [STATE-CHANGING] Stage 4 Step 3: Register Version 2 in MLflow, reassign @champion alias, update models/model.joblib, models/metadata.json & reports/findings.yaml
.venv\Scripts\python.exe -m src.mp191.promote

# [STATE-CHANGING] Stage 4 Step 4: Regenerate predictions/holdout_predictions.csv using models/model.joblib
.venv\Scripts\python.exe -m src.mp191.predict
```

---

## 13. Testing and Verification

Verified during the Stage 4 Step 5 pre-submission audit (and re-verified during Stage 4 Step 6):

- **Automated Test Suite:** 79 passing tests across 8 test modules (`test_api.py`: 17, `test_cleaning.py`: 7, `test_drift.py`: 2, `test_monitoring.py`: 13, `test_pipeline.py`: 8, `test_predict.py`: 12, `test_retraining.py`: 13, `test_validation.py`: 7), including FastAPI `TestClient` tests for `/health`, `/predict`, schema enforcement, client rules, and non-finite prediction guards.
- **DVC Status:** `dvc status` verified clean (`Data and pipelines are up to date.`) with `data/raw/train.csv.dvc` matching the original `train.csv` MD5 (`5d873889d97909a62cb7fb32192555a0`).
- **Cryptographic Integrity:** Raw dataset SHA-256 hashes (`train.csv`, `later.csv`, `holdout_features.csv`) and both production (`models/model.joblib`) and rollback (`models/model_v1.joblib`) model artifact hashes verified intact.

---

## 14. Current Project Status

All technical milestones across **Stages 1–4** are implemented and audited (data validation/cleaning, 7-model training and MLflow tracking, FastAPI/Docker/Kubernetes/CI, PSI drift monitoring, chronological challenger retraining, governed Version 2 promotion with Version 1 rollback backup, and 250 holdout batch predictions). Final documentation update and repository submission preparation are complete; final Git staging, committing, and pushing remain pending explicit authorization.
