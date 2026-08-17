# HLSyn ML-Assisted Design Space Exploration

This repository trains machine-learning surrogates to predict HLS latency and LUT utilization, evaluates familiar-kernel versus unseen-kernel generalization, and demonstrates Pareto-guided candidate prioritization.

For the full experimental methodology, metrics, figures, limitations, and per-kernel appendix, read [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md).

## Prerequisites

- Python `3.11`
- [`uv`](https://docs.astral.sh/uv/)
- A Kaggle account with access to `machine-learning-contest-for-high-level-synthesis`
- A Kaggle API token for the included download command

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/ChiehAnChang/hlsyn-ml-dse.git
cd hlsyn-ml-dse
uv sync --no-editable
```

This project uses a non-editable install because the verified local Python environment skips hidden editable-install `.pth` files. Re-run `uv sync --no-editable` after changing anything under `src/`.

Verify the installation:

```bash
uv run --no-editable python -c "import hlsyn; print(hlsyn.__version__)"
```

Expected output:

```text
0.1.0
```

### 2. Configure Kaggle access

```bash
cp .env.example .env
```

Edit `.env` and set:

```dotenv
KAGGLE_API_TOKEN=your_token_here
```

`.env` is ignored by Git. Do not commit credentials.

### 3. Download the HLSyn data

```bash
uv run --no-editable python -m hlsyn.data.download
```

The pinned KaggleHub client downloads and extracts the competition bundle. Before continuing, confirm that the design JSON files exist:

```bash
find data/raw/hlsyn_kaggle/train_data/data/designs -name '*.json' | wc -l
```

Expected output for the current dataset:

```text
105
```

Raw data is never edited in place and is excluded from Git.

### 4. Run the notebooks

Start JupyterLab from the repository root:

```bash
uv run --no-editable jupyter lab
```

Run the notebooks in this exact order:

| Order | Notebook | Purpose | Main output |
|---:|---|---|---|
| 1 | [`01_schema_inspection.ipynb`](notebooks/01_schema_inspection.ipynb) | Inspect the real JSON schema and flatten design points | `data/interim/hlsyn_design_points.parquet` |
| 2 | [`02_eda.ipynb`](notebooks/02_eda.ipynb) | Build the valid, positive-latency regression cohort | `data/processed/hlsyn_regression.parquet` |
| 3 | [`03_baseline_models.ipynb`](notebooks/03_baseline_models.ipynb) | Tune and evaluate random-row latency models | MLflow runs and baseline figures |
| 4 | [`04_kernel_aware_evaluation.ipynb`](notebooks/04_kernel_aware_evaluation.ipynb) | Hold out complete kernels and test transfer | Kernel-aware MLflow runs and figures |
| 5 | [`05_dse_pareto.ipynb`](notebooks/05_dse_pareto.ipynb) | Train the LUT surrogate and rank Pareto candidates | Pareto and budget-recovery figures |

Notebooks 03–05 require the processed Parquet created by Notebook 02. Notebook 05 also requires a completed, semantically tagged Random Forest latency run from Notebook 03.

### 5. Inspect experiments in MLflow

```bash
uv run --no-editable mlflow ui \
  --backend-store-uri sqlite:///mlflow.db
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The configured experiments are:

- `hlsyn_random_row_latency`
- `hlsyn_kernel_aware_latency`
- `hlsyn_random_row_lut`

Re-running a notebook creates new runs. Downstream code selects the latest completed final run through semantic tags rather than a hard-coded run ID.

## Configuration

All notebooks load configuration through `hlsyn.config.load_project_config()`.

| Path | Responsibility |
|---|---|
| [`configs/project.yaml`](configs/project.yaml) | Seed `2026`, data paths, targets, experiment names, artifact paths, and serialization |
| [`configs/splits/random.yaml`](configs/splits/random.yaml) | Random-row test fraction |
| [`configs/splits/group_kernel.yaml`](configs/splits/group_kernel.yaml) | Kernel-group test fraction |
| [`configs/models/`](configs/models/) | Dummy, Ridge, Random Forest, and XGBoost defaults and search spaces |

The seed is defined only in `configs/project.yaml`; model and split files cannot override it.

Optional machine-specific overrides belong in `.env`:

```dotenv
HLSYN_DATA_DIR=
KAGGLE_API_TOKEN=
MLFLOW_TRACKING_URI=
MLFLOW_ARTIFACT_ROOT=
```

The MLflow UI command above assumes the default local SQLite backend. If you set an MLflow override, inspect that configured tracking service instead.

## Generated Outputs

```text
data/
├── raw/hlsyn_kaggle/                       # downloaded source data
├── interim/hlsyn_design_points.parquet     # flattened full design table
└── processed/hlsyn_regression.parquet      # model-ready regression cohort

artifacts/models/mlflow/                    # fitted MLflow model artifacts
mlflow.db                                   # local MLflow backend
reports/figures/                            # EDA, model, and DSE figures
```

Raw/interim/processed data, `mlflow.db`, and fitted model artifacts are intentionally ignored by Git. The report figures are versioned so [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md) renders on GitHub.

## Validation Commands

Check that the lockfile and installed environment are synchronized:

```bash
uv lock --check
uv sync --check --no-editable
```

Smoke-test configuration loading:

```bash
uv run --no-editable python -c \
  "from hlsyn.config import load_project_config; c = load_project_config(); print(c.seed, c.model_sequence)"
```

Expected output:

```text
2026 ('dummy', 'ridge', 'random_forest', 'xgboost')
```

## Troubleshooting

### `ModuleNotFoundError: No module named 'hlsyn'`

Reinstall the project non-editably, restart Jupyter, and select the repository kernel:

```bash
uv sync --no-editable
```

```text
<repository>/.venv/bin/python
```

### Notebook 01 cannot find design JSON files

Confirm the configured data location and rerun the download command:

```bash
uv run --no-editable python -m hlsyn.data.download
find data/raw/hlsyn_kaggle/train_data/data/designs -name '*.json' | wc -l
```

If KaggleHub reports that `output_dir` is not empty after an interrupted download, move the incomplete `data/raw/hlsyn_kaggle/` directory to a backup location and rerun the command. The wrapper deliberately does not overwrite a nonempty raw-data directory.

### Notebook 05 cannot find a latency model

Run Notebook 03 to completion first. Notebook 05 queries MLflow for the latest finished run tagged as the final random-row Random Forest baseline.

### Source changes are not visible

Because the project is installed non-editably, reinstall after editing `src/`:

```bash
uv sync --no-editable
```

## Repository Layout

```text
.
├── README.md                  # installation and execution guide
├── EXPERIMENT_REPORT.md       # paper-style experiment report
├── configs/                   # canonical project, model, and split settings
├── data/                      # raw, interim, and processed data lifecycle
├── notebooks/                 # ordered experiment orchestration
├── src/hlsyn/                 # reusable data, modeling, tracking, DSE, and plotting code
├── artifacts/                 # generated model artifacts
└── reports/                   # saved figures and tables
```

## Scope

The ML models prioritize HLS evaluations; they do not replace HLS synthesis. The current evidence supports configuration interpolation for kernels represented in training, while the unseen-kernel experiment shows that configuration-only features do not generalize reliably to arbitrary new programs. See the [experiment report](EXPERIMENT_REPORT.md) for the exact evidence.
