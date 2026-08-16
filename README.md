# HLSyn — ML for QoR Prediction & Design Space Exploration

## Project overview

This project investigates whether machine learning can predict hardware Quality of Results (QoR) from High-Level Synthesis (HLS) design configurations and prioritize promising configurations before expensive HLS evaluation.

```text
HLS program + design configuration
                ↓
        ML surrogate model
                ↓
          QoR prediction
                ↓
         ML-assisted DSE
```

ML is a fast surrogate for prioritizing candidate design points; it does not replace HLS or EDA tools.

- **HLS (High-Level Synthesis):** transforms a high-level C/C++ description into a hardware design.
- **Design Point:** one concrete design/configuration choice.
- **QoR (Quality of Results):** hardware performance and resource-quality metrics returned by HLS evaluation.
- **DSE (Design Space Exploration):** searches configuration choices and their QoR trade-offs.
- **Pareto Frontier:** the non-dominated designs for which no objective can improve without worsening another.

## Main ML task

The primary future target is performance/latency. A later experiment may predict one resource metric, such as DSP or LUT usage. Exact target and feature columns will be selected only after inspecting the real dataset schema.

The planned model progression is:

```text
DummyRegressor -> Ridge -> Random Forest
```

This progression establishes a no-skill baseline, tests approximately linear relationships, and then tests nonlinear relationships and feature interactions without unnecessary model proliferation.

Evaluation will use MAE, RMSE, R², and predicted-versus-actual plots. Random row splitting will be compared with a kernel-aware group split to test generalization to unseen programs/kernels and avoid optimistic leakage between configurations of the same kernel.

## Project structure

- `configs/`: project, model, and split experiment parameters.
- `data/`: raw, intermediate, and model-ready datasets.
- `notebooks/`: ordered exploration and experiment narratives.
- `src/hlsyn/`: reusable project logic.
- `artifacts/`: generated models, predictions, and metrics.
- `reports/`: generated figures and tables.

## Environment setup

Python 3.11 and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync
```

Launch JupyterLab:

```bash
uv run jupyter lab
```

Launch the local MLflow UI:

```bash
uv run mlflow ui
```

Machine-specific paths may be set in a local `.env` file by copying `.env.example`. Experiment parameters belong in YAML under `configs/`.

## Data

Real dataset files are intentionally excluded from Git. Place untouched downloaded files under:

```text
data/raw/
```

The intended source is the HLSyn dataset / Kaggle HLS competition dataset, but no column names or row semantics are assumed before schema inspection.

## Modeling principles

1. Treat one HLS configuration as one design point once the real schema confirms that interpretation.
2. Inspect the real schema before defining features, targets, groups, or validity filters; never invent dataset columns.
3. Fit preprocessing only on training data to prevent leakage.
4. Compare random row splitting with kernel-aware group splitting.
5. Use prediction to support an ML-assisted DSE demonstration, not as an end in itself.
6. Never claim ML replaces HLS or EDA evaluation.
7. Prefer a simple, interpretable experiment design over a large model catalog.
8. Build an original project rather than reproducing the HLSyn paper.

The next phase is **Phase 2 — Dataset Acquisition & Schema Inspection**.
