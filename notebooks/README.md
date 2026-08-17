# Notebooks

Run notebooks in numeric order. They are for exploration, visualization, explanation, and experimentation; reusable logic belongs in `src/hlsyn/`.

1. `01_schema_inspection.ipynb` — inspect the real files and establish schema semantics.
2. `02_eda.ipynb` — explore validated fields and distributions.
3. `03_baseline_models.ipynb` — random-row Dummy, Ridge, Random Forest, and XGBoost evaluation.
4. `04_kernel_aware_evaluation.ipynb` — group-aware tuning and unseen-kernel evaluation.
5. `05_dse_pareto.ipynb` — tuned latency/LUT surrogates and per-kernel Pareto prioritization.

Launch Jupyter from the project root. Every notebook loads paths and experiment
settings through `hlsyn.config.load_project_config()`; notebooks do not parse YAML.
