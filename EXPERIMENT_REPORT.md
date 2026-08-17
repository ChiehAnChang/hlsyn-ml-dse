# Configuration-Only QoR Surrogates for Pareto-Guided HLS Design Space Exploration

## Abstract

High-level synthesis (HLS) translates a C/C++ program into an FPGA hardware implementation. The same program can be synthesized under many configurations, and each configuration can change both execution latency and hardware-resource use. Evaluating every configuration with HLS is expensive, so this project tests whether machine-learning surrogates can prioritize candidates before hardware evaluation. From 46,141 HLSyn design points, we retain 13,424 valid, positive-latency examples spanning 42 kernels and train configuration-only regressors. Under a random row split, which tests new configurations of familiar kernels, Random Forest reaches a latency MAE of 2.04 million cycles and R² of 0.758; XGBoost reaches R² of 0.787. When nine entire kernels are held out, however, every model has negative R² and the median Dummy baseline has the lowest MAE. This is the central generalization result. For seen-kernel design-space exploration, separately tuned latency and LUT-utilization surrogates rank candidate Pareto layers. On the representative `gemm-p` kernel, evaluating 13.46% of candidates retrospectively recovers 58.33% of the actual Pareto frontier. The model is therefore useful as a prioritization surrogate within its observed kernel domain, not as a replacement for HLS or as a reliable predictor for arbitrary unseen programs.

## 1. Introduction

An HLS engineer starts with a program and asks a compiler to construct hardware that performs the same computation. Unlike compiling software for a CPU, this process must decide how much computation happens in parallel, which loops are pipelined, and how data is partitioned or tiled. One program can therefore produce many hardware implementations.

A **design point** is one concrete set of these choices. HLS evaluates the point and reports its **quality of results (QoR)**: in this project, the primary performance quantity is latency in clock cycles, while resource quantities describe how much FPGA hardware the implementation consumes. Lower latency is desirable, but a very fast implementation may require substantially more lookup tables (LUTs), memory blocks, arithmetic units, or flip-flops.

Searching these trade-offs is **design space exploration (DSE)**. Exhaustively synthesizing every point is costly because every label requires an HLS tool run. The experiment here learns an **ML surrogate model** from already evaluated points. The surrogate is cheap to query and can rank candidates so that the expensive HLS tool is applied first to the most promising ones:

```text
C/C++ kernel + HLS configuration
                │
                ▼
        ML QoR surrogate
                │
                ▼
 predicted latency + predicted LUT utilization
                │
                ▼
    per-kernel Pareto prioritization
                │
                ▼
      selected candidates for HLS validation
```

The goal is **ML-assisted DSE, not replacement of HLS or EDA tools**. HLS remains the source of truth for latency, validity, and resource use.

This scope is also different from ML for ASIC physical design. The present path is:

```text
C/C++ → HLS configuration → hardware QoR prediction and DSE
```

It does not model the later ASIC path:

```text
RTL → logic synthesis → placement → routing → timing, power, and area
```

The project asks two distinct questions. First, can configuration-only models interpolate among new design points for kernels represented in training? Second, can the same models transfer to a program whose entire kernel was absent from training? Treating those questions separately prevents an optimistic random split from being mistaken for general cross-program performance.

## 2. Dataset and Problem Formulation

The local source is the HLSyn Kaggle competition dataset named in [`configs/project.yaml`](configs/project.yaml). Notebook 01 reads 105 JSON files under three dataset versions (`v18`, `v20`, and `v21`). Each JSON entry represents one design point identified by the combination of version, kernel, and configuration string. It contains:

- `point`: the HLS configuration;
- `valid`: whether the design point is valid;
- `perf`: measured latency in clock cycles;
- `res_util`: BRAM, DSP, LUT, and flip-flop utilization and totals.

The configuration union contains 36 knobs: parallelization (`__PARA__*`), pipelining (`__PIPE__*`), and tiling (`__TILE__*`). Individual kernels expose only 3–21 of them, producing 25 distinct configuration schemas. Missing values are therefore often structural—one kernel simply does not offer that knob—rather than corrupt observations.

| Verified quantity | Value |
|---|---:|
| Raw design JSON files | 105 |
| Raw design points | 46,141 |
| Valid design points | 13,460 |
| Valid points with zero latency | 36 |
| Final regression rows (`valid == True` and `perf > 0`) | 13,424 |
| Kernels | 42 |
| Configuration features | 36 (26 numeric, 10 categorical) |
| Processed columns | 41 (3 metadata, 36 features, 2 targets) |
| Median latency | 179,537 cycles |
| Latency range | 8–205,960,206 cycles |

Validity is not inferred from latency: 2,012 invalid rows have non-zero `perf`, while 36 valid `spmv-crs` rows have zero `perf`. The regression cohort consequently applies both explicit conditions instead of treating `perf == 0` as a validity flag. No long-tail trimming or target transformation is applied.

![Histogram of latency for the 13,424 valid, positive-latency design points. The x-axis is logarithmic.](reports/figures/02_eda/latency_distribution.png)

**Figure 1 — Latency is strongly long-tailed.** The valid cohort spans more than seven orders of magnitude, from 8 cycles to about 206 million cycles. The logarithmic axis is only for visualization; all models predict the original cycle count. This scale variation makes MAE and RMSE complementary and makes cross-kernel transfer especially demanding.

The primary supervised task is

```text
36 configuration knobs → perf (latency in cycles)
```

The metadata columns `version`, `kernel`, and `configuration` are retained for lineage and grouping but are not model inputs. For DSE, a second surrogate predicts `util-LUT`, the dataset's stored LUT-utilization value and the resource target fixed in the central configuration. It also has fewer zeros in this cohort than the alternative inspected in Notebook 02: 5.01% of LUT observations are zero versus 35.29% for DSP. Both DSE objectives—latency and LUT utilization—are minimized.

## 3. Methodology

### 3.1 Prediction Tasks

Latency prediction estimates the number of cycles required by a valid design. The DSE experiment adds a separately trained LUT-utilization model; it does not reuse latency-model parameters for a different target. The two predictions are aligned on the same held-out candidate rows.

This is deliberately a **configuration-only** experiment. It does not use source code, control/data-flow graphs, kernel names, or learned program embeddings. That makes the setup easy to reproduce, but it also limits what the model can know about a completely new computation.

### 3.2 Leakage-Safe Preprocessing

The 36 knobs contain numeric settings and categorical pipeline modes. A single scikit-learn `ColumnTransformer` handles them:

- Numeric knobs use constant-zero imputation, missingness indicators, and standardization.
- Categorical knobs use a dedicated `__MISSING__` category followed by one-hot encoding; previously unseen categories are ignored at transform time.

The transformer remains inside each model `Pipeline`. It is fitted only on the current training fold, then applied to validation or test data. This matters because fitting imputation, scaling, or category vocabularies before splitting would leak test-set information into training.

### 3.3 Models as Experimental Questions

The model sequence is fixed in the central configuration:

- **DummyRegressor** predicts the training median. It establishes the no-skill baseline and is not tuned.
- **Ridge** asks whether an approximately linear relationship between encoded configuration knobs and latency is sufficient.
- **Random Forest** asks whether nonlinear thresholds and interactions between configuration choices improve prediction.
- **XGBoost** provides a second nonlinear, boosted-tree test rather than assuming one tree ensemble is representative.

Ridge uses 15 Optuna TPE trials. Random Forest and XGBoost each use 20. Every tuned model uses three-fold cross-validation on training data only and minimizes validation MAE. The random protocol uses shuffled `KFold`; the unseen-kernel protocol uses `GroupKFold`, which keeps complete kernels together. All stochastic components use the single seed `2026` from [`configs/project.yaml`](configs/project.yaml).

### 3.4 Metrics

- **MAE** is the average absolute cycle error. It answers how far a prediction is from the measurement in typical absolute terms and is the tuning objective.
- **RMSE** squares errors before averaging, so a few very large mistakes receive more weight. This is useful for the long latency tail.
- **R²** compares squared error with predicting the test-set mean. `1` is perfect, `0` is no better than that mean, and a negative value means the model is worse on that test set.

No single metric is sufficient. In particular, the median Dummy can have favorable MAE on a skewed distribution while still having negative R².

## 4. Evaluation Strategy: Random Rows vs. Unseen Kernels

An intuitive analogy is evaluating a vision model on new photographs of familiar object categories versus evaluating it on a category never shown during training. Both are valid questions, but they measure different kinds of generalization.

The **random-row split** assigns 80% of rows to training and 20% to testing with seed `2026`. It produces 10,739 training rows and 2,685 test rows. All 42 kernels occur on both sides, so the test asks whether the model can estimate new configurations for familiar programs. Closely related configurations from one kernel may appear in both partitions; this is expected for this protocol, but it can make the result optimistic if interpreted as transfer to new programs.

The **kernel-aware split** uses `GroupShuffleSplit` with `kernel` as the group. It places all rows from a kernel in exactly one partition: 11,940 rows from 33 kernels for training and 1,484 rows from 9 kernels for testing, with zero kernel overlap. Inner tuning uses `GroupKFold`, so held-out kernels enter neither preprocessing nor hyperparameter selection. This protocol directly asks:

> Can the configuration-only surrogate generalize to an unseen kernel?

Because the two protocols contain different test rows and different latency distributions, their raw MAE and RMSE magnitudes should not be subtracted as if they were measurements on the same population. The within-protocol ranking and the collapse from positive to negative R² provide the clearest evidence.

## 5. Experimental Results

The table reports the latest completed MLflow final run for each model and protocol. MAE and RMSE are rounded to the nearest cycle; R² is rounded to three decimals.

| Evaluation | Model | MAE (cycles) ↓ | RMSE (cycles) ↓ | R² ↑ |
|---|---|---:|---:|---:|
| Random rows | Dummy | 4,754,518 | 24,796,517 | -0.036 |
| Random rows | Ridge | 8,167,725 | 20,589,595 | 0.286 |
| Random rows | **Random Forest** | **2,038,464** | 11,984,463 | 0.758 |
| Random rows | **XGBoost** | 2,073,147 | **11,255,266** | **0.787** |
| Unseen kernels | **Dummy** | **1,430,346** | **3,806,440** | **-0.142** |
| Unseen kernels | Ridge | 7,206,724 | 13,274,938 | -12.885 |
| Unseen kernels | Random Forest | 2,705,815 | 6,438,314 | -2.266 |
| Unseen kernels | XGBoost | 2,759,247 | 6,517,651 | -2.347 |

Under random rows, both nonlinear models learn useful configuration interactions. Random Forest reduces MAE by 57.1% relative to the Dummy baseline. XGBoost has slightly worse MAE than Random Forest but the best RMSE and R², indicating fewer or smaller large residuals overall. Ridge is not competitive: its MAE is worse than the median baseline despite its positive R². On this long-tailed target, absolute-error and squared-error-based summaries rank the models differently.

Under unseen kernels, the conclusion reverses. The Dummy baseline wins all three metrics, and every model has negative R². Random Forest and XGBoost remain closer than Ridge, but neither tree model extracts a cross-kernel signal strong enough to beat the simple baseline on these nine programs. This is not a failed evaluation protocol; it is evidence that random-row performance should be interpreted as familiar-kernel interpolation rather than general QoR prediction for arbitrary new code.

| Familiar-kernel configurations | Entirely unseen kernels |
|---|---|
| ![Random Forest predicted versus actual latency under the random-row split.](reports/figures/03_baseline_models/random_forest_predicted_vs_actual.png) | ![Random Forest predicted versus actual latency when complete kernels are held out.](reports/figures/04_kernel_aware/random_forest_predicted_vs_actual.png) |

**Figure 2 — The evaluation protocol changes the story.** Each dot is a test design point; the dashed diagonal is perfect prediction, and both axes are logarithmic. With familiar kernels, predictions broadly track the diagonal across the latency range. With unseen kernels, predictions form kernel-scale bands and depart substantially from the diagonal. The visual pattern agrees with R² changing from `0.758` to `-2.266` for Random Forest.

## 6. ML-Assisted Design Space Exploration

Prediction is useful only if it changes an engineering decision. Consider a kernel with hundreds of legal configurations. One point may be fastest but require many LUTs; another may use fewer LUTs but run slowly. There is no single best point until the engineer states how much speed or resource use matters.

Notebook 05 reconstructs the random-row split and treats its 2,685 test rows as unevaluated candidates from familiar kernels. It reuses the tuned latency Random Forest from Notebook 03 and independently tunes another Random Forest for `util-LUT`. The LUT surrogate improves over its median Dummy baseline from MAE `0.1077`, RMSE `0.1815`, and R² `-0.1696` to MAE `0.0381`, RMSE `0.0751`, and R² `0.7996`.

The operational workflow is:

```text
candidate configurations
        → predicted latency and LUT utilization
        → compare trade-offs within each kernel
        → assign successive predicted Pareto ranks
        → synthesize lower-rank candidates first
        → confirm QoR with the HLS tool
```

Comparisons are made **within a kernel**. Two configurations from different programs are not interchangeable alternatives, so a global cross-kernel Pareto frontier would not be meaningful. Actual QoR is hidden during prioritization and used only afterward to evaluate how many truly non-dominated points the ordering would recover.

## 7. Pareto Analysis

A point is **dominated** if another candidate is no worse in both latency and LUT utilization and strictly better in at least one. The **Pareto frontier** contains the non-dominated points. Improving one objective from a frontier point necessarily sacrifices the other, so the frontier exposes the engineering trade-off rather than collapsing it into an arbitrary weighted score.

Notebook 05 chooses `gemm-p` as the representative kernel because it has the largest candidate set, not because it has the strongest outcome. Its random-split test partition contains 208 candidates.

![Predicted latency versus predicted LUT utilization for 208 gemm-p candidates, with the predicted Pareto frontier highlighted.](reports/figures/05_dse_pareto/gemm-p_predicted_pareto.png)

**Figure 3 — Predicted Pareto frontier for `gemm-p`.** Each point is one candidate; both axes are minimized, and latency uses a log scale. The 16 orange points are non-dominated under surrogate predictions. They range from low-LUT, slower candidates to higher-LUT, faster candidates. They are hypotheses to test, not guaranteed optima.

Retrospective HLS measurements contain 12 actual Pareto points. Only 3 are also on the predicted frontier, giving frontier precision `18.75%` and recall `25.00%`. Exact frontier classification is therefore weak. Expanding the retrospective evaluation through predicted Pareto ranks 1–2 selects 28 of 208 candidates (`13.46%`) and recovers 7 of 12 actual frontier points (`58.33%`). Full recovery occurs only by rank 9, after evaluating 164 candidates (`78.85%`). The rank-2 threshold is known only after consulting actual QoR; it is an evaluation result, not a deployable stopping oracle.

![Fraction of gemm-p candidates evaluated versus recovered actual Pareto points.](reports/figures/05_dse_pareto/gemm-p_budget_vs_pareto_recovery.png)

**Figure 4 — Evaluation budget versus actual Pareto recovery.** The blue curve evaluates candidates in predicted Pareto-rank order; the dashed diagonal is the expected recovery under random ordering. Early ranks enrich the queue with actual Pareto points, but the plateau and late full recovery show why the surrogate cannot replace measurement. This is a prioritization result for one representative seen kernel, not a guarantee for every kernel.

## 8. Discussion

**What did ML learn?** For kernels represented in training, Random Forest and XGBoost learned nonlinear relationships between HLS knobs and latency that linear Ridge did not capture. The random-row metrics and diagonal trend support configuration interpolation within the observed kernel domain. The separately tuned LUT model also recovered substantial signal, enabling a two-objective ranking rather than latency-only screening.

**Where did it fail?** Holding out complete kernels removed that advantage. The most direct evidence is that the no-skill median predictor beat every learned model and all R² values were negative. A plausible mechanism is the deliberate omission of kernel identity and program structure: a knob value describes how a transformation is configured, but not the amount or kind of computation to which it is applied. The 25 kernel-dependent knob schemas and large differences in per-kernel latency scale are consistent with this explanation, although this experiment does not isolate a single causal factor.

**When is the surrogate useful?** The supported use case is screening additional configurations for a known kernel family represented in the training data. An engineer can synthesize the first predicted Pareto layer, inspect the measurements, then expand the budget through later layers. The `gemm-p` result demonstrates enrichment—more than half of its actual frontier appears within the first 13.46% of the retrospective ordered queue—even though exact predicted-front overlap is low.

**What still requires HLS?** Candidate validity, final cycle latency, resource utilization, and actual Pareto membership must all be confirmed by the HLS tool. Predictions can decide *what to evaluate first*; they cannot certify an implementation or establish hardware QoR.

## 9. Limitations

1. **Dataset scope.** Results are specific to the local HLSyn data, its 42 kernels, three recorded versions, and available configuration knobs. They do not establish performance for other HLS tools, FPGA families, or program distributions.
2. **Configuration-only features.** The model receives no source code, graph representation, kernel embedding, or static program features. The unseen-kernel result shows that this representation is insufficient for reliable cross-program transfer.
3. **One kernel-aware outer split.** Notebook 04 evaluates one seeded `GroupShuffleSplit`, not repeated group splits or leave-one-kernel-out cross-validation. The nine held-out kernels give a valid test for this partition, but not a confidence interval over all possible kernel partitions.
4. **Long-tailed raw target.** Latency is modeled in cycles without clipping or a log-target transformation. RMSE is consequently sensitive to rare, extremely high-latency designs.
5. **Valid-design regression only.** The experiment filters to valid, positive-latency rows and does not train a validity classifier. A production DSE flow would need to handle invalid candidates before trusting regression outputs.
6. **Retrospective DSE.** Notebook 05 simulates prioritization on labeled, randomly held-out rows from familiar kernels. It does not run a new HLS campaign or demonstrate online adaptation after each measurement.
7. **Representative, not aggregate, operating point.** This report uses the automatically selected largest candidate kernel, `gemm-p`. Notebook 05 saves curves for all 42 kernels but does not persist one aggregate recovery statistic; no project-wide budget claim is made.
8. **Predicted is not actual Pareto.** Low direct frontier precision and recall show that predicted non-dominance is uncertain. Final selection always requires HLS validation.
9. **HLS/FPGA boundary.** This project predicts HLS latency and FPGA resource utilization. It does not model ASIC placement, routing, timing closure, power, or post-layout PPA.

## 10. Conclusion

Can ML predict hardware QoR well enough to assist HLS design space exploration? **Yes, within a bounded seen-kernel setting; not reliably for arbitrary unseen kernels in the present configuration-only formulation.** Nonlinear models substantially outperform simple baselines on new configurations of familiar kernels, and the two-surrogate DSE demonstration enriches an early evaluation queue with actual Pareto points. The kernel-aware experiment is equally important: it prevents the random-split result from being overstated. The appropriate role of the model is a surrogate for prioritization. HLS synthesis remains the authority for validity, QoR, and final Pareto decisions.

## Reproducibility

### Repository Structure

The tree below reflects the current project. Unversioned generated data, MLflow state, and model artifacts are marked with `*`; they exist in the completed local experiment but are ignored by Git. Report figures are versioned so this document renders on GitHub. User-local `.git/`, `.venv/`, `.env`, and cache directories are omitted.

```text
.
├── README.md
├── EXPERIMENT_REPORT.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── .env.example
├── configs/
│   ├── project.yaml
│   ├── models/
│   │   ├── dummy.yaml
│   │   ├── ridge.yaml
│   │   ├── random_forest.yaml
│   │   └── xgboost.yaml
│   └── splits/
│       ├── random.yaml
│       └── group_kernel.yaml
├── data/
│   ├── README.md
│   ├── raw/hlsyn_kaggle/                          *
│   ├── interim/hlsyn_design_points.parquet        *
│   └── processed/hlsyn_regression.parquet         *
├── notebooks/
│   ├── README.md
│   ├── 01_schema_inspection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_kernel_aware_evaluation.ipynb
│   └── 05_dse_pareto.ipynb
├── src/hlsyn/
│   ├── config.py
│   ├── data/{download.py,load.py}
│   ├── features/build.py
│   ├── modeling/{train.py,evaluate.py}
│   ├── tracking/mlflow_utils.py
│   ├── dse/pareto.py
│   └── visualization/plots.py
├── mlflow.db                                      *
├── artifacts/
│   ├── models/mlflow/                             *
│   ├── metrics/
│   └── predictions/
└── reports/
    ├── figures/{02_eda,03_baseline_models,04_kernel_aware,05_dse_pareto}/
    └── tables/
```

### Reproducing the Experiments

Python 3.11 and [`uv`](https://docs.astral.sh/uv/) are required. The verified project environment uses a regular, non-editable install because the local Python startup ignores the hidden `.pth` file created by this environment's editable install. From the repository root:

```bash
uv sync --no-editable
```

Copy the environment template, add a Kaggle API token to the local `.env`, and download the competition data through the project wrapper:

```bash
cp .env.example .env
# Edit .env and set KAGGLE_API_TOKEN without committing it.
uv run --no-editable python -m hlsyn.data.download
```

Before running Notebook 01, confirm that the untouched extracted design tree exists at:

```text
data/raw/hlsyn_kaggle/train_data/data/designs/{v18,v20,v21}/
```

The current local download is expanded at this path. If a client version leaves only an archive, extract it unchanged under `data/raw/hlsyn_kaggle/`; no project step edits raw source files. If the dataset is already available, place the untouched files there and skip the download command.

Then launch Jupyter from the project root:

```bash
uv run --no-editable jupyter lab
```

Run the notebooks in strict numeric order:

1. [`01_schema_inspection.ipynb`](notebooks/01_schema_inspection.ipynb) validates the real JSON schema and writes the flattened interim Parquet.
2. [`02_eda.ipynb`](notebooks/02_eda.ipynb) defines the valid, positive-latency cohort, writes the processed Parquet, and saves the EDA figure.
3. [`03_baseline_models.ipynb`](notebooks/03_baseline_models.ipynb) runs tuned random-row latency experiments.
4. [`04_kernel_aware_evaluation.ipynb`](notebooks/04_kernel_aware_evaluation.ipynb) runs group-isolated tuning and unseen-kernel evaluation.
5. [`05_dse_pareto.ipynb`](notebooks/05_dse_pareto.ipynb) reads the latest tagged latency run, trains the LUT surrogate, and generates Pareto-prioritization outputs.

Re-run `uv sync --no-editable` after changing code under `src/`, because a non-editable install does not reflect source changes automatically. All paths, targets, experiment names, split choices, and the seed are loaded through `hlsyn.config.load_project_config()`. Model and split YAML files cannot override the global seed. The completed run should recreate:

- `data/interim/hlsyn_design_points.parquet`;
- `data/processed/hlsyn_regression.parquet`;
- `mlflow.db` and `artifacts/models/mlflow/`;
- figures under `reports/figures/02_eda/` through `reports/figures/05_dse_pareto/`.

Inspect the tracked experiments with:

```bash
uv run --no-editable mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The canonical experiments are `hlsyn_random_row_latency`, `hlsyn_kernel_aware_latency`, and `hlsyn_random_row_lut`. Re-running notebooks creates new MLflow runs; downstream lookup uses semantic tags and selects the latest completed final run rather than relying on execution order or a hard-coded run ID.

## Appendix A — Dataset Details

### A.1 Schema and Cohort Construction

| Stage | Rows × columns | Contents |
|---|---:|---|
| Raw JSON | 46,141 design points | Nested `valid`, `perf`, `point`, and `res_util` records |
| Flattened interim | 46,141 × 49 | 3 metadata + validity + latency + 36 union knobs + 8 resource fields |
| Processed regression | 13,424 × 41 | 3 metadata + 36 knobs + `perf` + `util-LUT` |

The eight raw resource fields are `util-BRAM`, `util-DSP`, `util-LUT`, `util-FF`, `total-BRAM`, `total-DSP`, `total-LUT`, and `total-FF`. Their schema is constant across all 105 files. Configuration schemas vary by kernel, but each individual file has one internally consistent top-level, point, and resource schema. The composite `(version, kernel, configuration)` identifier has no duplicates in the flattened table.

| Feature family | Count | Processed type | Treatment |
|---|---:|---|---|
| `__PARA__*` | 17 | Numeric | Zero imputation + missing indicator + standardization |
| `__PIPE__*` | 10 | Categorical | Missing category + one-hot encoding |
| `__TILE__*` | 9 | Numeric | Zero imputation + missing indicator + standardization |

The processed dataset contains 8,259 `v18`, 4,233 `v20`, and 932 `v21` rows. `configuration` alone is not globally unique because equivalent configuration strings can occur across versions or kernels; it remains metadata rather than a predictor. The processed Parquet itself is neither imputed nor scaled—those transformations occur only inside fitted model pipelines.

### A.2 Target and Resource Statistics

| Statistic | `perf` (cycles) | `util-LUT` |
|---|---:|---:|
| Count | 13,424 | 13,424 |
| Mean | 5,376,955 | 0.130848 |
| Median | 179,537 | 0.06 |
| Minimum | 8 | 0.00 |
| Maximum | 205,960,206 | 0.79 |
| Zero observations | 0 | 672 (5.006%) |

Latency quartiles are 29,882.5, 179,537, and 1,357,716 cycles; the 95th percentile is 13,443,541 cycles and skewness is `6.9553`. These values explain why a single absolute-error summary can hide important tail behavior.

### A.3 Per-Kernel Regression Cohort

<details>
<summary>Show all 42 kernel counts and median latencies</summary>

| Kernel | Rows | Median latency | Kernel | Rows | Median latency |
|---|---:|---:|---|---:|---:|
| `2mm` | 640 | 836,513.0 | `3mm` | 399 | 5,530,815.0 |
| `adi` | 212 | 32,118,480.0 | `aes` | 88 | 6,962.0 |
| `atax` | 659 | 29,884.0 | `atax-medium` | 115 | 478,464.0 |
| `bicg` | 586 | 110,424.5 | `bicg-large` | 66 | 1,002,149.0 |
| `bicg-medium` | 227 | 2,179,436.0 | `correlation` | 258 | 3,325,806.5 |
| `covariance` | 129 | 1,164,841.0 | `doitgen` | 175 | 2,904,501.0 |
| `doitgen-red` | 629 | 2,358,752.0 | `fdtd-2d` | 137 | 394,309.0 |
| `fdtd-2d-large` | 83 | 5,179,365.0 | `gemm-blocked` | 381 | 216,017.0 |
| `gemm-ncubed` | 608 | 332,289.0 | `gemm-p` | 1,094 | 39,565.5 |
| `gemm-p-large` | 164 | 2,994,315.0 | `gemver` | 481 | 43,206.0 |
| `gemver-medium` | 311 | 201,238,606.0 | `gesummv` | 479 | 20,225.0 |
| `gesummv-medium` | 247 | 254,763.0 | `heat-3d` | 78 | 5,192,761.0 |
| `jacobi-1d` | 298 | 8,349.0 | `jacobi-2d` | 201 | 1,529,441.0 |
| `md` | 9 | 31,157.0 | `mvt` | 951 | 26,596.0 |
| `mvt-medium` | 298 | 481,029.0 | `nw` | 624 | 50,976.0 |
| `seidel-2d` | 33 | 34,271,081.0 | `spmv-crs` | 79 | 3,740.0 |
| `spmv-ellpack` | 171 | 7,755.0 | `stencil` | 822 | 37,666.0 |
| `stencil-3d` | 154 | 172,861.5 | `symm` | 177 | 1,552,686.0 |
| `symm-opt` | 313 | 684,319.0 | `symm-opt-medium` | 103 | 25,127,167.0 |
| `syr2k` | 321 | 103,610.0 | `syrk` | 252 | 84,947.0 |
| `trmm` | 97 | 4,384,897.0 | `trmm-opt` | 275 | 527,557.0 |

</details>

## Appendix B — Additional Model Results

### B.1 Latest Final MLflow Runs

| Protocol / target | Model | MLflow run ID | Best CV MAE |
|---|---|---|---:|
| Random rows / `perf` | Dummy | `3f5414c970364bee982a1cf2d268c8a6` | — |
| Random rows / `perf` | Ridge | `b9d7149556354f989b6609a1ac7423a3` | 8,393,663.498 |
| Random rows / `perf` | Random Forest | `f76658038d0b45e4ab33786ebd25d618` | 2,405,135.210 |
| Random rows / `perf` | XGBoost | `edda3e7afb0347a4b79c6797366b288d` | 2,485,708.807 |
| Unseen kernels / `perf` | Dummy | `d072d701c1e040d993bc1c31cd33115a` | — |
| Unseen kernels / `perf` | Ridge | `f80d58eb73d546be98667f926c8e3980` | 16,459,631.600 |
| Unseen kernels / `perf` | Random Forest | `ba4482b2bf7e4e91ae5d2a6f5dd6271c` | 10,455,587.281 |
| Unseen kernels / `perf` | XGBoost | `08bfd785fe034be5a6f34f29bcbd2ad2` | 9,559,884.477 |
| Random rows / `util-LUT` | Random Forest | `7099c85de52442c3b505c2424f5e9138` | 0.041723 |

CV MAE is a model-selection statistic from training folds, not a substitute for the final held-out metrics in Section 5. The group-aware CV values are especially variable because folds contain different complete kernels.

### B.2 Additional Random-Row Diagnostic

![XGBoost predicted versus actual latency under the random-row split.](reports/figures/03_baseline_models/xgboost_predicted_vs_actual.png)

**Figure B1 — XGBoost random-row predictions.** The plotted points use log axes. The metrics include every test prediction, but 245 non-positive XGBoost predictions cannot appear on a logarithmic predicted axis and are excluded from this diagnostic only.

## Appendix C — Kernel-Aware Evaluation

The outer split holds out these nine kernels in full:

```text
aes, bicg-medium, fdtd-2d-large, gemm-p-large, heat-3d,
jacobi-1d, spmv-crs, stencil-3d, symm-opt
```

The 33 training kernels and 9 test kernels have no overlap. Hyperparameter selection uses three-fold `GroupKFold` on the 33 training kernels; the outer test kernels are touched only once for final evaluation.

![XGBoost predicted versus actual latency for nine completely unseen kernels.](reports/figures/04_kernel_aware/xgboost_predicted_vs_actual.png)

**Figure C1 — XGBoost unseen-kernel diagnostic.** The metrics include all 1,484 test rows. Seven non-positive predictions are omitted only from the log-scale plot. Notebook 04 produces cohort-level diagnostics for the held-out kernel set; it does not record separate per-kernel metrics, so none are fabricated here.

## Appendix D — Pareto Frontiers and Budget Curves

### D.1 Representative Actual Frontier

![Actual latency versus actual LUT utilization for the representative gemm-p candidate set.](reports/figures/05_dse_pareto/gemm-p_actual_pareto.png)

**Figure D1 — Actual `gemm-p` frontier.** Orange points are the 12 non-dominated candidates under measured latency and LUT utilization. Comparing this figure with Figure 3 reveals why the predicted frontier is a prioritization device rather than ground truth.

### D.2 All Per-Kernel Budget-Recovery Curves

Notebook 05 generates predicted/actual frontier scatterplots only for the representative `gemm-p` kernel. Its 42 batch-generated per-kernel artifacts are **budget-versus-recall curves**, not frontier scatterplots; the labels below preserve that distinction. In every plot, the x-axis is the fraction of that kernel's candidates evaluated in successive predicted Pareto-rank order, and the y-axis is the fraction of its actual Pareto frontier recovered.

<details>
<summary>Show all 42 per-kernel budget-recovery figures</summary>

| Kernel | Budget-recovery curve | Kernel | Budget-recovery curve |
|---|---|---|---|
| **2mm** | <img src="reports/figures/05_dse_pareto/per_kernel/2mm_budget_vs_pareto_recovery.png" alt="2mm evaluation budget versus actual Pareto recovery" width="420"> | **3mm** | <img src="reports/figures/05_dse_pareto/per_kernel/3mm_budget_vs_pareto_recovery.png" alt="3mm evaluation budget versus actual Pareto recovery" width="420"> |
| **adi** | <img src="reports/figures/05_dse_pareto/per_kernel/adi_budget_vs_pareto_recovery.png" alt="adi evaluation budget versus actual Pareto recovery" width="420"> | **aes** | <img src="reports/figures/05_dse_pareto/per_kernel/aes_budget_vs_pareto_recovery.png" alt="aes evaluation budget versus actual Pareto recovery" width="420"> |
| **atax** | <img src="reports/figures/05_dse_pareto/per_kernel/atax_budget_vs_pareto_recovery.png" alt="atax evaluation budget versus actual Pareto recovery" width="420"> | **atax-medium** | <img src="reports/figures/05_dse_pareto/per_kernel/atax-medium_budget_vs_pareto_recovery.png" alt="atax-medium evaluation budget versus actual Pareto recovery" width="420"> |
| **bicg** | <img src="reports/figures/05_dse_pareto/per_kernel/bicg_budget_vs_pareto_recovery.png" alt="bicg evaluation budget versus actual Pareto recovery" width="420"> | **bicg-large** | <img src="reports/figures/05_dse_pareto/per_kernel/bicg-large_budget_vs_pareto_recovery.png" alt="bicg-large evaluation budget versus actual Pareto recovery" width="420"> |
| **bicg-medium** | <img src="reports/figures/05_dse_pareto/per_kernel/bicg-medium_budget_vs_pareto_recovery.png" alt="bicg-medium evaluation budget versus actual Pareto recovery" width="420"> | **correlation** | <img src="reports/figures/05_dse_pareto/per_kernel/correlation_budget_vs_pareto_recovery.png" alt="correlation evaluation budget versus actual Pareto recovery" width="420"> |
| **covariance** | <img src="reports/figures/05_dse_pareto/per_kernel/covariance_budget_vs_pareto_recovery.png" alt="covariance evaluation budget versus actual Pareto recovery" width="420"> | **doitgen** | <img src="reports/figures/05_dse_pareto/per_kernel/doitgen_budget_vs_pareto_recovery.png" alt="doitgen evaluation budget versus actual Pareto recovery" width="420"> |
| **doitgen-red** | <img src="reports/figures/05_dse_pareto/per_kernel/doitgen-red_budget_vs_pareto_recovery.png" alt="doitgen-red evaluation budget versus actual Pareto recovery" width="420"> | **fdtd-2d** | <img src="reports/figures/05_dse_pareto/per_kernel/fdtd-2d_budget_vs_pareto_recovery.png" alt="fdtd-2d evaluation budget versus actual Pareto recovery" width="420"> |
| **fdtd-2d-large** | <img src="reports/figures/05_dse_pareto/per_kernel/fdtd-2d-large_budget_vs_pareto_recovery.png" alt="fdtd-2d-large evaluation budget versus actual Pareto recovery" width="420"> | **gemm-blocked** | <img src="reports/figures/05_dse_pareto/per_kernel/gemm-blocked_budget_vs_pareto_recovery.png" alt="gemm-blocked evaluation budget versus actual Pareto recovery" width="420"> |
| **gemm-ncubed** | <img src="reports/figures/05_dse_pareto/per_kernel/gemm-ncubed_budget_vs_pareto_recovery.png" alt="gemm-ncubed evaluation budget versus actual Pareto recovery" width="420"> | **gemm-p** | <img src="reports/figures/05_dse_pareto/per_kernel/gemm-p_budget_vs_pareto_recovery.png" alt="gemm-p evaluation budget versus actual Pareto recovery" width="420"> |
| **gemm-p-large** | <img src="reports/figures/05_dse_pareto/per_kernel/gemm-p-large_budget_vs_pareto_recovery.png" alt="gemm-p-large evaluation budget versus actual Pareto recovery" width="420"> | **gemver** | <img src="reports/figures/05_dse_pareto/per_kernel/gemver_budget_vs_pareto_recovery.png" alt="gemver evaluation budget versus actual Pareto recovery" width="420"> |
| **gemver-medium** | <img src="reports/figures/05_dse_pareto/per_kernel/gemver-medium_budget_vs_pareto_recovery.png" alt="gemver-medium evaluation budget versus actual Pareto recovery" width="420"> | **gesummv** | <img src="reports/figures/05_dse_pareto/per_kernel/gesummv_budget_vs_pareto_recovery.png" alt="gesummv evaluation budget versus actual Pareto recovery" width="420"> |
| **gesummv-medium** | <img src="reports/figures/05_dse_pareto/per_kernel/gesummv-medium_budget_vs_pareto_recovery.png" alt="gesummv-medium evaluation budget versus actual Pareto recovery" width="420"> | **heat-3d** | <img src="reports/figures/05_dse_pareto/per_kernel/heat-3d_budget_vs_pareto_recovery.png" alt="heat-3d evaluation budget versus actual Pareto recovery" width="420"> |
| **jacobi-1d** | <img src="reports/figures/05_dse_pareto/per_kernel/jacobi-1d_budget_vs_pareto_recovery.png" alt="jacobi-1d evaluation budget versus actual Pareto recovery" width="420"> | **jacobi-2d** | <img src="reports/figures/05_dse_pareto/per_kernel/jacobi-2d_budget_vs_pareto_recovery.png" alt="jacobi-2d evaluation budget versus actual Pareto recovery" width="420"> |
| **md** | <img src="reports/figures/05_dse_pareto/per_kernel/md_budget_vs_pareto_recovery.png" alt="md evaluation budget versus actual Pareto recovery" width="420"> | **mvt** | <img src="reports/figures/05_dse_pareto/per_kernel/mvt_budget_vs_pareto_recovery.png" alt="mvt evaluation budget versus actual Pareto recovery" width="420"> |
| **mvt-medium** | <img src="reports/figures/05_dse_pareto/per_kernel/mvt-medium_budget_vs_pareto_recovery.png" alt="mvt-medium evaluation budget versus actual Pareto recovery" width="420"> | **nw** | <img src="reports/figures/05_dse_pareto/per_kernel/nw_budget_vs_pareto_recovery.png" alt="nw evaluation budget versus actual Pareto recovery" width="420"> |
| **seidel-2d** | <img src="reports/figures/05_dse_pareto/per_kernel/seidel-2d_budget_vs_pareto_recovery.png" alt="seidel-2d evaluation budget versus actual Pareto recovery" width="420"> | **spmv-crs** | <img src="reports/figures/05_dse_pareto/per_kernel/spmv-crs_budget_vs_pareto_recovery.png" alt="spmv-crs evaluation budget versus actual Pareto recovery" width="420"> |
| **spmv-ellpack** | <img src="reports/figures/05_dse_pareto/per_kernel/spmv-ellpack_budget_vs_pareto_recovery.png" alt="spmv-ellpack evaluation budget versus actual Pareto recovery" width="420"> | **stencil** | <img src="reports/figures/05_dse_pareto/per_kernel/stencil_budget_vs_pareto_recovery.png" alt="stencil evaluation budget versus actual Pareto recovery" width="420"> |
| **stencil-3d** | <img src="reports/figures/05_dse_pareto/per_kernel/stencil-3d_budget_vs_pareto_recovery.png" alt="stencil-3d evaluation budget versus actual Pareto recovery" width="420"> | **symm** | <img src="reports/figures/05_dse_pareto/per_kernel/symm_budget_vs_pareto_recovery.png" alt="symm evaluation budget versus actual Pareto recovery" width="420"> |
| **symm-opt** | <img src="reports/figures/05_dse_pareto/per_kernel/symm-opt_budget_vs_pareto_recovery.png" alt="symm-opt evaluation budget versus actual Pareto recovery" width="420"> | **symm-opt-medium** | <img src="reports/figures/05_dse_pareto/per_kernel/symm-opt-medium_budget_vs_pareto_recovery.png" alt="symm-opt-medium evaluation budget versus actual Pareto recovery" width="420"> |
| **syr2k** | <img src="reports/figures/05_dse_pareto/per_kernel/syr2k_budget_vs_pareto_recovery.png" alt="syr2k evaluation budget versus actual Pareto recovery" width="420"> | **syrk** | <img src="reports/figures/05_dse_pareto/per_kernel/syrk_budget_vs_pareto_recovery.png" alt="syrk evaluation budget versus actual Pareto recovery" width="420"> |
| **trmm** | <img src="reports/figures/05_dse_pareto/per_kernel/trmm_budget_vs_pareto_recovery.png" alt="trmm evaluation budget versus actual Pareto recovery" width="420"> | **trmm-opt** | <img src="reports/figures/05_dse_pareto/per_kernel/trmm-opt_budget_vs_pareto_recovery.png" alt="trmm-opt evaluation budget versus actual Pareto recovery" width="420"> |

</details>

## Appendix E — Experiment Configuration and Traceability

### E.1 Splits, Tuning, and Serialization

| Component | Actual configuration |
|---|---|
| Global seed | `2026`, defined only in `configs/project.yaml` |
| Random outer split | `train_test_split`, test size `0.2`, 10,739/2,685 rows |
| Kernel-aware outer split | `GroupShuffleSplit(kernel)`, test size `0.2`, 33/9 kernels |
| Random tuning CV | Shuffled 3-fold `KFold` |
| Kernel-aware tuning CV | 3-fold `GroupKFold(kernel)` |
| Tuning objective | Negative MAE, minimized through Optuna TPE |
| Ridge search | 15 trials; `alpha` log-uniform from `0.001` to `1000` |
| Random Forest search | 20 trials over trees, depth, split/leaf size, and feature fraction |
| XGBoost search | 20 trials over trees, learning rate, depth, child weight, row sampling, and column sampling |
| Model serialization | `skops` except XGBoost, which uses `cloudpickle` |

### E.2 Selected Hyperparameters

| Task / protocol | Model | Selected parameters |
|---|---|---|
| Latency / random rows | Ridge | `alpha=940.209289` |
| Latency / random rows | Random Forest | `n_estimators=350`, `max_depth=32`, `min_samples_split=4`, `min_samples_leaf=1`, `max_features=0.5` |
| Latency / random rows | XGBoost | `n_estimators=300`, `learning_rate=0.0290334`, `max_depth=9`, `min_child_weight=2`, `subsample=1.0`, `colsample_bytree=0.9` |
| Latency / unseen kernels | Ridge | `alpha=940.209289` |
| Latency / unseen kernels | Random Forest | `n_estimators=200`, `max_depth=8`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=1.0` |
| Latency / unseen kernels | XGBoost | `n_estimators=150`, `learning_rate=0.0201263`, `max_depth=8`, `min_child_weight=1`, `subsample=0.9`, `colsample_bytree=1.0` |
| LUT / random rows | Random Forest | `n_estimators=300`, `max_depth=28`, `min_samples_split=3`, `min_samples_leaf=3`, `max_features=1.0` |

### E.3 Evidence Map

| Claim family | Canonical project evidence |
|---|---|
| Raw schema, file counts, validity, and flattened shape | [`01_schema_inspection.ipynb`](notebooks/01_schema_inspection.ipynb), `data/interim/hlsyn_design_points.parquet` |
| Regression cohort, target distribution, kernel statistics, LUT selection | [`02_eda.ipynb`](notebooks/02_eda.ipynb), `data/processed/hlsyn_regression.parquet` |
| Random-row models, metrics, and plots | [`03_baseline_models.ipynb`](notebooks/03_baseline_models.ipynb), MLflow experiment `hlsyn_random_row_latency` |
| Unseen-kernel split, metrics, and plots | [`04_kernel_aware_evaluation.ipynb`](notebooks/04_kernel_aware_evaluation.ipynb), MLflow experiment `hlsyn_kernel_aware_latency` |
| LUT surrogate, candidate alignment, Pareto and budget results | [`05_dse_pareto.ipynb`](notebooks/05_dse_pareto.ipynb), MLflow experiment `hlsyn_random_row_lut` |
| Paths, targets, seed, experiment names, and serialization | [`configs/project.yaml`](configs/project.yaml) |
| Model defaults and search spaces | [`configs/models/`](configs/models/) |
| Split definitions | [`configs/splits/`](configs/splits/) |

## References

1. Yunsheng Bai, Atefeh Sohrabizadeh, Zongyue Qin, Ziniu Hu, Yizhou Sun, and Jason Cong. [“Towards a Comprehensive Benchmark for High-Level Synthesis Targeted to FPGAs.”](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8dfc3a2720a4112243a285b98e0d4415-Abstract-Datasets_and_Benchmarks.html) *NeurIPS 2023 Datasets and Benchmarks Track*.
