# Data lifecycle

The intended source is the HLSyn dataset / Kaggle HLS competition dataset. Its schema is deliberately not assumed here and must be inspected from the real source files.

Data moves through these stages:

```text
raw -> interim -> processed
```

- `raw/`: untouched source data exactly as downloaded. Never edit these files in place.
- `interim/`: intermediate cleaned or transformed data.
- `processed/`: final model-ready datasets.

Real data files in all three directories are excluded from Git. Only each directory's `.gitkeep` placeholder is tracked.
