# Full-band experiment records

[Download the raw records](fullband_records.zip) · [Browse the 423 runs](all_by_seed.csv)

The CSV contains one row per split, model configuration and training seed.
The ZIP includes the same table with the original line endings, along with
test predictions, split masks, confusion counts and training histories.
It contains no raw hyperspectral cubes, checkpoints or machine logs.

## Verify the results

With NumPy installed, run this command from the repository root. The script
reads the ZIP directly, checks its internal file digests and compares the two
copies of the CSV. It validates prediction coordinates and labels against the
masks, checks confusion counts and recomputes OA, AA and macro-F1 where
counts are available. It runs on CPU without training.

```bash
python results/fullband_v1/verify.py
```

## Interpreting the adaptive runs

The two random experiments used the same fusion rule with different scan
implementations. Keep their records separate. All three rows below use
`--arm adaptive` in the [training code](../../docs/FULLBAND.md).

| Experiment | CSV protocol | CSV arm | Scan backend | Runs | OA (%) | AA (%) | Macro-F1 (%) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Original random comparison | random | adaptive_3070 | cuda | 21 | 96.741 | 97.419 | 95.729 |
| Random rerun | random | adaptive | tensor | 21 | 96.318 | 97.089 | 95.531 |
| Buffered spatial holdout | spatial | adaptive | tensor | 24 | 87.232 | 85.900 | 81.959 |

`adaptive_3070` is the historical identifier for the original random runs.
Use the two `tensor` groups to compare common test centers. Split names ending
in `_R` denote random splits. HanChuan and LongKou each have two spatial
folds. Average the three seeds per split, the folds per scene and then the
scenes with equal weight. `Salinas_P0` is a separate pilot kept outside the
423-run table and the spatial mean.

## Coverage

| Most detailed available test record | Random | Spatial | Total |
| --- | ---: | ---: | ---: |
| Predictions for individual test centers | 100 | 144 | 244 |
| Confusion counts without individual predictions | 126 | 0 | 126 |
| Per-run metrics only | 53 | 0 | 53 |
| Total | 279 | 144 | 423 |

The random experiments include 90 internal runs and 189 external runs.
The fixed equal-weight control has random results only for Salinas and
IndianPines. The spatial experiments include all five internal configurations
and A²S²K-ResNet on eight splits.

The 126 matrix-only records come from the 15 × 15 full-band evaluations
of HybridSN, A²S²K-ResNet, GSC-ViT, SQS-Former, ConvMamba and MiM-v2.
Ten MamTrans runs have individual predictions. Six of them used retraining
with double-precision normalization statistics after numerical failures.
The 53 metric-only rows cover 3DOC-SSAN, SS-Mamba and the remaining eleven
MamTrans runs. They retain the recorded scores and cannot be independently
rescored from this archive.

## Files inside the ZIP

- `tables/all_by_seed.csv` preserves the source identifiers and full precision.
  `test` is the test-center count. OA, AA, macro-F1 and kappa use a 0–100
  scale. Q and A are quantity and allocation disagreement in percent.
  Blank fields indicate unavailable measurements.
- `predictions/<split>.npz` contains one-based row and column indices
  (`coords_1based`), one-based `true_class` labels and predictions keyed by
  `<arm>_<seed>`. The arrays in `mamtrans/<split>.npz` use the same center
  order as the corresponding prediction file. Load with `allow_pickle=False`.
- `confusion_matrices.json` maps `split/arm/seed` to integer counts for
  370 runs. Rows are true classes and columns are predicted classes.
- `training_history.csv` contains 100 epochs each for 366 runs. It retains
  the available numeric loss and optimization fields. Empty cells denote
  fields absent from that training recipe. No missing epochs were imputed.
- `masks/` stores the training and test maps, with zero outside each set.
  The support CSV files give class counts and common-center counts.
- `initial/` holds 45 paired initialization checks. `interventions/` holds
  fixed-checkpoint predictions, gate statistics and sampled training dynamics.
  These diagnostics are separate from the independent training runs.
- `external_config.csv` describes the nine comparison models.
  `checksums.txt` lists SHA-256 digests for the 117 data files.
