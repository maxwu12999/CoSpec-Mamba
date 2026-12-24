# Full-band training and evaluation

Run commands from the [repository root](../README.md). Each training invocation
runs one model on one split with one training seed. Both protocols use
`adaptive` as the main model. It assigns a pair of branch weights to each
position before scanning. Use `K1`, `equal`, `shared` or `window` for the
[ablations](../README.md#main-model-and-ablations).

## Input cubes and split names

| Scene | Raw cube, height × width × bands | Random split | Buffered splits |
| --- | --- | --- | --- |
| Salinas | 512 × 217 × 204 | Salinas_R | Salinas |
| HanChuan | 1217 × 303 × 274 | HanChuan_R | HanChuan, HanChuan_B |
| HongHu | 940 × 475 × 270 | HongHu_R | HongHu |
| LongKou | 550 × 400 × 270 | LongKou_R | LongKou, LongKou_B |
| Houston | 349 × 1905 × 144 | Houston_R | Houston |
| PaviaU | 610 × 340 × 103 | PaviaU_R | PaviaU |
| IndianPines | 145 × 145 × 200 | IndianPines_R | — |

Pass `--cube` a NumPy HWC array (`.npy`), a MATLAB file containing a single
array of the indicated shape readable by SciPy, or an ENVI header (`.hdr`).
For ENVI, keep the binary beside its header with the same stem and either
no extension or a `.dat`, `.img` or `.raw` extension. Preserve the original
pixel and band order. The loader converts to float32 and verifies the full
pixel array against [the catalog](../cospec/splits.json) before normalization.
A cube normalized for another split will fail this check.

The [reference archive](../data/reference/README.md) provides the labeled
center maps and spectral coordinates. The three WHU-Hi scenes use the archived
wavelengths. The other four use relative band coordinates. The command
`python -m cospec.splits` rebuilds all 15 split pairs and checks the
SHA-256 digests of both label maps and the spectral coordinates.

### Random within-scene protocol

Each `_R` split uses the archived, stratified training and test centers.
Training seeds 1, 2 and 3 reuse these same centers. Nearby training and test
windows can share pixels. These runs measure variation across training seeds
within one split per scene.

### Buffered spatial protocol

1. Combine the disjoint center maps into a scene label map and tile it in
   40 × 40 blocks from the upper left. Keep partial blocks at image edges.
2. Start a NumPy generator with seed 1213 for each scene. Draw a quarter of
   the labeled blocks, rounded to the nearest integer, without replacement.
   Salinas excludes the 14 earlier pilot test blocks from its candidate pool.
   Each `_B` draw continues the scene's generator and excludes its first test
   blocks. The sample size uses the original number of labeled blocks.
3. Hold out all labeled centers inside the drawn blocks. Exclude training
   centers within 14 pixels of the **whole held-out area** in Chebyshev
   distance. Accept the first proposal with at least 30 test centers and
   100 eligible training centers in every class.
4. With a separate generator seeded at 1, draw 100 eligible training centers
   per class. Leave the remaining eligible centers unused.

The two folds for HanChuan and LongKou have distinct test blocks. They share
a scene and can reuse training centers. Each scene carries the same final
weight regardless of its number of folds.

## Training recipe

The loader estimates one global mean and population standard deviation from
training-center spectra only. It reflects patches at scene edges and applies
one random multiple of 90° per training patch. The two stochastic forward
passes for a sample use the same rotated patch with all bands present.
The default classifier uses a 64-dimensional embedding, four snake scans
(horizontal, reversed horizontal, vertical, reversed vertical) and a readout
combining the center token with a learned weighted sum of all tokens.
After each scan, the inverse permutation restores the two-dimensional token
order for the next path.

Use Adam at 0.001 with zero weight decay for 100 epochs, effective batch size
32 and microbatch size 8. Clip the gradient norm at 15. Starting at epoch 6,
add the single-prototype attraction and hard-negative margin loss with weight
0.1 and margin 0.2. Prototypes enter the training loss only. The final epoch
determines the reported predictions.

The seed controls backbone and dropout initialization. Separate streams
control rotations (`seed + 11`), shuffling (`seed + 22`), prototypes
(`seed + 8241`) and neighborhood parameters (`seed + 11143`). The model
builder seeds PyTorch, so construct the selected arm just before training it.

## Scan implementation by experiment

The `--arm` option selects the fusion rule. The `--backend` option selects
the scan implementation. The original random experiment and its rerun use
the same adaptive model and different scan implementations.

| Experiment | Protocol | Backend | Configurations | Jobs per configuration |
| --- | --- | --- | --- | ---: |
| Original random comparison | `random` | `cuda` (mamba-ssm 2.2.4) | `adaptive`, `K1` | 21 |
| Random rerun | `random` | `tensor` | `adaptive`, `shared` | 21 |
| Buffered spatial comparison | `spatial` | `tensor` | `adaptive`, `K1`, `equal`, `shared`, `window` | 24 |

Use the two `tensor` runs for comparisons on test centers common to both
protocols. A random run with the default backend follows the rerun protocol.

The default `tensor` backend uses an FP32 parallel prefix scan. The
`reference` backend runs the recurrence sequentially. The optional `cuda`
backend requires a CUDA device and a compatible `mamba_ssm` extension
installed separately. Selecting `--device cuda` alone runs the default
PyTorch scan on the GPU.
The portable trainer omits machine-specific job scheduling and CUDA graph
capture. Reduction order, hardware and software versions can change training
trajectories. Use the same environment and backend within paired comparisons.

## Run three seeds and summarize

For a complete run, place the requested scene cubes under a local directory.
The example assumes files named `Salinas.npy`, `HanChuan.npy`, and so on.
The example runs 24 spatial jobs sequentially. To run a different experiment,
set `protocol`, `backend` and `arm` from one row of the table above. On a
CUDA-capable machine the trainer selects the GPU automatically.

```bash
set -e
images=/path/to/raw_cubes
protocol=spatial
backend=tensor
arm=adaptive
root="outputs/${protocol}_${backend}"
if [ "$protocol" = spatial ]; then
  splits="Salinas HanChuan HanChuan_B HongHu LongKou LongKou_B PaviaU Houston"
else
  splits="Salinas_R HanChuan_R HongHu_R LongKou_R PaviaU_R Houston_R IndianPines_R"
fi
for split in $splits; do
  scene=${split%%_*}
  for seed in 1 2 3; do
    python -m cospec.train --cube "$images/$scene.npy" --split "$split" \
      --arm "$arm" --backend "$backend" --seed "$seed" \
      --out "$root/$split/$arm/seed_$seed"
  done
done
python -m cospec.report --root "$root" --protocol "$protocol" --arm "$arm"
```

Each job requires a fresh output directory. The report reads the saved
predictions, checks 1-based row/column coordinates and labels against the
reconstructed split, and recomputes OA, per-class mean recall (AA) and
macro-F1 in percent. It requires all three seeds for every split, exactly
100 epochs and one scan backend per summary. It averages seeds within splits,
then folds within scenes, then scenes within each protocol. For the example
above, the report writes `outputs/spatial_tensor/spatial_adaptive.csv` with
individual scores and `outputs/spatial_tensor/spatial_adaptive.json` with
scene and overall means.

For existing runs, pass the directory containing the split folders to
`--root`. Use `--arm shared` for previous global-gate results and checkpoints.
The `job` field in `result.json` records the split, arm and seed.

## Gate interventions

Replay the final weights from the [single-run example](../README.md#train-and-evaluate)
on the same centers. Keep the original split, arm, backend and seed.

```bash
python -m cospec.train --cube /path/to/salinas.mat --split Salinas \
  --arm adaptive --seed 1 --checkpoint outputs/example/Salinas/adaptive/seed_1/final.pt \
  --interventions --out outputs/replay/Salinas/seed_1
```

The replay holds the model fixed. It averages the two weights after softmax
(`mean_alpha`), averages the selector logits before softmax (`mean_logits`),
or fixes the near weight at 0.5, the unaugmented training-set mean, 1 or 0
(`half`, `train_mean`, `near`, `wide`). The JSON records prediction changes,
corrections, new errors and the OA difference in percentage points for each
replacement relative to native inference. A separately trained `window` model
uses the mean-logit rule throughout optimization. Report its training
comparison separately from the fixed-checkpoint intervention.
