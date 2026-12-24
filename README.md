# CoSpec-Mamba: Spectral encoding and dual-scale neighborhood fusion for hyperspectral image classification

CoSpec-Mamba classifies the center pixel of a full-band 15 × 15 patch.
The default model (`adaptive`) learns how to combine two neighborhood
scales **at each position** before the first Mamba scan.

1. **Spectral encoding.** Fit each pixel spectrum with 64 triangular basis
   functions. Apply a bounded, learned correction to the coefficients and
   map them to a 64-channel feature grid.
2. **Dual-scale fusion.** Two depthwise convolutions sample nine points each.
   One covers a dense 3 × 3 neighborhood. The other uses dilation 3 to span
   a 7 × 7 neighborhood. A selector computes one pair of weights per position.
3. **Scanning and classification.** Four directional snake scans process the
   fused grid. The classifier combines the center token with a learned
   weighted sum of all 225 tokens.

For the near and wide responses $N$ and $W$, the selector takes the channel
mean and maximum of each response and applies a 3 × 3 convolution to the four
resulting maps. A softmax over the two scores at each position $p$ gives
weights shared across the 64 channels at that position.

$$
(\alpha_p, \beta_p) = \mathrm{softmax}(S_p), \qquad
Y_p = X_p + P(\alpha_p N_p + \beta_p W_p).
$$

The 1 × 1 projection $P$ starts at zero. With the same seed and input,
all five configurations therefore give identical initial logits in evaluation
mode, even when the weights vary across positions.

## Quick start

Use Python 3.10–3.12. The default PyTorch scan runs on CPU or CUDA without a
custom extension. From the repository root, install the dependencies and run
the checks.

```bash
git clone https://github.com/maxwu12999/CoSpec-Mamba.git
cd CoSpec-Mamba
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m cospec.splits
```

The following example uses synthetic inputs and an untrained model.

```python
import numpy as np
import torch
from cospec import build_fullband

wave = np.linspace(400, 1000, 32, dtype=np.float32)
model = build_fullband(wave, num_classes=3, seed=1).eval()
with torch.inference_mode():
    outputs = model(torch.randn(2, 32, 15, 15))
print(outputs["logits"].shape)  # torch.Size([2, 3])
print(model.arm)  # adaptive
```

## Main model and ablations

`build_fullband`, `cospec.train` and `cospec.report` all default to
`adaptive`. The four other configurations are ablations.

| Argument for `--arm` | Neighborhood rule | Additional parameters over K1 |
| --- | --- | ---: |
| `adaptive` (default) | Learn a near/wide weight pair at every position | 5,450 |
| `K1` | Spectral encoder, scan backbone and one prototype per class, without the neighborhood residual | 0 |
| `equal` | Fixed weights of 0.5 on both branches | 5,376 |
| `shared` | One learned scalar per trained model | 5,377 |
| `window` | Spatially average selector logits, then apply softmax once per patch | 5,450 |

**Earlier checkpoints.** For a run trained with the previous global gate,
pass `arm="shared"` to the builder or `--arm shared` to training, checkpoint
evaluation and reporting. Keep the original split, seed and backend.

## Train and evaluate

Supply an unnormalized scene cube. The [full-band protocol](docs/FULLBAND.md)
lists the scene shapes, input formats, split names, seed schedule and commands
for aggregating predictions. The split checks only need the files in this repository.

```bash
python -m cospec.train --cube /path/to/salinas.mat --split Salinas \
  --arm adaptive --seed 1 --out outputs/example/Salinas/adaptive/seed_1
```

This command trains for 100 epochs and evaluates the final checkpoint. It
creates a new directory containing `final.pt`, `result.json` and
`test_pixels.npz`. The JSON records the configuration, OA, AA, macro-F1,
class counts and confusion matrix. Only `shared` has a single learned
`alpha_near`. The prediction file preserves each test center and its
reference and predicted classes.

The example uses the buffered Salinas split. The [protocol guide](docs/FULLBAND.md)
covers seven random splits across seven scenes and eight buffered spatial
splits across six scenes. It separates the original random runs using the
CUDA extension from the parallel-scan reruns and shows how to test alternative
fusion rules at a fixed adaptive checkpoint.

## Full-band experiment records

[Browse the 423 per-run scores](results/fullband_v1/all_by_seed.csv) or
[download the experiment archive](results/fullband_v1/fullband_records.zip).
It includes test-center predictions for 244 runs, confusion matrices for
370 runs in total and 366 training histories. The [data guide](results/fullband_v1/README.md)
explains coverage and the difference between the original random comparison
and the parallel-scan rerun.

To verify the archive and recompute the three adaptive summaries on CPU, run

```bash
python results/fullband_v1/verify.py
```

## Earlier experiments and license

The [masked-band archive](docs/LEGACY.md) documents the original
`cospec.build_model` API, frozen experiment queues, external model restoration
and historical masked-band tables. The full-band entry point is
`cospec.build_fullband`.

Original code is released under the [MIT License](LICENSE). See
[third-party acknowledgments](THIRD_PARTY.md) for dependencies and source
attribution. Obtain raw scenes from their providers. Trained weights are
excluded from this release.
