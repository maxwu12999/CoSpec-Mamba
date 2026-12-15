# CoSpec-Mamba: Dual-scale neighborhood fusion with a globally shared gate for hyperspectral image classification

CoSpec-Mamba predicts the class of the center pixel in a full-band 15 × 15
hyperspectral patch. A spectral operator encodes each pixel using 64 triangular
basis functions. Two depthwise convolutions sample a dense 3 × 3 neighborhood
and nine points across a 7 × 7 neighborhood. A single learned scalar mixes the
two responses before four directional Mamba scans.

Each scene and seed has its own trained model. Within a model, the same gate
is shared across all patches, spatial positions and feature channels. With
$N$ and $W$ denoting the two activated responses, the residual update is

$$
Y = X + P\bigl(\alpha N + (1-\alpha)W\bigr), \qquad \alpha = \sigma(g).
$$

The gate starts at 0.5. The zero-initialized projection $P$ makes the initial
residual zero, so all five configurations start with the same classifier output
for a given seed in evaluation mode.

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
print(model.operator.adapter.logit.sigmoid().item())  # 0.5 at initialization
```

## Model comparisons

| Argument for `--arm` | Neighborhood rule | Additional parameters over K1 |
| --- | --- | ---: |
| `shared` (default) | One learned scalar per trained model | 5,377 |
| `K1` | Spectral encoder, scan backbone and one prototype per class, without the neighborhood residual | 0 |
| `equal` | Fixed weights of 0.5 on both branches | 5,376 |
| `window` | Spatially average selector logits, then apply softmax once per patch | 5,450 |
| `adaptive` | Apply softmax separately at every position | 5,450 |

## Train and evaluate

Supply an unnormalized scene cube. The [full-band protocol](docs/FULLBAND.md)
lists the scene shapes, input formats, split names, seed schedule and commands
for aggregating predictions. The split checks only need the files in this repository.

```bash
python -m cospec.train --cube /path/to/salinas.mat --split Salinas \
  --arm shared --seed 1 --out outputs/Salinas/shared/seed_1
```

This command trains for 100 epochs and evaluates the final checkpoint. It
creates a new directory containing `final.pt`, `result.json` and
`test_pixels.npz`. The JSON includes the learned near weight, OA, AA, macro-F1,
class counts and confusion matrix. The prediction file preserves each test
center and its reference and predicted classes.

Seven random within-scene splits and eight buffered spatial splits across six
scenes are available. Their results are summarized separately. The spatial
protocol keeps training and test centers at least 15 pixels apart in Chebyshev
distance. The [protocol guide](docs/FULLBAND.md) also shows how to compare
gate replacements at a fixed adaptive checkpoint.

## Earlier experiments and license

The [masked-band archive](docs/LEGACY.md) documents the original
`cospec.build_model` API, frozen experiment queues, external model restoration
and historical tables under `results/`. Those tables belong to the earlier
masked-band study. The full-band entry point is `cospec.build_fullband`.

Original code is released under the [MIT License](LICENSE). See
[third-party acknowledgments](THIRD_PARTY.md) for dependencies and source
attribution. Obtain raw scenes from their providers. Trained weights and
individual experimental predictions are excluded from this code release.
