"""Full-band CoSpec-Mamba and its four paired neighborhood controls."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# cospec.model registers the frozen suite used by both public entry points.
from omamba.structure_model import StructureMambaV2

DEFAULT_ARM = "adaptive"
ARMS = (DEFAULT_ARM, "K1", "equal", "shared", "window")
BACKENDS = ("tensor", "reference", "cuda")


def prototype_loss(embedding, labels, prototypes):
    """Summed attraction and hard-negative margin. Labels are zero-based."""
    x = F.normalize(embedding, dim=-1)
    refs = F.normalize(prototypes, dim=-1)
    distance = (1 - torch.einsum("bd,ckd->bck", x, refs)).clamp(0, 2).amin(-1)
    own = distance.gather(1, labels[:, None]).squeeze(1)
    mask = torch.arange(distance.shape[1], device=labels.device)[None] == labels[:, None]
    other = distance.masked_fill(mask, math.inf).amin(1)
    return (own + F.relu(0.2 + own - other)).sum()


class Neighborhood(nn.Module):
    """Mix dense and dilated responses before the four scan layers."""

    def __init__(self, width, arm):
        super().__init__()
        self.arm = arm
        self.near = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.wide = nn.Conv2d(width, width, 3, padding=3, dilation=3, groups=width)
        # Keep the original initialization order even for arms without a selector.
        selector = nn.Conv2d(4, 2, 3, padding=1)
        if arm in ("window", "adaptive"):
            self.select = selector
        elif arm == "shared":
            self.logit = nn.Parameter(torch.zeros(()))
        self.out = nn.Conv2d(width, width, 1, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, grid, override=None):
        near = F.gelu(self.near(grid))
        wide = F.gelu(self.wide(grid))
        if self.arm in ("equal", "shared"):
            alpha = self.logit.sigmoid() if self.arm == "shared" else 0.5
            fused = alpha * near + (1 - alpha) * wide
        else:
            desc = torch.cat((near.mean(1, True), near.amax(1, True),
                              wide.mean(1, True), wide.amax(1, True)), 1)
            scores = self.select(desc)
            if self.arm == "window" or override == "mean_logits":
                scores = scores.mean((-2, -1), keepdim=True)
            weights = scores.softmax(1)
            if override == "mean_alpha":
                weights = weights.mean((-2, -1), keepdim=True)
            if isinstance(override, (float, int)):
                fused = override * near + (1 - override) * wide
            else:
                fused = weights[:, :1] * near + weights[:, 1:] * wide
        return grid + self.out(fused)


class AdaptedOperator(nn.Module):
    def __init__(self, encoder, adapter, side):
        super().__init__()
        self.encoder, self.adapter, self.side = encoder, adapter, side

    def forward(self, spectra, observed, override=None):
        outputs = self.encoder(spectra, observed)
        grid = outputs["features"].transpose(1, 2).unflatten(2, (self.side, self.side))
        grid = self.adapter(grid.contiguous(), override)
        outputs["features"] = grid.flatten(2).transpose(1, 2).contiguous()
        return outputs


def _prefix(a, b):
    """Solve h[t] = a[t]*h[t-1] + b[t] with zero initial state along axis 2."""
    n = b.shape[2]
    if n == 1:
        return b
    end = n // 2 * 2
    right = a[:, :, 1:end:2]
    odd = _prefix(right * a[:, :, :end:2], b[:, :, 1:end:2] + right * b[:, :, :end:2])
    even = b[:, :, 2::2] + a[:, :, 2::2] * odd[:, :, :(n - 1) // 2]
    # A padding element makes the interleaving valid for even lengths too.
    paired = torch.stack((odd, torch.cat((even, b[:, :, :1]), 2)[:, :, :n // 2]), 3)
    return torch.cat((b[:, :, :1], paired.flatten(2, 3)[:, :, :n - 1]), 2)


def _tensor_block(block, tokens):
    """Full-band specialization of the archived block with a parallel FP32 scan."""
    m = block.mamba
    u, z = m.in_proj(block.norm(tokens)).transpose(1, 2).chunk(2, dim=1)
    u = F.silu(m.conv1d(u)[..., :tokens.shape[1]])
    dt, b, c = torch.split(m.x_proj(u.transpose(1, 2)), [m.rank, m.d_state, m.d_state], -1)
    delta = F.softplus(m.dt_proj(dt)).transpose(1, 2).contiguous().float()
    u = u.float()
    decay = (delta.unsqueeze(-1) * -m.A_log.float().exp()[None, :, None, :]).exp()
    write = (delta * u).unsqueeze(-1) * b.float()[:, None]
    states = _prefix(decay, write)
    y = ((states * c.float()[:, None]).sum(-1) + m.D.float()[None, :, None] * u) * F.silu(z.float())
    return tokens + block.dropout(m.out_proj(y.transpose(1, 2)))


class CoSpecMamba(StructureMambaV2):
    def __init__(self, wave, classes, arm, seed, backend):
        # The inherited scan-only encoder discards the masked-band ambiguity
        # estimator. Only the class count is used by the classifier.
        shape = (classes, len(wave))
        super().__init__(wave, np.zeros(shape, np.float32), np.ones(shape, np.float32),
                         variant="scan", initialization_seed=seed, patch_size=15,
                         dim=64, depth=4, basis_size=64,
                         backend="reference" if backend == "tensor" else backend)
        self.arm, self.scan_backend = arm, backend
        generator = torch.Generator().manual_seed(seed + 8241)
        bank = torch.randn(classes, 3, self.dim, generator=generator)
        self.prototypes = nn.Parameter(F.normalize(bank, dim=-1)[:, :1].clone())
        if arm != "K1":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed + 11143)
                self.operator = AdaptedOperator(self.operator, Neighborhood(self.dim, arm),
                                                self.patch_size)

    def forward(self, patch, observed=None, *, override=None):
        """Return center logits and embeddings. Gate overrides are for adaptive evaluation."""
        if patch.ndim != 4 or patch.shape[1:] != (self.channels, 15, 15):
            raise ValueError("expected [batch, bands, 15, 15]")
        if observed is None:
            observed = torch.ones(patch.shape[:2], device=patch.device, dtype=torch.bool)
        elif (observed.dtype != torch.bool or observed.shape != patch.shape[:2]
              or observed.device != patch.device or not observed.all()):
            raise ValueError("all bands must be present on the input device")
        if override is not None:
            if self.training or self.arm != "adaptive":
                raise ValueError("an override requires an adaptive model in eval mode")
            if not (isinstance(override, (int, float)) and 0 <= override <= 1
                    or override in ("mean_alpha", "mean_logits")):
                raise ValueError("use mean_alpha, mean_logits or a fixed near weight in [0, 1]")
        spectra = patch.flatten(2).transpose(1, 2)
        if self.arm == "K1":
            features = self.operator(spectra, observed)["features"]
        else:
            features = self.operator(spectra, observed, override)["features"]
        tokens = features + self.position_encoder(self.positions)[None]
        for i, block in enumerate(self.layers):
            sequence = tokens.index_select(1, self.scan_orders[i])
            if self.scan_backend == "tensor":
                scanned = _tensor_block(block, sequence)
            else:
                scanned = block(sequence, torch.ones_like(sequence[:, :, 0]), None)
            tokens = scanned.index_select(1, self.scan_inverse[i])
        center = tokens[:, tokens.shape[1] // 2]
        pooled = torch.einsum("s,bsd->bd", self.pool_logits.softmax(0), tokens)
        embedding = self.readout(torch.cat((center, pooled), -1))
        return {"logits": self.classifier(embedding), "embedding": embedding}


def build_fullband(wavelengths, num_classes, *, arm=DEFAULT_ARM, seed=1, backend="tensor"):
    """Build the 15x15 full-band model on CPU. Use .to(device) to move it.

    The default adaptive model fuses the two scales at each spatial position.
    Pass arm="shared" to load a checkpoint trained with the global scalar.
    Use increasing band coordinates and one model per scene. As in paired
    training, construction seeds PyTorch and leaves the same dropout stream
    for all arms built with a given seed.
    """
    wave = np.asarray(wavelengths, dtype=np.float32)
    if (wave.ndim != 1 or len(wave) < 2 or not np.isfinite(wave).all()
            or not (np.diff(wave) > 0).all()):
        raise ValueError("band coordinates must be finite and strictly increasing")
    if not isinstance(num_classes, (int, np.integer)) or num_classes < 2:
        raise ValueError("num_classes must be an integer >= 2")
    if arm not in ARMS or backend not in BACKENDS:
        raise ValueError(f"choose arm from {ARMS} and backend from {BACKENDS}")
    torch.manual_seed(seed)
    return CoSpecMamba(wave, int(num_classes), arm, seed, backend)
