"""Train or evaluate a single full-band CoSpec-Mamba experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .fullband import ARMS, BACKENDS, DEFAULT_ARM, build_fullband, prototype_loss
from .splits import SPLITS, CATALOG, load_cube, load_split, normalize


class Patches:
    """Row-major centers with reflection at the scene edge and optional rotations."""

    def __init__(self, cube, labels, rotation_seed=None):
        self.cube = cube
        self.coords = np.argwhere(labels > 0)
        self.labels = labels[tuple(self.coords.T)].astype(np.int64) - 1
        self.rows, self.cols = (self.windows(n) for n in labels.shape)
        self.rng = None if rotation_seed is None else np.random.default_rng(rotation_seed)

    @staticmethod
    def windows(n):
        offsets = np.arange(-7, 8)
        wrapped = (np.arange(n)[:, None] + offsets) % (2 * (n - 1))
        return np.where(wrapped < n, wrapped, 2 * (n - 1) - wrapped)

    def batch(self, ids, device):
        rows, cols = self.coords[ids].T
        x = self.cube[self.rows[rows, :, None], self.cols[cols, None, :]]
        if self.rng is not None:
            for i in range(len(x)):
                x[i] = np.rot90(x[i], int(self.rng.integers(4)), axes=(0, 1))
        x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
        return torch.from_numpy(x).to(device), torch.from_numpy(self.labels[ids]).to(device)


def train_epoch(net, train, optimizer, shuffle, epoch, device):
    net.train()
    order = torch.randperm(len(train.labels), generator=shuffle).numpy()
    ce_total = torch.zeros((), device=device, dtype=torch.float64)
    for start in range(0, len(order), 32):
        x, y = train.batch(order[start:start + 32], device)
        optimizer.zero_grad(set_to_none=True)
        for i in range(0, len(y), 8):
            targets = y[i:i + 8]
            # The two stochastic passes use the SAME rotated full-band patch.
            for _ in range(2):
                out = net(x[i:i + 8])
                ce = F.cross_entropy(out["logits"], targets, reduction="sum")
                loss = ce
                if epoch > 5:
                    loss = loss + 0.1 * prototype_loss(out["embedding"], targets, net.prototypes)
                (loss / (2 * len(y))).backward()
                ce_total += ce.detach()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 15.0, error_if_nonfinite=True)
        optimizer.step()
    return ce_total.item() / (2 * len(order))


def metrics(truth, pred, classes):
    """Percent scores from 1-based labels, with rows denoting reference classes."""
    if (truth.ndim != 1 or truth.shape != pred.shape or not truth.size
            or not all(np.issubdtype(x.dtype, np.integer) and x.min() >= 1
                       and x.max() <= classes for x in (truth, pred))):
        raise ValueError("invalid class IDs or prediction shape")
    index = (truth.astype(np.int64) - 1) * classes + pred.astype(np.int64) - 1
    cm = np.bincount(index, minlength=classes**2).reshape(classes, classes)
    actual, predicted, hits = cm.sum(1), cm.sum(0), cm.diagonal()
    if not actual.all():
        raise ValueError("test set must cover all classes")
    return dict(OA=float(100 * hits.sum() / len(truth)),
                AA=float(100 * (hits / actual).mean()),
                Macro_F1=float(100 * (2 * hits / (actual + predicted)).mean()),
                confusion_matrix=cm.tolist())


@torch.inference_mode()
def training_alpha(net, train, device):
    """Mean near weight from all unrotated training patches at the final checkpoint."""
    net.eval()
    if train.rng is not None:
        raise ValueError("disable augmentation for gate calibration")
    totals = []

    def collect(module, args, logits):
        totals.append(logits.softmax(1)[:, 0].double().sum().item())

    hook = net.operator.adapter.select.register_forward_hook(collect)
    try:
        for i in range(0, len(train.labels), 32):
            x, _ = train.batch(slice(i, i + 32), device)
            net(x)
    finally:
        hook.remove()
    return sum(totals) / (len(train.labels) * 225)


@torch.inference_mode()
def evaluate(net, test, device, train_mean=None):
    """Keep native and intervention predictions aligned to the same centers."""
    net.eval()
    modes = {"native": None}
    if train_mean is not None:
        modes.update(mean_alpha="mean_alpha", mean_logits="mean_logits", half=0.5,
                     train_mean=train_mean, near=1.0, wide=0.0)
    predictions = {name: [] for name in modes}
    for i in range(0, len(test.labels), 32):
        x, _ = test.batch(slice(i, i + 32), device)
        for name, override in modes.items():
            logits = net(x, override=override)["logits"]
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"non-finite logits for {name} at center {i}")
            predictions[name].append(logits.argmax(1).cpu().numpy() + 1)
    truth = test.labels + 1
    pred = {key: np.concatenate(values) for key, values in predictions.items()}
    native = pred.pop("native")
    classes = len(net.prototypes)
    results = metrics(truth, native, classes)
    hit = native == truth
    if pred:
        results["train_mean"] = train_mean
        results["interventions"] = {}
        for key, values in pred.items():
            correct = values == truth
            scores = metrics(truth, values, classes)
            scores.update(delta_OA_pp=scores["OA"] - results["OA"],
                          changed=int((values != native).sum()),
                          corrected=int((~hit & correct).sum()), spoiled=int((hit & ~correct).sum()))
            results["interventions"][key] = scores
    pixels = dict(coords_1based=test.coords + 1, true_class=truth, predicted_class=native, **pred)
    return results, pixels


def run(args):
    if args.interventions and args.arm != "adaptive":
        raise ValueError("--interventions requires --arm adaptive")
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")
    device = torch.device(args.device)
    if args.backend == "cuda" and device.type != "cuda":
        raise ValueError("the extension backend requires --device cuda")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    tr, te, wave = load_split(args.split)
    cube, mean, scale = normalize(load_cube(args.cube, args.split), tr)
    net = build_fullband(wave, int(tr.max()), arm=args.arm, seed=args.seed,
                         backend=args.backend).to(device)
    job = [args.split, args.arm, args.seed]
    identity = dict(job=job, hashes=CATALOG["splits"][args.split], mean=mean, scale=scale)
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("checkpoint and data, split, arm or seed do not match")
        net.load_state_dict(saved["model"])
        history = saved["history"]
    args.out.mkdir(parents=True, exist_ok=False)
    if not args.checkpoint:
        train = Patches(cube, tr, args.seed + 11)
        shuffle = torch.Generator().manual_seed(args.seed + 22)
        optimizer = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0.0)
        history = []
        for epoch in range(1, args.epochs + 1):
            ce = train_epoch(net, train, optimizer, shuffle, epoch, device)
            print(f"{args.split}/{args.arm}/s{args.seed} {epoch}/{args.epochs}  CE {ce:.6f}",
                  flush=True)
            history.append(dict(epoch=epoch, full_ce=ce))
        torch.save(dict(identity=identity, model=net.state_dict(), history=history),
                   args.out / "final.pt")
    alpha = training_alpha(net, Patches(cube, tr), device) if args.interventions else None
    results, pixels = evaluate(net, Patches(cube, te), device, alpha)
    if args.arm == "shared":
        results["alpha_near"] = net.operator.adapter.logit.detach().sigmoid().item()
    results.update(**identity, history=history, completed_epochs=len(history),
                   backend=args.backend, torch_version=str(torch.__version__),
                   device=str(device), parameters=sum(p.numel() for p in net.parameters()),
                   train_support=np.bincount(tr.ravel())[1:].tolist(),
                   test_support=np.bincount(te.ravel())[1:].tolist())
    np.savez_compressed(args.out / "test_pixels.npz", **pixels)
    (args.out / "result.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print("  ".join(f"{key} {results[key]:.3f}%" for key in ("OA", "AA", "Macro_F1")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--out", type=Path, required=True, help="a new run directory")
    parser.add_argument("--arm", choices=ARMS, default=DEFAULT_ARM,
                        help="neighborhood fusion rule (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--backend", choices=BACKENDS, default="tensor")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint", type=Path, help="evaluate a saved final.pt without training")
    parser.add_argument("--interventions", action="store_true",
                        help="evaluate six gate replacements at one adaptive checkpoint")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
