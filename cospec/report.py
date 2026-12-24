"""Recompute a complete three-seed summary from saved center predictions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .fullband import ARMS, DEFAULT_ARM
from .splits import SPLITS, load_split
from .train import metrics

SCORES = ("OA", "AA", "Macro_F1")


def score_pixels(test, pixels, key="predicted_class"):
    y = test[test > 0]
    if (not np.array_equal(pixels["coords_1based"], np.argwhere(test > 0) + 1)
            or not np.array_equal(pixels["true_class"], y)):
        raise ValueError("center coordinates or reference labels differ from the split")
    scores = metrics(y, pixels[key], int(test.max()))
    return {name: scores[name] for name in SCORES}


def selected(protocol):
    return [s for s in SPLITS if s.endswith("_R") == (protocol == "random")]


def aggregate(rows, protocol):
    """Give each seed equal weight in a split and each split equal weight in a scene."""
    splits = selected(protocol)
    expected = {(s, seed) for s in splits for seed in (1, 2, 3)}
    index = {(r["split"], r["seed"]): [r[k] for k in SCORES] for r in rows}
    if len(rows) != len(index) or set(index) != expected:
        raise ValueError("expected exactly one result for each split and seed 1, 2, 3")
    by_split = {s: np.mean([index[s, k] for k in (1, 2, 3)], axis=0) for s in splits}
    scenes = sorted({s.split("_")[0] for s in splits})
    by_scene = {scene: np.mean([v for s, v in by_split.items() if s.split("_")[0] == scene],
                               axis=0) for scene in scenes}
    mean = np.mean(list(by_scene.values()), axis=0)
    return {name: dict(zip(SCORES, map(float, values)))
            for name, values in {**by_scene, "scene_mean": mean}.items()}


def summarize(root, protocol, arm):
    rows = []
    backends = set()
    for split in selected(protocol):
        _, test, _ = load_split(split)
        for seed in (1, 2, 3):
            folder = root / split / arm / f"seed_{seed}"
            result = json.loads((folder / "result.json").read_text())
            if result["job"] != [split, arm, seed] or result["completed_epochs"] != 100:
                raise ValueError(f"wrong job or epoch count in {folder}")
            backends.add(result["backend"])
            if len(backends) > 1:
                raise ValueError(f"mixed scan backends in {root}: {sorted(backends)}")
            with np.load(folder / "test_pixels.npz", allow_pickle=False) as pixels:
                scores = score_pixels(test, pixels)
            if any(abs(scores[key] - result[key]) > 1e-7 for key in SCORES):
                raise ValueError(f"scores differ from saved predictions in {folder}")
            rows.append(dict(split=split, arm=arm, seed=seed, **scores))
    return rows, aggregate(rows, protocol)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol", choices=["random", "spatial"], required=True)
    parser.add_argument("--arm", choices=ARMS, default=DEFAULT_ARM,
                        help="neighborhood fusion rule (default: %(default)s)")
    args = parser.parse_args(argv)
    rows, summary = summarize(args.root, args.protocol, args.arm)
    stem = args.root / f"{args.protocol}_{args.arm}"
    with stem.with_suffix(".csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    report = json.dumps(summary, indent=2, allow_nan=False)
    stem.with_suffix(".json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
