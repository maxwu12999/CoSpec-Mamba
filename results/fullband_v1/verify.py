"""Check the archived full-band runs and print scene-weighted means on CPU."""
import csv
from collections import defaultdict
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent


def require(condition, label):
    if not condition:
        raise ValueError(f"Record mismatch: {label}")


def arrays(archive, name):
    with np.load(BytesIO(archive.read(name)), allow_pickle=False) as data:
        return dict(data)


def scores(matrix):
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    hits = matrix.diagonal()
    return 100 * np.array([hits.sum() / support.sum(), np.mean(hits / support),
                           np.mean(2 * hits / (support + predicted))])


def verify(archive):
    for line in archive.read("checksums.txt").decode().splitlines():
        digest, name = line.split("  ", 1)
        require(sha256(archive.read(name)).hexdigest() == digest, name)
    table = archive.read("tables/all_by_seed.csv").decode("utf-8-sig")
    require(table.splitlines() == (ROOT / "all_by_seed.csv").read_text(
        encoding="utf-8-sig").splitlines(), "public CSV")
    matrices = json.loads(archive.read("confusion_matrices.json"))
    by_split = defaultdict(dict)
    for row in csv.DictReader(StringIO(table)):
        split = row["split"]
        key = "/".join([split, row["arm"], row["seed"]])
        require(key not in by_split[split], key)
        by_split[split][key] = row

    epochs = defaultdict(list)
    for row in csv.DictReader(StringIO(archive.read("training_history.csv").decode())):
        key = "/".join([row["split"], row["arm"], row["seed"]])
        epochs[key].append(int(row["epoch"]))
    for key, numbers in epochs.items():
        require(key in matrices and numbers == list(range(1, 101)), key)

    totals = defaultdict(lambda: defaultdict(list))
    pixel_runs = 0
    checked = set()
    for split, runs in by_split.items():
        data = arrays(archive, f"predictions/{split}.npz")
        extra = f"mamtrans/{split}.npz"
        if extra in archive.namelist():
            data.update(arrays(archive, extra))
        masks = arrays(archive, f"masks/{split}.npz")
        test = masks["te"]
        truth = data["true_class"].astype(np.int64)
        require(np.array_equal(np.argwhere(test > 0) + 1, data["coords_1based"]), split)
        require(np.array_equal(test[test > 0], truth), split)
        require(not np.any((masks["tr"] > 0) & (test > 0)), split)
        k = int(truth.max())
        for key, row in runs.items():
            require(int(row["test"]) == truth.size, key)
            field = row["arm"] + "_" + row["seed"]
            if key not in matrices:
                require(field not in data and row["source"] == "historical_external", key)
                continue
            matrix = np.asarray(matrices[key], dtype=np.int64)
            require(np.array_equal(matrix.sum(1), np.bincount(truth)[1:]), key)
            if field in data:
                pred = data[field].astype(np.int64)
                require(pred.shape == truth.shape and pred.min() >= 1 and pred.max() <= k, key)
                cells = (truth - 1) * k + pred - 1
                counts = np.bincount(cells, minlength=k * k).reshape(k, k)
                require(np.array_equal(counts, matrix), key)
                pixel_runs += 1
            values = scores(matrix)
            expected = [float(row[c]) for c in ("OA", "AA", "Macro_F1")]
            np.testing.assert_allclose(values, expected, rtol=0, atol=1e-7, err_msg=key)
            totals[row["protocol"], row["arm"]][row["dataset"]].append(values)
            checked.add(key)

    n = sum(map(len, by_split.values()))
    require(checked == set(matrices), "matrix coverage")
    require((n, pixel_runs, len(checked), len(epochs)) == (423, 244, 370, 366), "run counts")
    print(f"{n} runs: {pixel_runs} pixel predictions, {len(checked)-pixel_runs} matrix only, "
          f"{n-len(checked)} metrics only. Checked {len(epochs)} training histories.")
    for protocol, arm in [("random", "adaptive_3070"), ("random", "adaptive"),
                          ("spatial", "adaptive")]:
        scenes = totals[protocol, arm]
        require(len(scenes) == (7 if protocol == "random" else 6), (protocol, arm))
        # Three seeds per split, so averaging within each scene weights folds equally.
        means = [np.mean(values, axis=0) for values in scenes.values()]
        oa, aa, f1 = np.mean(means, axis=0)
        print(f"{protocol:8} {arm:14} OA {oa:.3f}%  AA {aa:.3f}%  Macro-F1 {f1:.3f}%")


if __name__ == "__main__":
    with ZipFile(ROOT / "fullband_records.zip") as archive:
        verify(archive)
