"""Rebuild the seven random and eight buffered splits from the public label archive."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import maximum_filter

REFERENCE = Path(__file__).resolve().parents[1] / "data" / "reference"
CATALOG = json.loads(Path(__file__).with_name("splits.json").read_text(encoding="utf8"))
SPLITS = tuple(CATALOG["splits"])


def array_hash(array):
    data = np.ascontiguousarray(array)
    digest = sha256(str(data.shape).encode() + str(data.dtype).encode())
    digest.update(data.data)
    return digest.hexdigest()


def _archived(scene):
    hashes = json.loads((REFERENCE / "ARTIFACTS.json").read_text(encoding="utf8"))
    with ZipFile(REFERENCE / "paper_reference_artifacts.zip") as archive:
        for item in ("tr", "te", "wave"):
            key = f"{scene}/{item}.npy"
            raw = archive.read(key)
            if sha256(raw).hexdigest() != hashes[key]:
                raise ValueError(f"corrupt reference array {key}")
            yield np.load(BytesIO(raw), allow_pickle=False)


def _spatial(labels, second, pilot_blocks):
    """Draw whole blocks, buffer the entire held-out area, then sample training centers."""
    k = int(labels.max())
    rows, cols = np.ogrid[:labels.shape[0], :labels.shape[1]]
    blocks = rows // 40 * ((labels.shape[1] + 39) // 40) + cols // 40
    active = np.unique(blocks[labels > 0])
    count = round(0.25 * len(active))
    hist = np.bincount(((k + 1) * blocks + labels).ravel(),
                       minlength=(blocks.max() + 1) * (k + 1)).reshape(-1, k + 1)[:, 1:]
    rng = np.random.default_rng(1213)
    # Salinas excludes blocks selected for the earlier pilot from the test pool.
    pool = np.setdiff1d(active, pilot_blocks)
    for _ in range(2 if second else 1):
        for _ in range(10000):
            chosen = np.sort(rng.choice(pool, count, replace=False))
            if hist[chosen].sum(0).min() < 30:
                continue
            zone = np.isin(blocks, chosen)
            safe = ~maximum_filter(zone, size=29, mode="constant", cval=0)
            if np.bincount(labels[safe], minlength=k + 1)[1:].min() >= 100:
                break
        else:
            raise RuntimeError("no valid buffered split for this scene")
        pool = np.setdiff1d(pool, chosen)
    train = np.zeros_like(labels)
    sampler = np.random.default_rng(1)
    for label in range(1, k + 1):
        eligible = np.flatnonzero(safe & (labels == label))
        train.flat[sampler.choice(eligible, 100, replace=False)] = label
    return train, np.where(zone, labels, 0)


def load_split(key):
    """Return 1-based label maps (0 outside each set) and spectral coordinates."""
    if key not in SPLITS:
        raise ValueError(f"unknown split {key!r}")
    spec = CATALOG["splits"][key]
    train, test, wave = _archived(key.split("_")[0])
    train, test = train.astype(np.int64), test.astype(np.int64)
    if not key.endswith("_R"):
        scene = CATALOG["scenes"][key.split("_")[0]]
        train, test = _spatial(train + test, key.endswith("_B"), scene.get("pilot_blocks", []))
    if (array_hash(train) != spec["train"] or array_hash(test) != spec["test"]
            or array_hash(wave) != spec["wave"]):
        raise ValueError(f"{key} does not match the experimental split")
    return train, test, wave


def load_cube(path, key):
    """Read an raw HWC NumPy, ENVI or MATLAB cube and validate the raw pixels."""
    scene = key.split("_")[0]
    spec = CATALOG["scenes"][scene]
    shape = tuple(spec["shape"])
    path = Path(path)
    if path.suffix.lower() == ".hdr":
        from omamba.envi import read_envi
        candidates = [path.with_suffix(ext) for ext in ("", ".dat", ".img", ".raw")]
        matches = [file for file in candidates if file.is_file()]
        if len(matches) != 1:
            raise ValueError("expected exactly one ENVI binary next to the header")
        cube, _, _ = read_envi(path, matches[0])
    elif path.suffix.lower() == ".mat":
        from scipy.io import loadmat
        arrays = [x for x in loadmat(path).values() if getattr(x, "shape", None) == shape]
        if len(arrays) != 1:
            raise ValueError(f"expected a single array of shape {shape}")
        cube = arrays[0]
    else:
        cube = np.load(path, allow_pickle=False, mmap_mode="r")
    cube = np.ascontiguousarray(cube, dtype=np.float32)
    if cube.shape != shape or array_hash(cube) != spec["raw"]:
        raise ValueError(f"{scene} needs the original {shape} cube in the archived band order")
    return cube


def normalize(raw, train):
    """Estimate one scalar mean and population standard deviation on training centers."""
    values = raw[train > 0].astype(np.float64)
    mean, scale = float(values.mean()), float(values.std())
    if not np.isfinite(mean) or not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("invalid training spectra")
    cube = ((raw - mean) / scale).astype(np.float32, copy=False)
    if not np.isfinite(cube).all():
        raise ValueError("non-finite pixels")
    return cube, mean, scale


if __name__ == "__main__":
    for key in SPLITS:
        train, test, _ = load_split(key)
        print(f"{key:16} {np.count_nonzero(train):5} train  {np.count_nonzero(test):7} test")
