"""Download (once) and load Fashion-MNIST (in-distribution) and MNIST (out-of-distribution)."""
import gzip
import hashlib
import math
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DATA = Path(__file__).parent / "data"
SOURCES = {
    "fashion": "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "mnist": "https://storage.googleapis.com/cvdf-datasets/mnist/",
}
FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}


def parse_idx(raw: bytes) -> np.ndarray:
    """Parse the IDX format: magic (0, 0, dtype, ndim), big-endian dims, then uint8 data."""
    if raw[:3] != b"\x00\x00\x08":
        raise ValueError("not a uint8 IDX file")
    ndim = raw[3]
    shape = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * ndim).reshape(shape).copy()


def fetch(name: str, key: str) -> np.ndarray:
    path = DATA / name / FILES[key]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SOURCES[name] + FILES[key], path)
    return parse_idx(gzip.decompress(path.read_bytes()))


def checksums() -> dict:
    return {str(p.relative_to(DATA)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(DATA.glob("*/*.gz"))}


def rotate(images: torch.Tensor, degrees: float) -> torch.Tensor:
    """Bilinear rotation of (N, 784) images in [0, 1]."""
    a = math.radians(degrees)
    theta = torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0]])
    x = images.view(-1, 1, 28, 28)
    grid = F.affine_grid(theta.expand(len(x), 2, 3), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False).view(len(x), -1)


def load(cfg: dict) -> dict:
    """All splits, standardised with training-set statistics. The split is the same for every seed."""
    def images(name, key):
        return torch.from_numpy(fetch(name, key)).float().view(-1, 784) / 255.0

    def labels(name, key):
        return torch.from_numpy(fetch(name, key)).long()

    x, y = images("fashion", "train_x"), labels("fashion", "train_y")
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(cfg["split_seed"]))
    n_val = cfg["n_val"]
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    mean, std = x[tr_idx].mean(), x[tr_idx].std()
    norm = lambda t: (t - mean) / std

    test = images("fashion", "test_x")
    g = torch.Generator().manual_seed(cfg["split_seed"] + 1)
    shifts = {}
    for s in cfg["noise_levels"]:
        shifts[f"noise_{s}"] = norm((test + s * torch.randn(test.shape, generator=g)).clamp(0, 1))
    for d in cfg["rotations"]:
        shifts[f"rot_{d}"] = norm(rotate(test, d))
    ood = {
        "mnist": norm(images("mnist", "test_x")),
        "uniform": norm(torch.rand(test.shape, generator=g)),
    }
    return {
        "train": (norm(x[tr_idx]), y[tr_idx]),
        "val": (norm(x[val_idx]), y[val_idx]),
        "test": (norm(test), labels("fashion", "test_y")),
        "shift": shifts,
        "ood": ood,
    }
