"""Character-level corpus built from the local CPython standard library (PSF licence).
Nothing is downloaded or committed. Files are split by a hash of their relative path."""
import hashlib
import os
import sys
import sysconfig

import torch

# 0 = newline, 1 = tab, 2.. = printable ASCII; every other byte is dropped.
CHARS = "\n\t" + "".join(chr(c) for c in range(32, 127))
VOCAB = len(CHARS)
STOI = {c: i for i, c in enumerate(CHARS)}


def encode(text):
    return [STOI[c] for c in text if c in STOI]


def decode_ids(ids):
    return "".join(CHARS[i] for i in ids)


def stdlib_files():
    root = sysconfig.get_paths()["stdlib"]
    out = []
    for name in sorted(sys.stdlib_module_names):
        path = os.path.join(root, name)
        if os.path.isfile(path + ".py"):
            out.append(path + ".py")
        elif os.path.isdir(path):
            for d, dirs, files in os.walk(path):
                dirs[:] = sorted(x for x in dirs if x not in ("test", "tests", "idle_test", "__pycache__"))
                out += [os.path.join(d, f) for f in sorted(files) if f.endswith(".py")]
    return root, out


def split_of(relpath):
    h = int(hashlib.md5(relpath.encode()).hexdigest(), 16) % 20
    return "val" if h == 0 else "test" if h == 1 else "train"


def load_corpus():
    root, files = stdlib_files()
    parts = {"train": [], "val": [], "test": []}
    docs = {"train": [], "val": [], "test": []}
    for f in files:
        rel = os.path.relpath(f, root)
        with open(f, encoding="utf-8", errors="ignore") as fh:
            ids = encode(fh.read())
        s = split_of(rel)
        parts[s] += ids
        docs[s].append(ids)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in parts.items()}, docs, len(files)


def prompts(docs, n, length, new_tokens, seed):
    """n prompts from distinct held-out files (start offset drawn with `seed`)."""
    g = torch.Generator().manual_seed(seed)
    long = [d for d in docs if len(d) >= length + new_tokens]
    order = torch.randperm(len(long), generator=g)[:n].tolist()
    out = []
    for i in order:
        start = int(torch.randint(0, len(long[i]) - length - new_tokens + 1, (1,), generator=g))
        out.append(long[i][start:start + length])
    return out
