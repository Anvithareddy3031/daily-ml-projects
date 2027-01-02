import torch


def sliced_w2(a, b, n_proj=256, seed=0):
    """Sliced 2-Wasserstein distance between two equal-size samples."""
    assert a.shape == b.shape
    g = torch.Generator().manual_seed(seed)
    p = torch.randn(a.shape[1], n_proj, generator=g)
    p = p / p.norm(dim=0, keepdim=True)
    pa = (a @ p).sort(dim=0).values
    pb = (b @ p).sort(dim=0).values
    return float(((pa - pb) ** 2).mean().sqrt())
