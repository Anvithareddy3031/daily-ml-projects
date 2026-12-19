import torch, numpy as np
from fc import *
def test_shapes():
    for m in [PatchTST(96, 24), DLinear(96, 24), RevLinear(96, 24)]: assert m(torch.randn(5, 96)).shape == (5, 24)
def test_attention_matches_torch():
    m = MHA(32, 4); x = torch.randn(2, 10, 32); B, N, D = x.shape
    q, k, v = m.qkv(x).view(B, N, 3, 4, 8).permute(2, 0, 3, 1, 4)
    ref = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
    assert torch.allclose(m(x), m.o(ref), atol=1e-5)
def test_revin_equivariance():  # shifting/scaling the input shifts/scales the output exactly
    m = PatchTST(96, 24).eval(); x = torch.randn(3, 96)
    assert torch.allclose(m(x*3+5), m(x)*3+5, atol=1e-3)
def test_no_leakage_windows():
    x = np.arange(100, dtype=np.float32)[:, None]; X, Y = windows(x, 10, 5)
    assert (Y[:, 0] == X[:, -1]+1).all()
def test_seasonal_naive_periodic():
    t = torch.arange(200.)[None]; p = seasonal_naive(torch.sin(2*np.pi*t[:, :72]/24), 48)
    assert torch.allclose(p, torch.sin(2*np.pi*t[:, 72:120]/24), atol=1e-4)
def test_data_seed_determinism():
    assert np.allclose(make_series(1, T=800), make_series(1, T=800))
