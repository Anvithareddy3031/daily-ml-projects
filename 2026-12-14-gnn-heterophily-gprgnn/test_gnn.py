import torch, numpy as np
from gnn import *
def test_csbm_homophily():
    X, y, A = make_csbm(1000, 4, 16, 1.0, 10, 0.8, 0)
    h = float((A * (y[:, None] == y[None, :])).sum() / A.sum())
    assert abs(h - 0.8) < 0.05 and torch.equal(A, A.T) and A.diag().sum() == 0
def test_norm_adj_symmetric_and_bounded():
    _, _, A = make_csbm(200, 4, 8, 1.0, 8, 0.5, 1); An = sym_norm(A)
    assert torch.allclose(An, An.T, atol=1e-6)
    assert torch.linalg.eigvalsh(An).abs().max() <= 1 + 1e-4
def test_split_disjoint():
    y = torch.arange(100) % 4; a, b, c = split(y, .2, .2, 0)
    assert len(set(a.tolist()) | set(b.tolist()) | set(c.tolist())) == 100 and len(a) == 20
def test_gpr_matches_manual_polynomial():
    torch.manual_seed(0); _, _, A = make_csbm(60, 3, 5, 1., 6, .5, 2); X = torch.randn(60, 5)
    m = GPRGNN(5, 8, 3, 0., K=3, mode="learned").eval(); out = m(X, A)
    An = sym_norm(A); Z = m.l2(torch.relu(m.l1(X))); g = m.gamma()
    ref = sum(g[k] * torch.linalg.matrix_power(An, k) @ Z for k in range(4))
    assert torch.allclose(out, ref, atol=1e-4)
def test_gpr_k0_equals_mlp_scaled():
    X = torch.randn(30, 5); A = torch.zeros(30, 30)
    m = GPRGNN(5, 8, 3, 0., K=0, mode="learned").eval()
    assert torch.allclose(m(X, A), m.gamma()[0] * m.l2(torch.relu(m.l1(X))), atol=1e-6)
def test_fixed_has_no_trainable_gamma_and_nonneg():
    f = GPRGNN(5, 8, 3, 0., 4, mode="fixed"); assert all(n != "raw" for n, _ in f.named_parameters())
    n = GPRGNN(5, 8, 3, 0., 4, mode="nonneg"); assert (n.gamma() >= 0).all()
def test_negative_gamma_can_be_learned_on_heterophily():
    torch.manual_seed(0); cfg = dict(lr=.02, wd=5e-4, epochs=100, patience=100)
    X, y, A = make_csbm(600, 4, 16, 1.0, 10, 0.0, 0); idx = split(y, .3, .2, 0)
    m = GPRGNN(16, 16, 4, .3, 4, .1, "learned"); train_eval(m, X, A, y, idx, cfg)
    assert (m.gamma().detach() < 0).any()
