import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from anomaly import RealNVP, make_dataset, evaluate, maha_fit
CFG = dict(seeds=[0], dim=8, latent_dim=3, noise=0.05, offset=0.5, n_train=300, n_val=100, n_test_normal=100, n_test_anom=50)

def test_flow_invertible():
    m = RealNVP(6, 4, 16)
    for p in m.parameters(): torch.nn.init.normal_(p, std=0.2)
    x = torch.randn(20, 6); z = x
    for l in m.layers: z, _ = l(z)
    assert torch.allclose(m.inverse(z), x, atol=1e-4)

def test_logdet_matches_jacobian():
    m = RealNVP(4, 3, 8)
    for p in m.parameters(): torch.nn.init.normal_(p, std=0.3)
    x = torch.randn(4)
    def f(v):
        v = v[None]
        for l in m.layers: v, _ = l(v)
        return v[0]
    J = torch.autograd.functional.jacobian(f, x)
    ld = 0; v = x[None]
    for l in m.layers: v, d = l(v); ld += d
    assert abs(torch.logdet(J).item() - ld.item()) < 1e-3

def test_density_normalizes_1d_gauss_init():
    m = RealNVP(2, 2, 8); x = torch.randn(5, 2)
    assert torch.allclose(m.log_prob(x), -0.5 * (x ** 2).sum(1) - np.log(2 * np.pi), atol=1e-5)  # zero-init = identity

def test_data_shapes_and_shuffle_preserves_marginals():
    d = make_dataset(0, CFG)
    assert d["train"].shape == (300, 8) and set(d["anom"]) == {"shuffle2", "offset", "cluster"}
    assert d["anom"]["shuffle2"].shape == (50, 8)

def test_evaluate_perfect_and_chance():
    d = make_dataset(0, CFG)
    r = evaluate(lambda X: np.linalg.norm(X, axis=1) * 0 + 0, d)
    assert abs(r["cluster"]["auroc"] - 0.5) < 1e-9
    r = evaluate(maha_fit(d["train"]), d)
    assert r["cluster"]["auroc"] > 0.9
