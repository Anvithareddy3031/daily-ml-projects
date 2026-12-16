import numpy as np, torch
from ddpm import make_alpha_bar, Diffusion, TimeMLP, make_data
from metrics import mmd2, sliced_w2


def test_schedules_monotone():
    for k in ["linear", "cosine"]:
        ab = make_alpha_bar(100, k)
        assert (ab[1:] < ab[:-1]).all() and 0 < ab[-1] < 0.05 and ab[0] > 0.9


def test_forward_marginal_variance():
    torch.manual_seed(0)
    d = Diffusion(100, "cosine"); x0 = torch.randn(20000, 2) * 0.5 + 1
    ab = d.ab[49]; xt = ab.sqrt() * x0 + (1 - ab).sqrt() * torch.randn_like(x0)
    assert abs(float(xt.var()) - float(ab * 0.25 + 1 - ab)) < 0.03


def test_ddim_with_oracle_denoiser_recovers_point_mass():
    # data = point mass at c => the optimal eps-predictor is eps=(xt - sqrt(ab) c)/sqrt(1-ab); DDIM must land on c
    d = Diffusion(100, "cosine"); c = torch.tensor([1.0, -2.0])
    class Oracle(torch.nn.Module):
        def forward(self, x, t):
            i = int(round(float(t[0]) * 100)) - 1; ab = d.ab[i]
            return (x - ab.sqrt() * c) / (1 - ab).sqrt()
    for s in (5, 25):
        out = d.sample_ddim(Oracle(), 64, s)
        assert torch.allclose(out, c.expand(64, 2), atol=1e-3)
    out = d.sample_ddpm(Oracle(), 64)
    assert torch.allclose(out, c.expand(64, 2), atol=1e-2)


def test_x0_and_eps_parameterisation_consistent():
    d = Diffusion(50, "linear", "x0"); m = TimeMLP(16)
    xt = torch.randn(8, 2); eps, x0 = d.eps_x0(m, xt, 10)
    ab = d.ab[10]
    assert torch.allclose(ab.sqrt() * x0 + (1 - ab).sqrt() * eps, xt, atol=1e-5)


def test_loss_decreases():
    torch.manual_seed(0); d = Diffusion(50); m = TimeMLP(64)
    X = torch.tensor(make_data("ring8", 512, np.random.default_rng(0)))
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    first = float(d.loss(m, X).detach())
    for _ in range(300):
        l = d.loss(m, X); opt.zero_grad(); l.backward(); opt.step()
    assert float(d.loss(m, X)) < first * 0.8


def test_mmd_and_sw_detect_difference():
    r = np.random.default_rng(0); a = r.standard_normal((500, 2)); b = r.standard_normal((500, 2)); c = a + 1.5
    assert mmd2(a, b) < 0.02 < mmd2(a, c) and sliced_w2(a, b) < sliced_w2(a, c)


def test_data_generators_shapes():
    for n in ["ring8", "spiral", "checker"]:
        x = make_data(n, 100, np.random.default_rng(0)); assert x.shape == (100, 2) and np.isfinite(x).all()
