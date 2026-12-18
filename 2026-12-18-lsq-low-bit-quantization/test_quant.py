import math, torch
from quant import Quantizer, round_ste, grad_scale, Net

def test_levels_and_range():
    q = Quantizer(3, True, "fixed"); x = torch.randn(1000) * 3
    q.calibrate(x, "max"); y = q(x)
    assert len(torch.unique((y / q.s).round())) <= 8
    assert (y / q.s).min() >= -4 - 1e-5 and (y / q.s).max() <= 3 + 1e-5

def test_unsigned_nonneg():
    q = Quantizer(2, False, "fixed"); x = torch.rand(100)
    q.calibrate(x, "max"); assert (q(x) >= 0).all() and len(torch.unique(q(x))) <= 4

def test_ste_identity_grad():
    x = torch.tensor([0.4, 1.6], requires_grad=True); round_ste(x).sum().backward()
    assert torch.allclose(x.grad, torch.ones(2))

def test_grad_scale():
    s = torch.tensor([2.0], requires_grad=True); y = grad_scale(s, 0.1) * 3; y.backward()
    assert abs(s.grad.item() - 0.3) < 1e-6 and abs(grad_scale(s, 0.1).item() - 2.0) < 1e-6

def test_lsq_scale_gradient_matches_formula():
    # d x_q / d s = round(v)-v inside range; qn or qp outside (v=x/s), no grad-scale
    q = Quantizer(2, True, "lsq", use_gscale=False); q.s.data = torch.tensor([1.0])
    q.initialized.fill_(1)
    x = torch.tensor([0.3, 0.8, 5.0, -5.0])
    q(x).sum().backward()
    expected = (0.0 - 0.3) + (1.0 - 0.8) + 1.0 + (-2.0)
    assert abs(q.s.grad.item() - expected) < 1e-5

def test_fixed_scale_not_trained():
    q = Quantizer(4, True, "fixed"); x = torch.randn(50, requires_grad=True); q.calibrate(x, "max")
    assert not q.s.requires_grad

def test_mse_not_worse_than_max():
    x = torch.randn(5000); a, b = Quantizer(2, True, "fixed"), Quantizer(2, True, "fixed")
    a.calibrate(x, "max"); b.calibrate(x, "mse")
    assert ((b(x) - x) ** 2).mean() <= ((a(x) - x) ** 2).mean() + 1e-9

def test_per_channel_shapes():
    q = Quantizer(4, True, "lsq", per_channel=True); w = torch.randn(8, 3, 3, 3)
    assert q(w).shape == w.shape and q.s.numel() == 8

def test_net_forward_and_8bit_close():
    torch.manual_seed(0); n = Net(); x = torch.rand(4, 1, 8, 8); ref = n(x)
    n.quantize(8, "fixed"); n.calibrate(x, "max", "max")
    assert (n(x) - ref).abs().max() < 0.2
