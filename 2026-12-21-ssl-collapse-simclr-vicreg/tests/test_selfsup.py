import sys, os, json, torch, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import selfsup as S
CFG = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config.json")))

def test_ntxent_matches_bruteforce():
    torch.manual_seed(0); z1, z2 = torch.randn(5, 7), torch.randn(5, 7); tau = 0.3
    z = torch.nn.functional.normalize(torch.cat([z1, z2]), dim=1); tot = 0
    for i in range(10):
        j = (i + 5) % 10; den = sum(torch.exp(z[i] @ z[k] / tau) for k in range(10) if k != i)
        tot += -torch.log(torch.exp(z[i] @ z[j] / tau) / den)
    assert torch.allclose(S.nt_xent(z1, z2, tau), tot / 10, atol=1e-5)

def test_barlow_zero_for_decorrelated_identical_views():
    torch.manual_seed(0); z = torch.linalg.qr(torch.randn(256, 8))[0] * 16  # orthogonal columns -> C ~ I
    z = z - z.mean(0); assert S.barlow(z, z, 0.005) < 0.5

def test_vicreg_penalises_collapse():
    z = torch.randn(128, 16); c = torch.zeros(128, 16) + torch.randn(1, 16)
    w = CFG["vicreg"]; assert S.vicreg(z, z, w) < S.vicreg(c, c, w)

def test_eff_rank_bounds():
    assert S.eff_rank(torch.randn(200, 10)) > 8
    low = torch.randn(200, 1) @ torch.randn(1, 10) + 1e-4 * torch.randn(200, 10); assert S.eff_rank(low) < 1.5

def test_augment_shapes_and_shift_identity_content():
    x = torch.rand(6, 1, 8, 8); a = dict(CFG["aug"]); out = S.augment(x, a)
    assert out.shape == x.shape
    a0 = dict(a, shift=0); assert torch.allclose(S.augment(x, a0, use=("shift",)), x)

def test_shift_is_translation():
    x = torch.zeros(1, 1, 8, 8); x[0, 0, 4, 4] = 1; out = S.augment(x, CFG["aug"], use=("shift",))
    assert out.sum() == 1 and out.shape == x.shape

def test_smoke_pretrain_and_probe():
    cfg = dict(CFG, epochs=2, n_test=300); Xtr, ytr, Xte, yte = S.load(cfg, 0)
    enc = S.pretrain(Xtr[:256], cfg, 0, "vicreg"); r = S.evaluate(enc, Xtr, ytr, Xte, yte, cfg, 0)
    assert 0 <= r["acc100"] <= 1 and r["eff_rank"] > 1
