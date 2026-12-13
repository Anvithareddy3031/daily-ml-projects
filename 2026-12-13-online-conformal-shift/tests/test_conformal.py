import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, conformal as C, data
def test_quantile_finite_sample():
    s = np.arange(1, 10)  # n=9, level .8 -> k=ceil(10*.8)=8
    assert C.conformal_quantile(s, .8) == 8 and C.conformal_quantile(s, .99) == np.inf
def test_weighted_equals_unweighted_for_uniform():
    s = np.random.default_rng(0).random(99)
    assert C.conformal_quantile(s, .9, np.ones(99)) == C.conformal_quantile(s, .9)
def test_iid_static_coverage():
    r = np.abs(np.random.default_rng(1).standard_normal(20000)); q = C.run_static(r[:1000], r[1000:], .1)
    assert abs((r[1000:] <= q).mean() - .9) < .01
def test_aci_long_run_coverage_under_shift():
    rng = np.random.default_rng(2); r = np.abs(rng.standard_normal(6000)) * np.repeat([1, 4, .3], 2000)
    q = C.run_aci(r[:500], r[500:], .1, .02)
    assert abs((r[500:] <= q).mean() - .9) < .03
def test_aci_beats_static_under_shift():
    rng = np.random.default_rng(3); r = np.abs(rng.standard_normal(6000)) * np.repeat([1, 4, .3], 2000)
    s = C.run_static(r[:500], r[500:], .1)
    assert abs((r[500:] <= C.run_aci(r[:500], r[500:], .1, .02)).mean() - .9) < abs((r[500:] <= s).mean() - .9)
def test_data_shapes_and_determinism():
    a = data.make_series(0, 100, 50, 80); assert a.shape == (230,) and np.allclose(a, data.make_series(0, 100, 50, 80))
    X, Y = data.windows(a, 10); assert X.shape == (220, 10) and Y[0] == a[10]

def test_gaussian_halfwidth_covers_normal_residuals():
    rng = np.random.default_rng(4); r = np.abs(0.5 * rng.standard_normal(20000))
    assert abs((r <= C.gaussian_halfwidth(r)).mean() - .9) < .01
