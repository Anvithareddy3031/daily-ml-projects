"""Synthetic heteroscedastic seasonal AR series with distribution shift in the test period.
Calibration/train: sigma=0.5. Test: variance regime changes (x3 at 1/4, x0.5 at 1/2, x2 at 3/4) and a level drift."""
import numpy as np

def make_series(seed, T_train, T_cal, T_test):
    rng = np.random.default_rng(seed); T = T_train + T_cal + T_test
    t = np.arange(T); sig = np.full(T, 0.5)
    s0 = T_train + T_cal
    sig[s0 + T_test // 4: s0 + T_test // 2] = 1.5
    sig[s0 + T_test // 2: s0 + 3 * T_test // 4] = 0.25
    sig[s0 + 3 * T_test // 4:] = 1.0
    x = np.zeros(T)
    for i in range(1, T):
        x[i] = 0.6 * x[i - 1] + sig[i] * rng.standard_normal()
    y = x + 2 * np.sin(2 * np.pi * t / 24) + np.sin(2 * np.pi * t / 168)
    y[s0:] += np.linspace(0, 1.5, T_test)  # slow level drift unseen in training
    return y

def windows(y, w):
    X = np.stack([y[i:i + w] for i in range(len(y) - w)]); return X, y[w:]
