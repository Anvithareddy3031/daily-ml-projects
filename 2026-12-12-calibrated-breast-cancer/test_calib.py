import numpy as np
from calib import expected_calibration_error, evaluate


def test_ece_perfect_and_worst():
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert expected_calibration_error(y, np.array([1.0, 1.0, 0.0, 0.0])) > 0.9


def test_models_beat_baseline():
    s, _ = evaluate(n_splits=3, n_repeats=1)
    assert s["logistic regression"]["accuracy"][0] > s["majority baseline"]["accuracy"][0] + 0.2
    assert s["boosting (raw)"]["auc"][0] > 0.95
