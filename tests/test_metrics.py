import numpy as np
import pytest

from s2_metrics import calculate_metrics


def test_perfect_prediction():
    y = np.array([[5.0, 6.0], [6.0, 7.0], [7.0, 8.0], [8.0, 5.5]])
    m = calculate_metrics(y, y)
    assert m['r2'] == pytest.approx(1.0)
    assert m['rmse'] == pytest.approx(0.0)
    assert m['spearman_r'] == pytest.approx(1.0)


def test_missing_labels_are_ignored():
    y = np.array([[5.0, np.nan], [6.0, 7.0], [7.0, np.nan], [8.0, 5.5]])
    pred = np.array([[5.0, 0.0], [6.0, 7.0], [7.0, 99.0], [8.0, 5.5]])
    m = calculate_metrics(pred, y)
    assert m['rmse'] == pytest.approx(0.0)
    assert [t['n'] for t in m['per_target']] == [4, 2]


def test_target_with_one_label_does_not_crash():
    y = np.array([[5.0, np.nan], [6.0, np.nan], [7.0, 6.0]])
    m = calculate_metrics(y, y)
    assert m['per_target'][1]['n'] == 1
    assert np.isnan(m['per_target'][1]['r2'])


def test_mean_predictor_has_zero_r2():
    rng = np.random.default_rng(0)
    y = rng.normal(6, 1, size=(500, 1))
    pred = np.full_like(y, y.mean())
    assert calculate_metrics(pred, y)['r2'] == pytest.approx(0.0, abs=1e-9)


def test_too_few_points_returns_zeros():
    m = calculate_metrics(np.array([[1.0]]), np.array([[1.0]]))
    assert m['r2'] == 0.0 and m['per_target'] == []
