import os

import numpy as np
import pandas as pd
import pytest

from s9_applicability import (calibrate, choose_threshold, clip_predictions,
                              nn_similarity, observed_bounds)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_identical_molecule_has_similarity_one():
    sim, valid = nn_similarity(['CCO'], ['CCO', 'c1ccccc1'])
    assert valid == [0]
    assert sim[0] == pytest.approx(1.0)


def test_same_group_neighbours_are_excluded():
    # The only identical neighbour sits in the same chemical group, so it must be ignored,
    # exactly as GroupKFold keeps a group inside one fold.
    sim_in, _ = nn_similarity(['CCO'], ['CCO', 'c1ccccc1'])
    sim_out, _ = nn_similarity(['CCO'], ['CCO', 'c1ccccc1'], query_groups=[1], reference_groups=[1, 2])
    assert sim_out[0] < sim_in[0]


def test_invalid_smiles_are_dropped_not_crashing():
    sim, valid = nn_similarity(['CCO', 'not_a_smiles'], ['CCO'])
    assert valid == [0] and len(sim) == 1


def test_clipping_flags_only_touched_rows():
    preds = np.array([[5.0, 6.0], [-9.1, 6.0], [5.0, 12.0]])
    clipped, touched = clip_predictions(preds, (3.0, 10.0))
    assert touched.tolist() == [False, True, True]
    assert clipped.min() >= 3.0 and clipped.max() <= 10.0


def test_observed_bounds_ignore_nan():
    assert observed_bounds(np.array([[4.0, np.nan], [9.0, 5.0]])) == (4.0, 9.0)


def test_calibration_bins_and_threshold():
    rng = np.random.default_rng(1)
    sim = np.concatenate([rng.uniform(0.15, 0.45, 400), rng.uniform(0.45, 0.95, 400)])
    y = rng.normal(6, 1, size=(800, 1))
    err = np.where(sim < 0.45, 1.6, 0.4)[:, None]
    pred = y + rng.normal(0, 1, size=y.shape) * err
    cal = calibrate(sim, y, pred)
    assert cal['n_mol'].sum() == 800
    thr = choose_threshold(cal)
    assert 0.35 <= thr <= 0.45


def test_threshold_is_zero_when_error_is_always_acceptable():
    cal = pd.DataFrame({'n_obs': [50, 50], 'rmse': [0.5, 0.6], 'sim_high': [0.5, 1.0]})
    assert choose_threshold(cal) == 0.0


def test_published_calibration_gives_the_documented_threshold():
    """The README states the threshold is measured on error, and equals 0.45."""
    path = os.path.join(ROOT, 'outputs', 'applicability', 'calibration.csv')
    cal = pd.read_csv(path)
    assert choose_threshold(cal) == pytest.approx(0.45)
