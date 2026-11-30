import numpy as np

from s6_stacking import fit_stacking_meta_learner, predict_stacking


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(6, 1, size=(n, 3))
    good = y + rng.normal(0, 0.2, size=y.shape)
    bad = rng.normal(6, 1, size=y.shape)
    return y, {'dmpnn': good, 'lgbm': bad}


def test_weights_are_non_negative_and_favour_the_better_model():
    y, oof = _toy()
    meta = fit_stacking_meta_learner(oof, y, alpha_grid=[0.1, 1.0])
    for ridge in meta.values():
        assert (ridge.coef_ >= 0).all()
        # features are sorted by key: ['dmpnn', 'lgbm'] -> columns 0-2 then 3-5
        assert ridge.coef_[:3].sum() > ridge.coef_[3:].sum()


def test_prediction_shape_and_improvement():
    y, oof = _toy()
    meta = fit_stacking_meta_learner(oof, y, alpha_grid=[0.1, 1.0])
    pred = predict_stacking(meta, oof)
    assert pred.shape == y.shape
    assert np.mean((pred - y) ** 2) < np.mean((oof['lgbm'] - y) ** 2)


def test_underpowered_target_falls_back_to_mean_of_models():
    y, oof = _toy(n=300)
    y[:, 2] = np.nan
    y[:5, 2] = 6.0
    meta = fit_stacking_meta_learner(oof, y, alpha_grid=[1.0])
    assert meta[2] is None
    pred = predict_stacking(meta, oof)
    np.testing.assert_allclose(pred[:, 2], (oof['dmpnn'][:, 2] + oof['lgbm'][:, 2]) / 2, rtol=1e-5)
