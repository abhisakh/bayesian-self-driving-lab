"""Tests for the BO building blocks and the loop."""

import numpy as np
import pytest

from bsdl.bo import (
    expected_improvement,
    from_unit,
    run_bo,
    to_unit,
    upper_confidence_bound,
)
from bsdl.simulator import BOUNDS, SimulatedLab

# --- coordinates -----------------------------------------------------------


def test_unit_round_trip():
    recipe = {"V_F": -0.85, "frequency": 33.0, "duty_cycle": 0.2}
    back = from_unit(to_unit(**recipe))
    for k, v in recipe.items():
        assert back[k] == pytest.approx(v)


def test_unit_corners_map_to_bounds():
    lo, hi = from_unit(np.zeros(3)), from_unit(np.ones(3))
    for k in BOUNDS:
        assert lo[k] == pytest.approx(BOUNDS[k][0])
        assert hi[k] == pytest.approx(BOUNDS[k][1])


def test_frequency_is_log_scaled():
    # Halfway in unit space = geometric mean of 5 and 500 Hz = 50 Hz.
    assert from_unit(np.array([0.5, 0.5, 0.5]))["frequency"] == pytest.approx(50.0)


# --- acquisition functions -------------------------------------------------


def test_ei_never_negative():
    mu = np.linspace(-5, 5, 50)
    assert np.all(expected_improvement(mu, np.full(50, 1.0), best=0.0) >= 0.0)


def test_ei_prefers_higher_mean_at_equal_uncertainty():
    ei = expected_improvement(np.array([0.0, 1.0]), np.array([1.0, 1.0]), best=0.5)
    assert ei[1] > ei[0]


def test_ei_prefers_more_uncertainty_at_equal_mean():
    ei = expected_improvement(np.array([0.0, 0.0]), np.array([0.1, 2.0]), best=0.5)
    assert ei[1] > ei[0]


def test_ei_is_zero_when_certainly_worse():
    assert expected_improvement(np.array([0.0]), np.array([0.0]), best=1.0)[0] == 0.0


def test_ucb_kappa_controls_exploration():
    mu, sigma = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    # kappa small: pick the known-good point; kappa large: pick the uncertain one.
    assert np.argmax(upper_confidence_bound(mu, sigma, kappa=0.5)) == 0
    assert np.argmax(upper_confidence_bound(mu, sigma, kappa=3.0)) == 1


# --- the loop --------------------------------------------------------------


@pytest.mark.parametrize("acq", ["ei", "ucb"])
def test_bo_spends_exactly_the_budget(acq):
    lab = SimulatedLab(seed=0)
    records = run_bo(lab, budget=12, n_init=4, acquisition=acq, seed=0, n_candidates=500)
    assert len(records) == 12 == lab.n_experiments
    assert [r["phase"] for r in records] == ["init"] * 4 + ["bo"] * 8


def test_bo_is_reproducible():
    a = run_bo(SimulatedLab(seed=1), budget=10, seed=1, n_candidates=500)
    b = run_bo(SimulatedLab(seed=1), budget=10, seed=1, n_candidates=500)
    assert [r["measured"] for r in a] == [r["measured"] for r in b]


def test_bo_finds_a_good_recipe():
    # Smoke test, not a benchmark: 30 experiments should get well above random.
    records = run_bo(SimulatedLab(seed=2), budget=30, seed=2)
    assert max(r["true"] for r in records) > 80.0


def test_bad_arguments_rejected():
    with pytest.raises(ValueError):
        run_bo(SimulatedLab(seed=0), acquisition="magic")
    with pytest.raises(ValueError):
        run_bo(SimulatedLab(seed=0), budget=3, n_init=5)


# --- lessons from step 4 debugging -------------------------------------------


def test_latin_hypercube_uses_every_slice_once():
    from bsdl.bo import latin_hypercube

    pts = latin_hypercube(8, np.random.default_rng(0))
    for k in range(3):
        slices = np.floor(pts[:, k] * 8).astype(int)
        assert sorted(slices) == list(range(8))


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_gp_far_from_data_expects_nothing_and_stays_uncertain():
    # After a few failed experiments (scores ~0) in one corner, the GP should
    # predict ~0 far away (prior mean 0) but remain clearly uncertain there.
    from bsdl.bo import Y_SCALE, make_gp

    rng = np.random.default_rng(0)
    X = rng.uniform(0, 0.2, size=(5, 3))
    y = rng.uniform(0, 5, size=5) / Y_SCALE
    gp = make_gp(0).fit(X, y)
    mu, sigma = gp.predict(np.array([[0.9, 0.9, 0.9]]), return_std=True)
    assert abs(mu[0] * Y_SCALE) < 5
    assert sigma[0] * Y_SCALE > 5


def _rec(v, measured, true):
    return {"V_F": v, "frequency": 33.0, "duty_cycle": 0.2, "measured": measured, "true": true}


def test_evaluation_pick_curve_uses_measured_not_true():
    from bsdl.evaluate import pick_quality_curve

    records = [
        _rec(-0.80, 50.0, 40.0),
        _rec(-0.81, 60.0, 30.0),  # lucky measurement, worse recipe
        _rec(-0.82, 55.0, 90.0),
    ]
    assert list(pick_quality_curve(records, budget=4)) == [40.0, 30.0, 30.0, 30.0]


def test_evaluation_pick_curve_averages_repeats():
    from bsdl.evaluate import pick_quality_curve

    records = [
        _rec(-0.80, 55.0, 90.0),
        _rec(-0.81, 60.0, 30.0),  # lucky
        _rec(-0.81, 40.0, 30.0),  # repeat of the lucky recipe: average 50 < 55
    ]
    assert list(pick_quality_curve(records, budget=3)) == [90.0, 30.0, 90.0]
