"""Tests for the simulated lab: physics sanity checks, noise, bookkeeping."""

import numpy as np
import pytest

from bsdl.simulator import (
    BOUNDS,
    SimulatedLab,
    find_true_optimum,
    true_quality,
)


def test_no_deposition_above_onset():
    # At -0.5 V copper should not deposit, whatever the other knobs are.
    assert true_quality(-0.5, 33.0, 0.2) < 1.0
    assert true_quality(-0.3, 33.0, 0.2) < 0.1


def test_paper_recipe_is_good():
    # The paper's final recipe should sit in the high-quality region.
    assert true_quality(-0.85, 33.0, 0.2) > 90.0


def test_too_negative_is_penalised():
    assert true_quality(-1.0, 33.0, 0.2) < 0.3 * true_quality(-0.85, 33.0, 0.2)


def test_frequency_far_from_optimum_is_worse():
    best = true_quality(-0.85, 33.0, 0.2)
    assert true_quality(-0.85, 5.0, 0.2) < best
    assert true_quality(-0.85, 500.0, 0.2) < 0.2 * best


def test_quality_within_0_and_100_everywhere():
    rng = np.random.default_rng(0)
    V = rng.uniform(*BOUNDS["V_F"], 5000)
    f = rng.uniform(*BOUNDS["frequency"], 5000)
    d = rng.uniform(*BOUNDS["duty_cycle"], 5000)
    q = true_quality(V, f, d)
    assert q.min() >= 0.0
    assert q.max() <= 100.0


def test_true_optimum_near_paper_recipe():
    opt = find_true_optimum()
    assert opt["quality"] > 95.0
    assert -0.9 < opt["V_F"] < -0.8
    assert 20.0 < opt["frequency"] < 50.0
    assert 0.15 < opt["duty_cycle"] < 0.25


def test_same_seed_gives_same_measurements():
    a, b = SimulatedLab(seed=42), SimulatedLab(seed=42)
    assert a.run_experiment(-0.85, 33, 0.2) == b.run_experiment(-0.85, 33, 0.2)


def test_measurements_are_noisy_but_centred_on_truth():
    lab = SimulatedLab(seed=1)
    values = [lab.run_experiment(-0.85, 33, 0.2) for _ in range(400)]
    assert np.std(values) > 1.0  # noise exists
    assert abs(np.mean(values) - true_quality(-0.85, 33, 0.2)) < 1.0


def test_measurements_never_negative():
    lab = SimulatedLab(seed=3)
    assert all(lab.run_experiment(-0.4, 33, 0.2) >= 0.0 for _ in range(200))


def test_budget_is_counted():
    lab = SimulatedLab(seed=0)
    for _ in range(5):
        lab.run_experiment(-0.8, 50, 0.3)
    assert lab.n_experiments == 5
    assert set(lab.history[0]) == {"V_F", "frequency", "duty_cycle", "measured"}


@pytest.mark.parametrize(
    "args",
    [(-1.2, 33, 0.2), (-0.2, 33, 0.2), (-0.8, 1, 0.2), (-0.8, 1000, 0.2), (-0.8, 33, 0.9)],
)
def test_out_of_bounds_rejected(args):
    lab = SimulatedLab(seed=0)
    with pytest.raises(ValueError):
        lab.run_experiment(*args)
    assert lab.n_experiments == 0  # a rejected request costs nothing
