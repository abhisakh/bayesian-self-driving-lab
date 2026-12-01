"""Tests for random and grid search."""

import numpy as np
import pytest

from bsdl.baselines import grid_points, run_grid, run_random
from bsdl.simulator import SimulatedLab


def test_random_spends_exactly_the_budget():
    lab = SimulatedLab(seed=0)
    records = run_random(lab, budget=20, seed=0)
    assert len(records) == 20 == lab.n_experiments


def test_random_is_reproducible():
    a = run_random(SimulatedLab(seed=1), budget=10, seed=1)
    b = run_random(SimulatedLab(seed=1), budget=10, seed=1)
    assert [r["V_F"] for r in a] == [r["V_F"] for r in b]


def test_grid_points_are_cell_centred():
    pts = grid_points(3)
    assert pts.shape == (27, 3)
    assert np.unique(pts[:, 0]) == pytest.approx([1 / 6, 1 / 2, 5 / 6])


@pytest.mark.parametrize("budget, expected", [(30, 27), (27, 27), (26, 8), (64, 64)])
def test_grid_uses_largest_full_grid(budget, expected):
    lab = SimulatedLab(seed=0)
    assert len(run_grid(lab, budget=budget, seed=0)) == expected == lab.n_experiments


def test_grid_order_depends_on_seed_but_points_do_not():
    a = run_grid(SimulatedLab(seed=0), budget=27, seed=0)
    b = run_grid(SimulatedLab(seed=0), budget=27, seed=1)
    key = lambda r: (r["V_F"], r["frequency"], r["duty_cycle"])  # noqa: E731
    assert [key(r) for r in a] != [key(r) for r in b]  # different order
    assert sorted(map(key, a)) == sorted(map(key, b))  # same set of recipes


def test_grid_rejects_tiny_budget():
    with pytest.raises(ValueError):
        run_grid(SimulatedLab(seed=0), budget=0)
