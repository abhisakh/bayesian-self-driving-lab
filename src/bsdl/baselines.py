"""
Baselines to compare BO against: random search and grid search.

Both use the same unit-cube coordinates as BO (frequency on a log scale) and
return the same record format, so the evaluation can treat all methods alike.
"""

from __future__ import annotations

import numpy as np

from bsdl.bo import from_unit
from bsdl.simulator import SimulatedLab, true_quality


def _measure(lab: SimulatedLab, x: np.ndarray, phase: str) -> dict:
    """Run one experiment at unit-cube point x and return a record."""
    recipe = from_unit(x)
    score = lab.run_experiment(**recipe)
    return {**recipe, "measured": score, "true": true_quality(**recipe), "phase": phase}


def run_random(lab: SimulatedLab, budget: int = 30, seed: int | None = None) -> list[dict]:
    """Random search: every recipe drawn uniformly from the unit cube."""
    rng = np.random.default_rng(seed)
    return [_measure(lab, rng.uniform(0, 1, size=3), "random") for _ in range(budget)]


def grid_points(levels: int) -> np.ndarray:
    """
    Cell-centred grid in the unit cube: `levels` values per knob, placed at the
    centres of equal cells (e.g. 3 levels -> 1/6, 1/2, 5/6), not on the edges.
    Returns an array of shape (levels**3, 3).
    """
    centres = (np.arange(levels) + 0.5) / levels
    a, b, c = np.meshgrid(centres, centres, centres, indexing="ij")
    return np.column_stack([a.ravel(), b.ravel(), c.ravel()])


def run_grid(lab: SimulatedLab, budget: int = 30, seed: int | None = None) -> list[dict]:
    """
    Grid search with the largest full grid that fits in the budget
    (levels = floor(budget ** (1/3)), so budget 30 -> 3 levels -> 27 experiments).

    The points are run in a random order (seeded) so that the 'best so far'
    curve does not depend on which corner the grid happens to start in.
    Any leftover budget is NOT used: a grid is all-or-nothing.
    """
    levels = int(np.floor(budget ** (1 / 3) + 1e-9))
    if levels < 1:
        raise ValueError("budget too small for a grid")
    points = grid_points(levels)
    order = np.random.default_rng(seed).permutation(len(points))
    return [_measure(lab, points[i], "grid") for i in order]
