"""
Fair comparison of search methods over many random seeds.

What we measure at every experiment n (n = 1 .. budget):
    "If we stopped now and picked the recipe with the highest MEASURED score,
     how good would that recipe REALLY be?"   (true quality of the pick)

This is what a scientist would actually do, and it is honest about noise: a
lucky measurement can make you pick a worse recipe. (An easier but less
realistic metric would be the best TRUE quality among all recipes tried.)
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from bsdl.baselines import run_grid, run_random
from bsdl.bo import run_bo
from bsdl.simulator import SimulatedLab, find_true_optimum

METHODS: dict[str, Callable] = {
    "BO (EI)": lambda lab, budget, seed: run_bo(lab, budget, acquisition="ei", seed=seed),
    "BO (UCB, κ=2)": lambda lab, budget, seed: run_bo(lab, budget, acquisition="ucb", seed=seed),
    "Random search": run_random,
    "Grid search": run_grid,
}


def pick_quality_curve(records: list[dict], budget: int) -> np.ndarray:
    """
    For n = 1..budget: true quality of the recipe with the highest measured
    score among the first n experiments. A recipe measured several times
    (repeats) is judged by the AVERAGE of its measurements. If a method stopped
    early (grid search uses 27 of 30), its last value is carried forward.
    """
    curve = np.empty(budget)
    sums: dict[tuple, list[float]] = {}  # recipe -> [sum of measurements, count, true]
    pick_true = 0.0
    for n in range(budget):
        if n < len(records):
            r = records[n]
            key = (round(r["V_F"], 9), round(r["frequency"], 9), round(r["duty_cycle"], 9))
            total = sums.setdefault(key, [0.0, 0, r["true"]])
            total[0] += r["measured"]
            total[1] += 1
            best = max(sums.values(), key=lambda t: t[0] / t[1])
            pick_true = best[2]
        curve[n] = pick_true
    return curve


def run_comparison(n_seeds: int = 30, budget: int = 30, first_seed: int = 0) -> pd.DataFrame:
    """
    Run every method once per seed. Each (method, seed) gets its own fresh lab
    with the same seed, so all methods face the same kind of noise.

    Returns a long table: method, seed, experiment (1-based), pick_true.
    """
    rows = []
    for name, method in METHODS.items():
        for seed in range(first_seed, first_seed + n_seeds):
            records = method(SimulatedLab(seed=seed), budget, seed)
            curve = pick_quality_curve(records, budget)
            rows += [
                {"method": name, "seed": seed, "experiment": n + 1, "pick_true": q}
                for n, q in enumerate(curve)
            ]
    return pd.DataFrame(rows)


def experiments_to_reach(curves: pd.DataFrame, target: float) -> pd.DataFrame:
    """
    For each method: in how many seeds did the pick reach `target`, and after
    how many experiments (median and interquartile range over those seeds)?
    """
    out = []
    for name, g in curves.groupby("method", sort=False):
        firsts = []
        for _, s in g.groupby("seed"):
            hit = s.loc[s["pick_true"] >= target, "experiment"]
            if len(hit):
                firsts.append(int(hit.min()))
        n_seeds = g["seed"].nunique()
        out.append(
            {
                "method": name,
                "reached": f"{len(firsts)}/{n_seeds}",
                "median_experiments": float(np.median(firsts)) if firsts else np.nan,
                "q25": float(np.percentile(firsts, 25)) if firsts else np.nan,
                "q75": float(np.percentile(firsts, 75)) if firsts else np.nan,
            }
        )
    return pd.DataFrame(out)


def optimum_quality() -> float:
    return find_true_optimum()["quality"]
