"""
Bayesian optimization (BO) for the simulated lab.

Two ingredients:
  1. A Gaussian-process (GP) surrogate: after each experiment it predicts, for
     any recipe, a mean quality (mu) and an uncertainty (sigma).
  2. An acquisition function (Expected Improvement or UCB) that turns mu and
     sigma into a single "how useful would it be to measure here?" score.

The loop: a few random experiments -> fit GP -> measure where the acquisition
is highest -> refit -> repeat until the budget is used up.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import norm, qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from bsdl.simulator import SimulatedLab, true_quality
from bsdl.space import BOUNDS


# ---------------------------------------------------------------------------
# Coordinates: every knob is mapped to [0, 1]. Frequency is mapped on a log
# scale, because 5 -> 50 Hz is as big a change as 50 -> 500 Hz.
# ---------------------------------------------------------------------------


def to_unit(V_F: float, frequency: float, duty_cycle: float) -> np.ndarray:
    """Physical recipe -> point in the unit cube [0, 1]^3."""
    v_lo, v_hi = BOUNDS["V_F"]
    f_lo, f_hi = np.log10(BOUNDS["frequency"])
    d_lo, d_hi = BOUNDS["duty_cycle"]
    return np.array(
        [
            (V_F - v_lo) / (v_hi - v_lo),
            (np.log10(frequency) - f_lo) / (f_hi - f_lo),
            (duty_cycle - d_lo) / (d_hi - d_lo),
        ]
    )


def from_unit(x: np.ndarray) -> dict[str, float]:
    """Point in the unit cube -> physical recipe (inverse of to_unit)."""
    v_lo, v_hi = BOUNDS["V_F"]
    f_lo, f_hi = np.log10(BOUNDS["frequency"])
    d_lo, d_hi = BOUNDS["duty_cycle"]
    return {
        "V_F": float(v_lo + x[0] * (v_hi - v_lo)),
        "frequency": float(10 ** (f_lo + x[1] * (f_hi - f_lo))),
        "duty_cycle": float(d_lo + x[2] * (d_hi - d_lo)),
    }


# ---------------------------------------------------------------------------
# Surrogate model
# ---------------------------------------------------------------------------


# The GP works on scores divided by Y_SCALE, i.e. on a 0..1 scale.
Y_SCALE = 100.0
# Default measurement noise (score units) if nothing better is known.
# Scenario 1 replaces it with a value measured from repeats.
KNOWN_NOISE_SD = 3.0
# Smallest per-point SD we accept (scenario 3): a sample whose SEM fields all
# happen to agree should not be treated as perfectly noise-free.
MIN_POINT_SD = 0.5


def _signal_kernel():
    """amplitude * Matern(nu=2.5): the smooth 'landscape' part of the model."""
    return ConstantKernel(0.3**2, (0.1**2, 1.0)) * Matern(
        length_scale=[0.2, 0.2, 0.2], length_scale_bounds=(0.05, 0.5), nu=2.5
    )


def make_gp(
    seed: int | None = None,
    noise_sd: float = KNOWN_NOISE_SD,
    point_sd: np.ndarray | None = None,
) -> GaussianProcessRegressor:
    """
    GP with  amplitude * Matern(nu=2.5)  +  noise, on scores scaled to 0..1.

    How measurement noise enters (the three scenarios):
      - noise_sd (scenarios 1 and 2): one noise level for every measurement,
        put into a WhiteKernel. It may be fine-tuned by the fit, but only
        between 0.5x and 2x the given SD. Pass a value MEASURED from repeat
        experiments (scenario 1). Repeated recipes (scenario 2) need nothing
        special: they are simply extra rows in the training data.
      - point_sd (scenario 3): one noise SD PER MEASUREMENT (e.g. the standard
        error between SEM fields of view). Then there is no WhiteKernel;
        scikit-learn's `alpha` adds each point's own noise variance instead.
        `point_sd` must have one entry per training row, in score units.

    The other design choices:
    - Prior mean 0 (normalize_y=False): far from any data, the GP expects
      "nothing deposits", which is true for most recipes. With normalize_y=True
      the GP instead rescales whatever it has seen, and a 5-point noise blip in
      a sea of zeros looks like a real peak (we saw BO chase exactly that).
    - ConstantKernel: overall size of the variations. Lower bound 0.1**2 means
      "the quality can plausibly vary by at least ~10 points", so uncertainty
      never collapses just because the first few experiments all failed.
    - Matern(nu=2.5): smooth-but-not-too-smooth landscape, one learned length
      scale per knob, between 0.05 and 0.5 of the knob's range.
      Lower bound: stops the GP from bending around single noisy points.
      Upper bound (prior knowledge: every knob matters within half its range):
      when all early experiments fail, the data alone would push the length
      scales to "everything is flat"; then the GP is only uncertain at the
      corners of the box and BO wastes its budget there (we saw this happen).
    """
    if point_sd is not None:
        sd = np.maximum(np.asarray(point_sd, dtype=float), MIN_POINT_SD)
        kernel, alpha = _signal_kernel(), (sd / Y_SCALE) ** 2
    else:
        noise_var = (noise_sd / Y_SCALE) ** 2
        kernel = _signal_kernel() + WhiteKernel(
            noise_level=noise_var, noise_level_bounds=(noise_var / 4, noise_var * 4)
        )
        alpha = 1e-10  # scikit-learn default: numerical jitter only
    return GaussianProcessRegressor(
        kernel=kernel,
        alpha=alpha,
        normalize_y=False,  # keep prior mean 0 on the known 0..1 score scale
        n_restarts_optimizer=3,  # retry the hyperparameter fit from random starts
        random_state=seed,
    )


def fit_gp(
    X: np.ndarray,
    scores: np.ndarray,
    seed: int | None = None,
    noise_sd: float = KNOWN_NOISE_SD,
    point_sd: np.ndarray | None = None,
) -> GaussianProcessRegressor:
    """Build and fit a GP. X in unit-cube coordinates, scores in 0..100 units."""
    gp = make_gp(seed, noise_sd=noise_sd, point_sd=point_sd)
    with warnings.catch_warnings():
        # Hyperparameters sometimes hit their bounds; harmless here.
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(np.asarray(X), np.asarray(scores, dtype=float) / Y_SCALE)
    return gp


def latin_hypercube(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    n space-filling points in the unit cube: each knob's range is cut into n
    equal slices and every slice is used exactly once. Spreads the first
    experiments out better than pure random sampling.
    """
    return qmc.LatinHypercube(d=3, rng=rng).random(n)


# ---------------------------------------------------------------------------
# Acquisition functions (both: higher = more worth measuring)
# ---------------------------------------------------------------------------


def expected_improvement(
    mu: np.ndarray, sigma: np.ndarray, best: float, xi: float = 0.01
) -> np.ndarray:
    """
    EI(x) = E[ max(f(x) - best - xi, 0) ]   for a Gaussian prediction N(mu, sigma^2).

    Closed form:  EI = (mu - best - xi) * Phi(z) + sigma * phi(z),
                  z  = (mu - best - xi) / sigma
    First term rewards a high mean (exploitation), second term rewards
    uncertainty (exploration). xi is a small margin that nudges towards exploring.
    """
    sigma = np.maximum(sigma, 1e-12)  # avoid dividing by zero
    improvement = mu - best - xi
    z = improvement / sigma
    ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
    return np.maximum(ei, 0.0)


def upper_confidence_bound(mu: np.ndarray, sigma: np.ndarray, kappa: float = 2.0) -> np.ndarray:
    """UCB(x) = mu + kappa * sigma. Larger kappa = more exploration."""
    return mu + kappa * sigma


# ---------------------------------------------------------------------------
# The BO loop
# ---------------------------------------------------------------------------


def suggest_next(
    gp: GaussianProcessRegressor,
    X: np.ndarray,
    rng: np.random.Generator,
    acquisition: str = "ei",
    n_candidates: int = 5000,
    kappa: float = 2.0,
    exclude: np.ndarray | None = None,
    exclude_radius: float = 0.05,
) -> np.ndarray:
    """
    The heart of BO: given a GP fitted to the experiments X so far, return the
    unit-cube point where the acquisition function is highest.
    Used by the simulated loop, the real-lab tool and the agent.

    exclude: unit-cube points whose neighbourhood (distance < exclude_radius)
    must not be proposed, e.g. recipes the agent's safety check rejected.
    """
    if acquisition not in ("ei", "ucb"):
        raise ValueError("acquisition must be 'ei' or 'ucb'")
    candidates = rng.uniform(0, 1, size=(n_candidates, 3))
    mu, sigma = gp.predict(candidates, return_std=True)  # on the 0..1 scale
    if acquisition == "ei":
        # Noise-aware "best so far": the best *predicted* value at points we
        # have measured, not the luckiest single measurement.
        best = float(np.max(gp.predict(np.asarray(X))))
        scores = expected_improvement(mu, sigma, best)
    else:
        scores = upper_confidence_bound(mu, sigma, kappa)
    if exclude is not None and len(exclude):
        dist = np.linalg.norm(candidates[:, None, :] - np.asarray(exclude)[None, :, :], axis=2)
        scores = np.where(dist.min(axis=1) < exclude_radius, -np.inf, scores)
        if np.all(np.isinf(scores)):
            raise ValueError("every candidate is excluded")
    return candidates[np.argmax(scores)]


def ei_parts(mu: float, sigma: float, best: float, xi: float = 0.01) -> tuple[float, float]:
    """
    Split Expected Improvement into its two terms (same formula as above):
        exploitation = (mu - best - xi) * Phi(z)   (high predicted mean)
        exploration  = sigma * phi(z)              (high uncertainty)
    Their sum is EI. Used by the agent to say which one drove a suggestion.
    """
    sigma = max(sigma, 1e-12)
    z = (mu - best - xi) / sigma
    return float((mu - best - xi) * norm.cdf(z)), float(sigma * norm.pdf(z))


def pooled_sd(groups: list[list[float]]) -> float:
    """
    Pooled standard deviation of several groups of repeat measurements:
        sqrt( sum_i (n_i - 1) * s_i^2  /  sum_i (n_i - 1) )
    Groups with fewer than 2 values are ignored.
    """
    groups = [np.asarray(g, dtype=float) for g in groups if len(g) >= 2]
    if not groups:
        raise ValueError("need at least one group with 2 or more repeats")
    dof = sum(len(g) - 1 for g in groups)
    return float(np.sqrt(sum((len(g) - 1) * g.var(ddof=1) for g in groups) / dof))


NOISE_MODES = ("assumed", "measured", "per_point")
# A known-working but NOT optimised recipe, standing in for "what the lab
# already knew" (true simulated quality about 31 of 96).
REFERENCE_RECIPE = {"V_F": -0.78, "frequency": 80.0, "duty_cycle": 0.30}


def run_bo(
    lab: SimulatedLab,
    budget: int = 30,
    n_init: int = 5,
    acquisition: str = "ei",
    seed: int | None = None,
    n_candidates: int = 5000,
    kappa: float = 2.0,
    noise_mode: str = "assumed",
    n_noise_repeats: int = 4,
    reference_recipe: dict | None = None,
    repeat_surprises: bool = False,
) -> list[dict]:
    """
    Run one BO campaign on `lab`, spending exactly `budget` experiments.

    noise_mode
        "assumed"   : noise SD = KNOWN_NOISE_SD (what steps 2-4 used).
        "measured"  : scenario 1. First run `reference_recipe` n_noise_repeats
                      times, use the spread as the GP's noise SD. These
                      repeats count against the budget and are kept as data.
        "per_point" : scenario 3. Every sample is scored on several SEM fields;
                      each measurement carries its own SD, passed to the GP.
    repeat_surprises
        Scenario 2. If a BO measurement is far above what the GP predicted at
        that recipe (> 2 combined SDs), measure that recipe again before
        trusting it. Repeats count against the budget.

    Returns one record per experiment with the recipe, the measured score
    (and its SD in per_point mode), the hidden true quality, and the phase
    ("noise", "init", "bo" or "repeat").
    """
    if noise_mode not in NOISE_MODES:
        raise ValueError(f"noise_mode must be one of {NOISE_MODES}")
    if acquisition not in ("ei", "ucb"):
        raise ValueError("acquisition must be 'ei' or 'ucb'")
    if not 1 <= n_init <= budget:
        raise ValueError("need 1 <= n_init <= budget")
    if noise_mode == "measured" and not 2 <= n_noise_repeats <= budget - n_init:
        raise ValueError("need 2 <= n_noise_repeats <= budget - n_init")

    rng = np.random.default_rng(seed)
    X: list[np.ndarray] = []  # experiments so far, in unit-cube coordinates
    y: list[float] = []  # measured scores
    y_sd: list[float] = []  # per-measurement SD (per_point mode only)
    records: list[dict] = []

    def measure(x: np.ndarray, phase: str) -> float:
        recipe = from_unit(x)
        if noise_mode == "per_point":
            score, sd = lab.run_experiment_fields(**recipe)
            y_sd.append(sd)
        else:
            score, sd = lab.run_experiment(**recipe), None
        X.append(x)
        y.append(score)
        records.append(
            {
                **recipe,
                "measured": score,
                "measured_sd": sd,
                "true": true_quality(**recipe),
                "phase": phase,
            }
        )
        return score

    # 0. Scenario 1: measure the noise by repeating a known recipe.
    noise_sd = KNOWN_NOISE_SD
    if noise_mode == "measured":
        ref = to_unit(**(reference_recipe or REFERENCE_RECIPE))
        repeats = [measure(ref, "noise") for _ in range(n_noise_repeats)]
        noise_sd = max(pooled_sd([repeats]), MIN_POINT_SD)

    # 1. A few space-filling experiments so the GP has something to learn from.
    for x in latin_hypercube(n_init, rng):
        if len(y) < budget:
            measure(x, "init")

    # 2. Sequential BO.
    while len(y) < budget:
        point_sd = np.array(y_sd) if noise_mode == "per_point" else None
        gp = fit_gp(np.array(X), np.array(y), seed, noise_sd=noise_sd, point_sd=point_sd)
        x_next = suggest_next(gp, np.array(X), rng, acquisition, n_candidates, kappa)
        score = measure(x_next, "bo")

        # Scenario 2: a SURPRISING result is repeated before trusting it.
        # "Surprising" = far above what the model itself predicted at that
        # recipe (prediction uncertainty and measurement noise combined), not
        # merely "better than before": early on, real improvements are big
        # and should not trigger repeats.
        if repeat_surprises and len(y) < budget:
            mu, sd = gp.predict(x_next[None, :], return_std=True)
            mu, sd = mu[0] * Y_SCALE, sd[0] * Y_SCALE
            if score > mu + 2 * np.sqrt(sd**2 + noise_sd**2):
                measure(x_next, "repeat")

    return records


def fit_gp_to_records(records: list[dict], seed: int | None = None) -> GaussianProcessRegressor:
    """
    Refit a GP to a finished campaign (used for plotting the GP's beliefs).
    Its predictions are on the 0..1 scale: multiply by Y_SCALE for scores.
    """
    X = np.array([to_unit(r["V_F"], r["frequency"], r["duty_cycle"]) for r in records])
    y = np.array([r["measured"] for r in records])
    return fit_gp(X, y, seed)
