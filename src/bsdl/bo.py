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

from bsdl.simulator import BOUNDS, SimulatedLab, true_quality

KNOBS = ["V_F", "frequency", "duty_cycle"]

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
# Measurement noise we assume is KNOWN (in a real lab: from repeat measurements).
KNOWN_NOISE_SD = 3.0


def make_gp(seed: int | None = None) -> GaussianProcessRegressor:
    """
    GP with  amplitude * Matern(nu=2.5)  +  noise, on scores scaled to 0..1.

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
    - WhiteKernel: measurement noise, allowed to vary only around the known
      instrument noise (between 0.5x and 2x its standard deviation).
    """
    noise_var = (KNOWN_NOISE_SD / Y_SCALE) ** 2
    kernel = ConstantKernel(0.3**2, (0.1**2, 1.0)) * Matern(
        length_scale=[0.2, 0.2, 0.2], length_scale_bounds=(0.05, 0.5), nu=2.5
    ) + WhiteKernel(noise_level=noise_var, noise_level_bounds=(noise_var / 4, noise_var * 4))
    return GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=False,  # keep prior mean 0 on the known 0..1 score scale
        n_restarts_optimizer=3,  # retry the hyperparameter fit from random starts
        random_state=seed,
    )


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


def run_bo(
    lab: SimulatedLab,
    budget: int = 30,
    n_init: int = 5,
    acquisition: str = "ei",
    seed: int | None = None,
    n_candidates: int = 5000,
    kappa: float = 2.0,
) -> list[dict]:
    """
    Run one BO campaign on `lab`, spending exactly `budget` experiments.

    Returns one record per experiment with the recipe, the measured score,
    the (hidden) true quality, and which phase chose it ("init" or "bo").
    """
    if acquisition not in ("ei", "ucb"):
        raise ValueError("acquisition must be 'ei' or 'ucb'")
    if not 1 <= n_init <= budget:
        raise ValueError("need 1 <= n_init <= budget")

    rng = np.random.default_rng(seed)
    X: list[np.ndarray] = []  # experiments so far, in unit-cube coordinates
    y: list[float] = []  # measured scores
    records: list[dict] = []

    def measure(x: np.ndarray, phase: str) -> None:
        recipe = from_unit(x)
        score = lab.run_experiment(**recipe)
        X.append(x)
        y.append(score)
        records.append(
            {**recipe, "measured": score, "true": true_quality(**recipe), "phase": phase}
        )

    # 1. A few space-filling experiments so the GP has something to learn from.
    for x in latin_hypercube(n_init, rng):
        measure(x, "init")

    # 2. Sequential BO.
    gp = make_gp(seed)
    while len(y) < budget:
        with warnings.catch_warnings():
            # Hyperparameters sometimes hit their bounds; harmless here.
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(np.array(X), np.array(y) / Y_SCALE)

        candidates = rng.uniform(0, 1, size=(n_candidates, 3))
        mu, sigma = gp.predict(candidates, return_std=True)  # on the 0..1 scale

        if acquisition == "ei":
            # Noise-aware "best so far": the best *predicted* value at points we
            # have measured, not the luckiest single measurement.
            best = float(np.max(gp.predict(np.array(X))))
            scores = expected_improvement(mu, sigma, best)
        else:
            scores = upper_confidence_bound(mu, sigma, kappa)

        measure(candidates[np.argmax(scores)], "bo")

    return records


def fit_gp_to_records(records: list[dict], seed: int | None = None) -> GaussianProcessRegressor:
    """
    Refit a GP to a finished campaign (used for plotting the GP's beliefs).
    Its predictions are on the 0..1 scale: multiply by Y_SCALE for scores.
    """
    X = np.array([to_unit(r["V_F"], r["frequency"], r["duty_cycle"]) for r in records])
    y = np.array([r["measured"] for r in records])
    gp = make_gp(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(X, y / Y_SCALE)
    return gp
