"""
Simulated pulse-electrodeposition "lab".

THIS IS A SIMULATION. It is not a physical model fitted to data. It is a
hand-built test function whose *shape* is motivated by the experiment in

    A. Sarma et al., "Electrodeposition of nanowires of a high copper content
    thiourea precursor of copper sulfide", RSC Advances 9, 31900 (2019),
    DOI 10.1039/c9ra04293h

so that a Bayesian-optimization loop has a realistic-looking problem to solve:
three knobs, a hard "nothing happens" region, one good region, and noisy
measurements. Every number below is an ASSUMPTION and is listed in
`ASSUMPTIONS` so it can be printed in the README.

Inputs (the three knobs of the pulse train, reverse potential fixed at 0 V):
    V_F        forward (deposition) potential in volts, -1.0 ... -0.3 V
    frequency  pulse frequency in Hz, 5 ... 500 Hz
    duty_cycle fraction of each period spent at V_F, 0.05 ... 0.5

Output:
    a noisy "nanowire quality" score, roughly 0 (nothing useful) to 100 (best).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Search space: the allowed range of each knob.
# ---------------------------------------------------------------------------
BOUNDS: dict[str, tuple[float, float]] = {
    "V_F": (-1.0, -0.3),  # volts vs Ag/AgCl, range explored in the paper
    "frequency": (5.0, 500.0),  # Hz, range explored in the paper
    "duty_cycle": (0.05, 0.5),  # assumed range (paper used 20 %)
}

# ---------------------------------------------------------------------------
# Model parameters. Change these and you change the "physics" of the toy lab.
# ---------------------------------------------------------------------------
V_ONSET = -0.68  # V. Cu deposition peak seen in cyclic voltammetry (paper).
ONSET_WIDTH = 0.03  # V. How sharply deposition switches on below V_ONSET.

V_OPT_AT_20PCT = -0.85  # V. Best V_F at 20 % duty cycle (paper's final recipe).
V_OPT_DUTY_SLOPE = 0.5  # V per unit duty cycle (assumed interaction, see below).
V_WIDTH = 0.08  # V. How quickly quality drops away from the best V_F.

V_HER = -0.95  # V. Assumed onset of strong side reactions (e.g. H2 evolution).
HER_WIDTH = 0.03  # V. Sharpness of that penalty.

LOG10_F_OPT = np.log10(33.0)  # Best frequency 33 Hz (paper's final recipe).
LOG10_F_WIDTH = 0.35  # decades. Width of the good frequency window.

DUTY_OPT = 0.20  # Best duty cycle (paper's final recipe).
DUTY_WIDTH = 0.10  # Width of the good duty-cycle window.

MAX_SCORE = 100.0
NOISE_SD = 3.0  # Measurement noise (standard deviation, in score units).

ASSUMPTIONS = [
    "The objective is a hand-built function, NOT a model fitted to measured data.",
    f"No deposition above about {V_ONSET} V (smooth switch-on, width {ONSET_WIDTH} V), "
    "motivated by the Cu reduction peak in the paper's cyclic voltammetry.",
    f"Too negative a potential is penalised below about {V_HER} V (assumed side "
    "reactions such as hydrogen evolution that spoil wire growth).",
    f"The best region is placed BY CONSTRUCTION near the paper's hand-tuned recipe "
    f"(V_F = {V_OPT_AT_20PCT} V, 33 Hz, 20 % duty). BO finding it therefore does not "
    "'validate' the paper; it only shows BO can find a known optimum efficiently.",
    f"Frequency matters on a log scale: good window centred at 33 Hz, width "
    f"{LOG10_F_WIDTH} decades.",
    "Assumed interaction: a longer duty cycle delivers more charge per pulse, so the "
    f"best V_F becomes slightly less negative ({V_OPT_DUTY_SLOPE} V per unit duty cycle).",
    f"Each measurement has Gaussian noise with standard deviation {NOISE_SD}; "
    "measured scores are clipped at 0 (a quality score cannot be negative).",
    "One experiment at a time, each costs one unit of budget, no failed runs.",
]


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Smooth step from 0 (x very negative) to 1 (x very positive)."""
    return 1.0 / (1.0 + np.exp(-x))


def best_potential(duty_cycle: float | np.ndarray) -> float | np.ndarray:
    """Best forward potential for a given duty cycle (the assumed interaction)."""
    return V_OPT_AT_20PCT + V_OPT_DUTY_SLOPE * (duty_cycle - DUTY_OPT)


def true_quality(V_F, frequency, duty_cycle):
    """
    Noise-free 'true' quality. A real lab never lets you see this; we use it
    only to evaluate how well each search method did.

    Works on scalars or on numpy arrays of equal shape (handy for plotting maps).

    Built as a product of factors, each between 0 and 1:
        quality = 100 * deposits * no_side_reactions * good_V * good_f * good_duty
    A product means one bad knob ruins the result, which is how a recipe behaves.
    """
    V_F = np.asarray(V_F, dtype=float)
    frequency = np.asarray(frequency, dtype=float)
    duty_cycle = np.asarray(duty_cycle, dtype=float)

    # 1. Does copper deposit at all? ~0 above the onset, ~1 well below it.
    deposits = _sigmoid((V_ONSET - V_F) / ONSET_WIDTH)

    # 2. Penalty when the potential is so negative that side reactions dominate.
    no_side_reactions = _sigmoid((V_F - V_HER) / HER_WIDTH)

    # 3. Within the working window, a preferred potential (depends on duty cycle).
    good_V = np.exp(-0.5 * ((V_F - best_potential(duty_cycle)) / V_WIDTH) ** 2)

    # 4. Preferred pulse frequency, judged on a log scale.
    good_f = np.exp(-0.5 * ((np.log10(frequency) - LOG10_F_OPT) / LOG10_F_WIDTH) ** 2)

    # 5. Preferred duty cycle.
    good_duty = np.exp(-0.5 * ((duty_cycle - DUTY_OPT) / DUTY_WIDTH) ** 2)

    quality = MAX_SCORE * deposits * no_side_reactions * good_V * good_f * good_duty
    return quality if quality.ndim else float(quality)


def _check_in_bounds(name: str, value: float) -> None:
    low, high = BOUNDS[name]
    if not (low <= value <= high):
        raise ValueError(f"{name}={value} is outside the allowed range [{low}, {high}]")


@dataclass
class SimulatedLab:
    """
    A pretend robot. It runs one experiment at a time, adds measurement noise,
    and keeps a log so we can count how many experiments a method used.

    Give it a seed so that every run is reproducible.
    """

    seed: int | None = None
    noise_sd: float = NOISE_SD
    history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    @property
    def n_experiments(self) -> int:
        """Experiments run so far (= budget spent)."""
        return len(self.history)

    def run_experiment(self, V_F: float, frequency: float, duty_cycle: float) -> float:
        """Run ONE experiment and return the measured (noisy) quality score."""
        _check_in_bounds("V_F", V_F)
        _check_in_bounds("frequency", frequency)
        _check_in_bounds("duty_cycle", duty_cycle)

        truth = true_quality(V_F, frequency, duty_cycle)
        measured = max(0.0, truth + self._rng.normal(0.0, self.noise_sd))

        self.history.append(
            {
                "V_F": V_F,
                "frequency": frequency,
                "duty_cycle": duty_cycle,
                "measured": measured,
            }
        )
        return measured


def find_true_optimum(n_grid: int = 61) -> dict:
    """
    Brute-force the noise-free optimum on a fine grid. Only possible because
    the lab is simulated; used as the reference for '95 % of optimum'.
    """
    V = np.linspace(*BOUNDS["V_F"], n_grid)
    f = np.logspace(np.log10(BOUNDS["frequency"][0]), np.log10(BOUNDS["frequency"][1]), n_grid)
    d = np.linspace(*BOUNDS["duty_cycle"], n_grid)
    VV, FF, DD = np.meshgrid(V, f, d, indexing="ij")
    Q = true_quality(VV, FF, DD)
    i = np.unravel_index(np.argmax(Q), Q.shape)
    return {
        "V_F": float(VV[i]),
        "frequency": float(FF[i]),
        "duty_cycle": float(DD[i]),
        "quality": float(Q[i]),
    }
