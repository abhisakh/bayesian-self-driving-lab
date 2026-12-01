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

from bsdl.space import BOUNDS  # shared with the real-lab tools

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

# Optional "heteroscedastic" lab: noise that depends on the recipe. Assumed:
# near the deposition onset, wire growth is erratic, so repeat samples scatter
# much more (SD up to NOISE_SD + EXTRA_NOISE_AT_ONSET) than elsewhere.
EXTRA_NOISE_AT_ONSET = 9.0
ONSET_NOISE_WIDTH = 0.06  # V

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
    "measured scores are clipped to 0..100 (the score is defined on that scale).",
    "One experiment at a time, each costs one unit of budget, no failed runs.",
    "Optional heteroscedastic mode (off by default): noise SD rises from "
    f"{NOISE_SD} to {NOISE_SD + EXTRA_NOISE_AT_ONSET} near the deposition onset.",
    "Optional per-sample uncertainty: a sample is scored on several SEM fields of "
    "view; the spread between fields gives that sample's own standard error.",
]


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Smooth step from 0 (x very negative) to 1 (x very positive)."""
    return 1.0 / (1.0 + np.exp(-x))


def best_potential(duty_cycle: float | np.ndarray) -> float | np.ndarray:
    """Best forward potential for a given duty cycle (the assumed interaction)."""
    return V_OPT_AT_20PCT + V_OPT_DUTY_SLOPE * (duty_cycle - DUTY_OPT)


def quality_factors(V_F, frequency, duty_cycle) -> dict[str, np.ndarray]:
    """
    The five factors (each between 0 and 1) whose product is the true quality.
    Exposed separately so the README figure can show each one.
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

    return {
        "deposits": deposits,
        "no_side_reactions": no_side_reactions,
        "good_V": good_V,
        "good_f": good_f,
        "good_duty": good_duty,
    }


def noise_sd_at(V_F, heteroscedastic: bool = False):
    """Measurement-noise SD (score units) at a given potential."""
    if not heteroscedastic:
        return NOISE_SD
    return NOISE_SD + EXTRA_NOISE_AT_ONSET * np.exp(
        -0.5 * ((np.asarray(V_F, dtype=float) - V_ONSET) / ONSET_NOISE_WIDTH) ** 2
    )


def true_quality(V_F, frequency, duty_cycle):
    """
    Noise-free 'true' quality. A real lab never lets you see this; we use it
    only to evaluate how well each search method did.

    Works on scalars or on numpy arrays of equal shape (handy for plotting maps).

    Built as a product of factors, each between 0 and 1:
        quality = 100 * deposits * no_side_reactions * good_V * good_f * good_duty
    A product means one bad knob ruins the result, which is how a recipe behaves.
    """
    fac = quality_factors(V_F, frequency, duty_cycle)
    quality = (
        MAX_SCORE
        * fac["deposits"]
        * fac["no_side_reactions"]
        * fac["good_V"]
        * fac["good_f"]
        * fac["good_duty"]
    )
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
    heteroscedastic=True makes the noise larger near the deposition onset.
    """

    seed: int | None = None
    heteroscedastic: bool = False
    history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    @property
    def n_experiments(self) -> int:
        """Experiments run so far (= budget spent)."""
        return len(self.history)

    def _check(self, V_F: float, frequency: float, duty_cycle: float) -> None:
        _check_in_bounds("V_F", V_F)
        _check_in_bounds("frequency", frequency)
        _check_in_bounds("duty_cycle", duty_cycle)

    def run_experiment(self, V_F: float, frequency: float, duty_cycle: float) -> float:
        """Run ONE experiment and return the measured (noisy) quality score."""
        self._check(V_F, frequency, duty_cycle)
        truth = true_quality(V_F, frequency, duty_cycle)
        sd = float(noise_sd_at(V_F, self.heteroscedastic))
        measured = float(np.clip(truth + self._rng.normal(0.0, sd), 0.0, MAX_SCORE))
        self.history.append(
            {"V_F": V_F, "frequency": frequency, "duty_cycle": duty_cycle, "measured": measured}
        )
        return measured

    def run_experiment_fields(
        self, V_F: float, frequency: float, duty_cycle: float, n_fields: int = 4
    ) -> tuple[float, float]:
        """
        Run ONE experiment (one sample) but score it on `n_fields` SEM fields of
        view, like an operator imaging several spots of the same electrode.

        Returns (score, score_sd): the mean over fields and its standard error
        (std between fields / sqrt(n_fields)). The field noise is scaled so that
        the mean has the same noise as run_experiment(); the difference is that
        you now also get an ESTIMATE of that noise for this particular sample.
        """
        if n_fields < 2:
            raise ValueError("need at least 2 fields to estimate a spread")
        self._check(V_F, frequency, duty_cycle)
        truth = true_quality(V_F, frequency, duty_cycle)
        sd = float(noise_sd_at(V_F, self.heteroscedastic))
        fields = np.clip(truth + self._rng.normal(0.0, sd * np.sqrt(n_fields), n_fields), 0.0, MAX_SCORE)
        score = float(fields.mean())
        score_sd = float(fields.std(ddof=1) / np.sqrt(n_fields))
        self.history.append(
            {
                "V_F": V_F,
                "frequency": frequency,
                "duty_cycle": duty_cycle,
                "measured": score,
                "measured_sd": score_sd,
            }
        )
        return score, score_sd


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
