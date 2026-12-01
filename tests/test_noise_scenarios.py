"""Tests for the three ways measurement noise can enter the model."""

import numpy as np
import pytest

from bsdl.bo import (
    KNOWN_NOISE_SD,
    MIN_POINT_SD,
    fit_gp,
    make_gp,
    pooled_sd,
    run_bo,
    to_unit,
)
from bsdl.simulator import NOISE_SD, V_ONSET, SimulatedLab, noise_sd_at

# --- simulator noise options --------------------------------------------------


def test_heteroscedastic_noise_is_largest_at_onset():
    assert noise_sd_at(V_ONSET, heteroscedastic=False) == NOISE_SD
    assert noise_sd_at(V_ONSET, heteroscedastic=True) > 3 * NOISE_SD
    assert noise_sd_at(-0.95, heteroscedastic=True) == pytest.approx(NOISE_SD, abs=0.1)


def test_sem_fields_give_score_and_its_standard_error():
    lab = SimulatedLab(seed=0)
    pairs = [lab.run_experiment_fields(-0.85, 33, 0.2, n_fields=4) for _ in range(300)]
    scores = np.array([p[0] for p in pairs])
    sds = np.array([p[1] for p in pairs])
    assert lab.n_experiments == 300  # several fields = still ONE sample each
    # The reported per-sample SDs should match the real scatter of the scores.
    assert np.mean(sds) == pytest.approx(np.std(scores), rel=0.2)


def test_sem_fields_need_two_fields():
    with pytest.raises(ValueError):
        SimulatedLab(seed=0).run_experiment_fields(-0.85, 33, 0.2, n_fields=1)


# --- scenario 1: noise measured from repeats ----------------------------------


def test_pooled_sd_matches_textbook_formula():
    a, b = [1.0, 3.0], [10.0, 12.0, 14.0]
    expected = np.sqrt((1 * np.var(a, ddof=1) + 2 * np.var(b, ddof=1)) / 3)
    assert pooled_sd([a, b, [5.0]]) == pytest.approx(expected)


def test_pooled_sd_needs_repeats():
    with pytest.raises(ValueError):
        pooled_sd([[1.0], [2.0]])


def test_measured_noise_goes_into_white_kernel():
    gp = make_gp(noise_sd=6.0)
    assert gp.kernel.k2.noise_level == pytest.approx((6.0 / 100) ** 2)


def test_bo_measured_mode_starts_with_repeats():
    records = run_bo(
        SimulatedLab(seed=0), budget=12, noise_mode="measured", n_noise_repeats=3,
        seed=0, n_candidates=300,
    )
    assert len(records) == 12
    phases = [r["phase"] for r in records]
    assert phases[:3] == ["noise"] * 3 and phases[3:8] == ["init"] * 5
    assert len({(r["V_F"], r["frequency"]) for r in records[:3]}) == 1  # same recipe


# --- scenario 2: repeats are just extra rows ------------------------------------


def test_gp_averages_repeated_recipe():
    x = to_unit(-0.8, 50, 0.3)
    X = np.array([x, x, to_unit(-0.5, 10, 0.1)])
    gp = fit_gp(X, np.array([40.0, 30.0, 0.0]), seed=0)
    assert gp.predict(x[None, :])[0] * 100 == pytest.approx(35, abs=5)


def test_bo_repeat_surprises_spends_budget_on_repeats():
    records = run_bo(SimulatedLab(seed=3), budget=30, repeat_surprises=True, seed=3)
    assert len(records) == 30
    for i, r in enumerate(records):
        if r["phase"] == "repeat":  # a repeat re-measures the experiment just before it
            prev = records[i - 1]
            assert (r["V_F"], r["frequency"], r["duty_cycle"]) == (
                prev["V_F"], prev["frequency"], prev["duty_cycle"])


# --- scenario 3: per-point noise ---------------------------------------------------


def test_per_point_noise_goes_into_alpha():
    gp = make_gp(point_sd=np.array([3.0, 12.0, 0.0]))
    assert gp.alpha == pytest.approx((np.array([3.0, 12.0, MIN_POINT_SD]) / 100) ** 2)
    assert "WhiteKernel" not in str(gp.kernel)


def test_noisy_point_pulls_the_gp_less():
    x = to_unit(-0.8, 50, 0.3)
    X = np.array([x])
    quiet = fit_gp(X, np.array([60.0]), seed=0, point_sd=np.array([1.0]))
    noisy = fit_gp(X, np.array([60.0]), seed=0, point_sd=np.array([30.0]))
    assert quiet.predict(X)[0] > noisy.predict(X)[0]


def test_bo_per_point_mode_records_sd():
    records = run_bo(SimulatedLab(seed=1, heteroscedastic=True), budget=8,
                     noise_mode="per_point", seed=1, n_candidates=300)
    assert all(r["measured_sd"] is not None and r["measured_sd"] >= 0 for r in records)


def test_default_noise_unchanged():
    assert KNOWN_NOISE_SD == NOISE_SD


def test_bad_noise_mode_rejected():
    with pytest.raises(ValueError):
        run_bo(SimulatedLab(seed=0), noise_mode="psychic")
