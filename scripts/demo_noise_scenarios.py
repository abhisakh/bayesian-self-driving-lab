"""
The three noise scenarios, tried on a SIMULATED lab whose noise depends on the
recipe (much noisier near the deposition onset: SD 3 -> 12).

  A  assumed noise          GP told "SD = 3" everywhere (steps 2-4 setting)
  B  measured noise (S1)    first 4 runs repeat a known recipe; their spread sets the GP noise
  C  repeat surprises (S2)  a result > 2 SD above the previous best is measured again
  D  per-sample noise (S3)  every sample scored on 4 SEM fields; each gets its own SD

All with Expected Improvement, budget 30, fresh seeds 300-319.
This shows the MECHANISMS working; with 20 seeds, small differences between
scenarios are not meaningful.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from bsdl.bo import REFERENCE_RECIPE, run_bo
from bsdl.evaluate import optimum_quality, pick_quality_curve
from bsdl.simulator import SimulatedLab, noise_sd_at

ROOT = Path(__file__).resolve().parents[1]
# Seeds 200-219 were used to find a flaw in the first 'repeat surprises' rule;
# these numbers use fresh seeds.
SEEDS, BUDGET = range(300, 320), 30
SCENARIOS = {
    "A  assumed noise (SD=3)": {},
    "B  measured from 4 repeats": {"noise_mode": "measured"},
    "C  repeat surprises": {"repeat_surprises": True},
    "D  per-sample SD (4 SEM fields)": {"noise_mode": "per_point"},
}

target = 0.95 * optimum_quality()
rows, noise_estimates = [], []
for name, kwargs in SCENARIOS.items():
    for seed in SEEDS:
        recs = run_bo(SimulatedLab(seed=seed, heteroscedastic=True), BUDGET, seed=seed, **kwargs)
        curve = pick_quality_curve(recs, BUDGET)
        hit = np.nonzero(curve >= target)[0]
        rows.append({
            "scenario": name, "seed": seed, "final_pick": curve[-1],
            "reached": len(hit) > 0, "first_hit": hit[0] + 1 if len(hit) else np.nan,
            "n_repeats": sum(r["phase"] == "repeat" for r in recs),
        })
        if kwargs.get("noise_mode") == "measured":
            reps = [r["measured"] for r in recs if r["phase"] == "noise"]
            noise_estimates.append(np.std(reps, ddof=1))

df = pd.DataFrame(rows)
summary = df.groupby("scenario", sort=False).agg(
    reached=("reached", lambda s: f"{s.sum()}/{len(s)}"),
    median_experiments=("first_hit", "median"),
    final_pick_median=("final_pick", "median"),
    final_pick_worst=("final_pick", "min"),
    repeats_per_run=("n_repeats", "mean"),
).round(1)
(ROOT / "results").mkdir(exist_ok=True)
summary.to_csv(ROOT / "results" / "noise_scenarios.csv")
print(f"Heteroscedastic simulated lab, target {target:.1f}, {len(SEEDS)} seeds, budget {BUDGET}\n")
print(summary.to_string())

true_sd = float(noise_sd_at(REFERENCE_RECIPE["V_F"], heteroscedastic=True))
print(f"\nScenario B: noise SD estimated from 4 repeats at {REFERENCE_RECIPE}:")
print(f"  true SD there {true_sd:.1f}; estimates: median {np.median(noise_estimates):.1f}, "
      f"range {np.min(noise_estimates):.1f}-{np.max(noise_estimates):.1f}")
