"""
Real-lab helper: read your experiment log and suggest the next recipe.

    python scripts/suggest_next.py examples/example_lab_log.csv
    python scripts/suggest_next.py my_log.csv --acq ucb --noise-sd 4
    python scripts/suggest_next.py new_log.csv --init 5     # no data yet: plan a starting design

The script only SUGGESTS. A person checks the recipe, runs it on the robot,
scores the sample, and adds a row to the CSV. Then run the script again.
"""

import argparse
from pathlib import Path

import numpy as np

from bsdl.bo import Y_SCALE, fit_gp, from_unit, latin_hypercube, suggest_next
from bsdl.lab_data import load_experiments, to_training_data


def fmt(recipe: dict) -> str:
    return (
        f"V_F = {recipe['V_F']:+.3f} V, frequency = {recipe['frequency']:.1f} Hz, "
        f"duty cycle = {recipe['duty_cycle']:.2f}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("log", type=Path, help="experiment log CSV")
    p.add_argument("--acq", choices=["ei", "ucb"], default="ei", help="acquisition function")
    p.add_argument("--noise-sd", type=float, default=None, help="override noise SD (score units)")
    p.add_argument("--init", type=int, default=5,
                   help="if fewer usable rows than this, suggest a space-filling start design")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    n_rows = 0
    if args.log.exists():
        df = load_experiments(args.log)
        n_rows = int((df["status"] == "ok").sum())
        n_failed = int((df["status"] != "ok").sum())
        print(f"Read {len(df)} rows from {args.log}: {n_rows} usable, {n_failed} failed/ignored.")

    if n_rows < args.init:
        print(f"\nFewer than {args.init} usable samples: start with a space-filling design.")
        print("Run these recipes (any order), score them, add them to the log:\n")
        for i, x in enumerate(latin_hypercube(args.init - n_rows, rng), 1):
            print(f"  {i}. {fmt(from_unit(x))}")
        return

    data = to_training_data(df, noise_sd=args.noise_sd)
    gp = fit_gp(data.X, data.scores, args.seed, noise_sd=data.noise_sd, point_sd=data.point_sd)
    print(f"Noise model: {data.noise_source}; typical SD = {data.noise_sd:.1f} points.")
    print(f"Fitted kernel: {gp.kernel_}")

    # Best recipe so far = highest PREDICTED quality among measured recipes
    # (averages repeats and neighbours; not fooled by one lucky measurement).
    mu_meas, sd_meas = gp.predict(data.X, return_std=True)
    i_best = int(np.argmax(mu_meas))
    best = data.table.iloc[i_best]
    print("\nBest recipe so far (by the model):")
    print(f"  {fmt(best)}")
    same = (data.table[["V_F", "frequency", "duty_cycle"]] == best[["V_F", "frequency", "duty_cycle"]]).all(axis=1)
    measured = data.table.loc[same, "score"]
    print(f"  measured {measured.mean():.1f} (mean of {len(measured)} sample(s)); model estimate "
          f"{mu_meas[i_best] * Y_SCALE:.1f} ± {sd_meas[i_best] * Y_SCALE:.1f}")

    x_next = suggest_next(gp, data.X, rng, acquisition=args.acq)
    mu, sd = gp.predict(x_next[None, :], return_std=True)
    print(f"\nSuggested next experiment ({args.acq.upper()}):")
    print(f"  {fmt(from_unit(x_next))}")
    print(f"  model expects {mu[0] * Y_SCALE:.1f} ± {sd[0] * Y_SCALE:.1f}")
    print("\nCheck it is safe and sensible, run it, then add a row to the log.")


if __name__ == "__main__":
    main()
