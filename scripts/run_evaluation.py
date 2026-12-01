"""
Step 4: compare BO (EI, UCB), random and grid search over many seeds.

Outputs (in results/ and figures/):
  results/curves.csv                 every method x seed x experiment
  results/reach_95pct.csv            experiments needed to reach 95 % of optimum
  figures/comparison_curves.png      true quality of the pick vs experiments
  figures/gp_map.png                 GP mean / uncertainty after one BO campaign
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bsdl.bo import Y_SCALE, fit_gp_to_records, run_bo, to_unit
from bsdl.evaluate import METHODS, experiments_to_reach, optimum_quality, run_comparison
from bsdl.simulator import BOUNDS, DUTY_OPT, V_HER, V_ONSET, SimulatedLab, true_quality

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "figures").mkdir(exist_ok=True)

N_SEEDS, BUDGET = 30, 30
# Seeds 0-29 were used while developing/debugging BO; the reported evaluation
# uses fresh seeds so the method was not tuned on the numbers we report.
FIRST_SEED = 100
INK, GRAY = "#222222", "#666666"
STYLE = {  # colour + line style, so methods are distinguishable without colour too
    "BO (EI)": ("#257de0", "-"),
    "BO (UCB, κ=2)": ("#f47230", "--"),
    "Random search": ("#00b894", "-."),
    "Grid search": ("#f2a600", ":"),
}

# ---------------------------------------------------------------------------
# 1. Many-seed comparison
# ---------------------------------------------------------------------------
print(f"Running {len(METHODS)} methods x {N_SEEDS} seeds ({FIRST_SEED}-{FIRST_SEED + N_SEEDS - 1}) x {BUDGET} experiments ...")
curves = run_comparison(N_SEEDS, BUDGET, FIRST_SEED)
curves.to_csv(ROOT / "results" / "curves.csv", index=False)

q_opt = optimum_quality()
target = 0.95 * q_opt
reach = experiments_to_reach(curves, target)
reach.to_csv(ROOT / "results" / "reach_95pct.csv", index=False)
print(f"\nOptimum {q_opt:.1f}; target (95 %) {target:.1f}")
print(reach.to_string(index=False))

final = curves[curves["experiment"] == BUDGET].groupby("method", sort=False)["pick_true"]
print("\nTrue quality of the final pick after", BUDGET, "experiments:")
print(final.describe()[["mean", "25%", "50%", "75%", "min"]].round(1).to_string())

fig, ax = plt.subplots(figsize=(8.5, 5))
for name, g in curves.groupby("method", sort=False):
    stats = g.groupby("experiment")["pick_true"]
    x = stats.median().index
    colour, ls = STYLE[name]
    ax.fill_between(x, stats.quantile(0.25), stats.quantile(0.75), color=colour, alpha=0.15, lw=0)
    ax.plot(x, stats.median(), color=colour, ls=ls, lw=2, label=name)
ax.axhline(target, color=GRAY, lw=1, ls=(0, (2, 2)))
ax.text(1, target + 1.5, f"95 % of optimum ({target:.1f})", fontsize=8, color=INK)
ax.axvline(5.5, color=GRAY, lw=0.8)
ax.text(5.7, 3, "BO starts after 5 space-filling\ninitial experiments", fontsize=8, color=INK)
ax.set(
    xlim=(1, BUDGET),
    ylim=(0, 100),
    xlabel="Number of experiments",
    ylabel="True quality of the recipe you would pick",
    title=f"SIMULATED lab, {N_SEEDS} seeds: median (line) and 25–75 % range (band)",
)
ax.legend(loc="center right", frameon=False, fontsize=9, bbox_to_anchor=(1.0, 0.35))
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "comparison_curves.png", dpi=150, bbox_inches="tight")

# ---------------------------------------------------------------------------
# 2. What did the GP believe after one BO campaign?  (slice at 20 % duty)
# ---------------------------------------------------------------------------
SEED = FIRST_SEED
records = run_bo(SimulatedLab(seed=SEED), BUDGET, acquisition="ei", seed=SEED)
gp = fit_gp_to_records(records, seed=SEED)

V = np.linspace(*BOUNDS["V_F"], 150)
f = np.logspace(*np.log10(BOUNDS["frequency"]), 150)
VV, FF = np.meshgrid(V, f)
grid_unit = np.array([to_unit(v, fr, DUTY_OPT) for v, fr in zip(VV.ravel(), FF.ravel())])
mu, sigma = gp.predict(grid_unit, return_std=True)
mu, sigma = mu * Y_SCALE, sigma * Y_SCALE  # back to score units
panels = [
    (true_quality(VV, FF, DUTY_OPT), "Truth (hidden from BO)", "Blues", (0, 100)),
    (mu.reshape(VV.shape), "GP mean μ (what BO believes)", "Blues", (0, 100)),
    (sigma.reshape(VV.shape), "GP uncertainty σ", "Oranges", (0, None)),
]
pts_V = np.array([r["V_F"] for r in records])
pts_f = np.array([r["frequency"] for r in records])
is_init = np.array([r["phase"] == "init" for r in records])

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
for ax, (Z, title, cmap, (lo, hi)) in zip(axes, panels):
    mesh = ax.pcolormesh(VV, FF, Z, cmap=cmap, shading="auto", vmin=lo, vmax=hi)
    fig.colorbar(mesh, ax=ax, fraction=0.046)
    ax.axvline(V_ONSET, color=GRAY, ls="--", lw=0.8)
    ax.axvline(V_HER, color=GRAY, ls=":", lw=0.8)
    ax.scatter(pts_V[is_init], pts_f[is_init], marker="s", s=36, facecolor="white",
               edgecolor=INK, lw=1.2, label="space-filling start (5)", zorder=3)
    ax.scatter(pts_V[~is_init], pts_f[~is_init], marker="o", s=36, facecolor="#B00020",
               edgecolor="white", lw=1, label="chosen by BO (25)", zorder=3)
    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("V_F (V vs Ag/AgCl)")
axes[0].set_ylabel("Pulse frequency (Hz)")
axes[0].legend(loc="lower right", fontsize=8, framealpha=0.9)
fig.suptitle(
    f"One BO (EI) campaign, seed {SEED}: maps are a slice at 20 % duty; "
    "points are all 30 experiments projected onto this slice (their duty cycles vary)",
    fontsize=10,
)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "gp_map.png", dpi=150, bbox_inches="tight")
print("\nSaved figures/comparison_curves.png and figures/gp_map.png")
