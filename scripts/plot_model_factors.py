"""
README figure: how the SIMULATED quality score is built.

  A  the three potential factors and their product (at 20 % duty cycle)
  B  the frequency factor (log axis)
  C  the duty-cycle factor
  D  the combined score map, V_F vs frequency, at 20 % duty cycle

Every curve is computed by calling the simulator itself, so the figure can
never drift away from the code.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bsdl.simulator import (
    BOUNDS,
    DUTY_OPT,
    V_HER,
    V_ONSET,
    find_true_optimum,
    quality_factors,
    true_quality,
)

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)

F_PAPER, V_PAPER = 33.0, -0.85
GRAY, INK = "#555555", "#222222"
C_DEP, C_SIDE, C_GOODV, C_PROD = "#2a6fdb", "#9b4dca", "#e07b00", INK
C_F, C_D = "#2e8b57", "#c9a400"

V = np.linspace(*BOUNDS["V_F"], 600)
f = np.logspace(*np.log10(BOUNDS["frequency"]), 600)
d = np.linspace(*BOUNDS["duty_cycle"], 600)

fig = plt.figure(figsize=(13, 8))
grid = fig.add_gridspec(3, 2, width_ratios=[1, 1.15], hspace=0.6, wspace=0.25)
axA, axB, axC = (fig.add_subplot(grid[i, 0]) for i in range(3))
axD = fig.add_subplot(grid[:, 1])


def mark_potentials(ax):
    ax.axvline(V_ONSET, color=GRAY, ls="--", lw=1)
    ax.axvline(V_HER, color=GRAY, ls=":", lw=1)
    ax.text(V_ONSET + 0.008, 0.72, f"Cu onset ({V_ONSET} V)", fontsize=8, color=INK)
    ax.text(V_HER + 0.006, 0.04, f"side reactions\n({V_HER} V)", fontsize=7.5, color=INK)


# --- A: potential factors -------------------------------------------------
fac = quality_factors(V, F_PAPER, DUTY_OPT)
product_V = fac["deposits"] * fac["no_side_reactions"] * fac["good_V"]
axA.plot(V, fac["deposits"], color=C_DEP, lw=2, label="deposits (on below onset)")
axA.plot(V, fac["no_side_reactions"], color=C_SIDE, lw=2, label="no_side_reactions")
axA.plot(V, fac["good_V"], color=C_GOODV, lw=2, label="good_V (Gaussian)")
axA.plot(V, product_V, color=C_PROD, lw=2.5, label="product of the three")
mark_potentials(axA)
axA.set(xlim=BOUNDS["V_F"], ylim=(-0.03, 1.08), xlabel="Forward potential V_F (V)",
        ylabel="factor (0–1)", title="A  Potential factors (at 20 % duty)")
axA.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(0.6, 0.3), frameon=False)

# --- B: frequency factor --------------------------------------------------
axB.plot(f, quality_factors(V_PAPER, f, DUTY_OPT)["good_f"], color=C_F, lw=2)
axB.axvline(F_PAPER, color=GRAY, ls="--", lw=1)
axB.text(F_PAPER * 1.08, 0.1, "33 Hz", fontsize=8, color=INK)
axB.set_xscale("log")
axB.set(xlim=BOUNDS["frequency"], ylim=(-0.03, 1.08), xlabel="Pulse frequency (Hz, log scale)",
        ylabel="factor (0–1)", title="B  Frequency factor good_f (Gaussian in log10 f)")

# --- C: duty-cycle factor -------------------------------------------------
axC.plot(d, quality_factors(V_PAPER, F_PAPER, d)["good_duty"], color=C_D, lw=2)
axC.axvline(DUTY_OPT, color=GRAY, ls="--", lw=1)
axC.text(DUTY_OPT + 0.008, 0.1, "20 % (used in D)", fontsize=8, color=INK)
axC.set(xlim=BOUNDS["duty_cycle"], ylim=(-0.03, 1.08), xlabel="Duty cycle",
        ylabel="factor (0–1)", title="C  Duty-cycle factor good_duty (Gaussian)")

# --- D: combined map ------------------------------------------------------
VV, FF = np.meshgrid(V, f)
Q = true_quality(VV, FF, DUTY_OPT)
mesh = axD.pcolormesh(VV, FF, Q, cmap="Blues", shading="auto", vmin=0, vmax=100)
cs = axD.contour(VV, FF, Q, levels=[20, 50, 80, 90], colors=INK, linewidths=0.8)
axD.clabel(cs, fmt="%d", fontsize=8)
axD.axvline(V_ONSET, color=GRAY, ls="--", lw=1)
axD.axvline(V_HER, color=GRAY, ls=":", lw=1)
axD.text(V_ONSET + 0.01, 400, "Cu onset", fontsize=8, color=INK)
axD.text(V_HER + 0.01, 400, "side\nreactions", fontsize=8, color=INK)
paper_q = true_quality(V_PAPER, F_PAPER, DUTY_OPT)
axD.plot(V_PAPER, F_PAPER, marker="x", color="#B00020", ms=10, mew=2.5)
axD.annotate(f"paper recipe\n({V_PAPER} V, {F_PAPER:.0f} Hz, 20 %)\nscore ≈ {paper_q:.0f}",
             xy=(V_PAPER, F_PAPER), xytext=(-0.6, 9), fontsize=8.5, color=INK,
             arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.8})
axD.set_yscale("log")
axD.set(xlabel="Forward potential V_F (V vs Ag/AgCl)", ylabel="Pulse frequency (Hz, log scale)",
        title="D  Combined SIMULATED quality at 20 % duty (noise-free)")
fig.colorbar(mesh, ax=axD, label="Quality score (0–100)", fraction=0.05)

opt = find_true_optimum()
fig.suptitle(
    "Simulated lab:  score = 100 × deposits × no_side_reactions × good_V × good_f × good_duty"
    f"     (grid optimum {opt['quality']:.1f})",
    fontsize=12,
)
fig.savefig(OUT / "model_factors.png", dpi=150, bbox_inches="tight")
print(f"saved {OUT / 'model_factors.png'}")
