"""Plot the noise-free simulated landscape: V_F vs frequency at 20 % duty cycle."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bsdl.simulator import BOUNDS, V_HER, V_ONSET, true_quality

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)

V = np.linspace(*BOUNDS["V_F"], 300)
f = np.logspace(np.log10(BOUNDS["frequency"][0]), np.log10(BOUNDS["frequency"][1]), 300)
VV, FF = np.meshgrid(V, f)
Q = true_quality(VV, FF, 0.2)

fig, ax = plt.subplots(figsize=(7, 4.5))
mesh = ax.pcolormesh(VV, FF, Q, cmap="Blues", shading="auto", vmin=0, vmax=100)
ax.contour(VV, FF, Q, levels=[50, 90], colors="#333333", linewidths=0.8)
ax.axvline(V_ONSET, color="#555555", ls="--", lw=1)
ax.axvline(V_HER, color="#555555", ls=":", lw=1)
ax.text(V_ONSET + 0.01, 300, "Cu onset\n(no deposition →)", fontsize=8, color="#333333")
ax.text(V_HER - 0.045, 300, "side\nreactions", fontsize=8, color="#333333", ha="right")
ax.plot(-0.85, 33, marker="x", color="#B00020", ms=9, mew=2)
ax.annotate(
    "paper recipe\n(−0.85 V, 33 Hz)",
    xy=(-0.85, 33),
    xytext=(-0.62, 9),
    fontsize=8,
    color="#333333",
    arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.8},
)
ax.set_yscale("log")
ax.set_xlabel("Forward potential V_F (V vs Ag/AgCl)")
ax.set_ylabel("Pulse frequency (Hz)")
ax.set_title("SIMULATED nanowire quality at 20 % duty cycle (noise-free)")
fig.colorbar(mesh, ax=ax, label="Quality score (0–100)")
fig.tight_layout()
fig.savefig(OUT / "landscape_VF_freq.png", dpi=150)
print(f"saved {OUT / 'landscape_VF_freq.png'}")
