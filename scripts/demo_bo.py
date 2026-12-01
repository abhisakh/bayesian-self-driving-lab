"""Run one BO campaign and print what happened, experiment by experiment."""

from bsdl.bo import run_bo
from bsdl.simulator import SimulatedLab, find_true_optimum

SEED = 7
opt = find_true_optimum()
print(
    f"True optimum (hidden from BO): V_F={opt['V_F']:.3f} V, "
    f"f={opt['frequency']:.1f} Hz, duty={opt['duty_cycle']:.2f}, quality={opt['quality']:.1f}\n"
)

records = run_bo(SimulatedLab(seed=SEED), budget=30, n_init=5, acquisition="ei", seed=SEED)

print(f"{'#':>3} {'phase':5} {'V_F':>7} {'f (Hz)':>7} {'duty':>5} {'measured':>9} {'true':>6}")
best_true = 0.0
for i, r in enumerate(records, 1):
    best_true = max(best_true, r["true"])
    print(
        f"{i:>3} {r['phase']:5} {r['V_F']:7.3f} {r['frequency']:7.1f} {r['duty_cycle']:5.2f} "
        f"{r['measured']:9.1f} {r['true']:6.1f}"
    )
print(f"\nBest true quality reached in 30 experiments: {best_true:.1f} / {opt['quality']:.1f}")
