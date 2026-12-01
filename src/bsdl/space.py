"""
The search space: which knobs exist and their allowed ranges.

Used by BOTH the simulator and the real-lab tools. For a real campaign, edit
these ranges to match what your robot / potentiostat may safely do.
"""

BOUNDS: dict[str, tuple[float, float]] = {
    "V_F": (-1.0, -0.3),  # forward potential, volts vs Ag/AgCl (range explored in the paper)
    "frequency": (5.0, 500.0),  # pulse frequency, Hz (range explored in the paper)
    "duty_cycle": (0.05, 0.5),  # fraction of each period at V_F (assumed range; paper used 0.2)
}

KNOBS = list(BOUNDS)
