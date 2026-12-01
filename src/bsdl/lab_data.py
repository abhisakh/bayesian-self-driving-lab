"""
Real-lab data: read your experiment log (a CSV) and turn it into what the GP needs.

One row = one sample (one deposition run). Columns:

  required
    V_F          forward potential actually applied, V vs Ag/AgCl
    frequency    pulse frequency, Hz
    duty_cycle   fraction of each period at V_F (0..1)
    score        your quality score for this sample, 0..100

  optional
    score_sd     uncertainty of THIS sample's score, same units (scenario 3),
                 e.g. standard error over several SEM fields of view
    status       "ok" (default) or "failed" (run aborted, no usable sample)
    sample_id, date, notes, ...   anything else is kept but ignored by the model

Repeats (scenario 2) are simply several rows with the same recipe.

Where each column ends up in the model:
    V_F, frequency, duty_cycle -> to_unit()          -> X  (GP inputs, unit cube)
    score                      -> / 100              -> y  (GP targets)
    score_sd                   -> make_gp(point_sd=) -> alpha (per-point noise)
    repeated recipes           -> pooled_sd()        -> WhiteKernel noise level
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bsdl.bo import KNOWN_NOISE_SD, MIN_POINT_SD, pooled_sd, to_unit
from bsdl.space import BOUNDS, KNOBS

REQUIRED = [*KNOBS, "score"]


@dataclass
class TrainingData:
    """Everything the GP needs, plus a note on where the noise level came from."""

    X: np.ndarray  # unit-cube inputs, one row per usable sample
    scores: np.ndarray  # 0..100
    point_sd: np.ndarray | None  # per-sample SD (scenario 3) or None
    noise_sd: float  # single noise SD used when point_sd is None
    noise_source: str  # human-readable explanation
    table: pd.DataFrame  # the usable rows, as read


def load_experiments(path: str | Path) -> pd.DataFrame:
    """Read and check an experiment log. Raises ValueError with a clear message."""
    df = pd.read_csv(path, comment="#")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing required column(s): {missing}")
    if "status" not in df.columns:
        df["status"] = "ok"
    df["status"] = df["status"].fillna("ok").astype(str).str.strip().str.lower()

    ok = df["status"] == "ok"
    for col in REQUIRED + (["score_sd"] if "score_sd" in df.columns else []):
        values = pd.to_numeric(df.loc[ok, col], errors="coerce")
        if col != "score_sd" and values.isna().any():
            rows = list(values[values.isna()].index + 2)  # +2: header line, 1-based
            raise ValueError(f"column '{col}' has missing/non-numeric values (CSV lines {rows})")
        df.loc[ok, col] = values
    for knob, (lo, hi) in BOUNDS.items():
        bad = ok & ((df[knob] < lo) | (df[knob] > hi))
        if bad.any():
            raise ValueError(
                f"{knob} outside the search space [{lo}, {hi}] in CSV lines "
                f"{list(df.index[bad] + 2)}. Fix the data or widen BOUNDS in space.py."
            )
    bad = ok & ((df["score"] < 0) | (df["score"] > 100))
    if bad.any():
        raise ValueError(f"score must be within 0..100 (CSV lines {list(df.index[bad] + 2)})")
    return df


def repeat_groups(df: pd.DataFrame, decimals: int = 6) -> list[list[float]]:
    """Scores grouped by identical recipe (rounded), only groups with >= 2 rows."""
    keys = df[KNOBS].round(decimals).apply(tuple, axis=1)
    groups = df.groupby(keys)["score"].apply(list)
    return [g for g in groups if len(g) >= 2]


def to_training_data(df: pd.DataFrame, noise_sd: float | None = None) -> TrainingData:
    """
    Turn a checked log into GP training data and decide how noise enters:

      1. score_sd column present (gaps filled with the median, with a warning)
                                                     -> per-point noise (scenario 3)
      2. otherwise, noise_sd given by the user       -> that value (scenario 1, manual)
      3. otherwise, repeated recipes in the log      -> pooled SD of repeats (scenario 1+2)
      4. otherwise                                   -> default assumption, with a warning
    """
    used = df[df["status"] == "ok"].copy()
    if used.empty:
        raise ValueError("no usable rows (status 'ok')")
    X = np.array([to_unit(*row) for row in used[KNOBS].to_numpy(dtype=float)])
    scores = used["score"].to_numpy(dtype=float)

    has_sd = used["score_sd"].notna() if "score_sd" in used.columns else None
    if has_sd is not None and has_sd.any():
        # Scenario 3. Rows without score_sd (e.g. imaged on one field only) get
        # the median of the given SDs, and the user is told how many.
        given = used.loc[has_sd, "score_sd"].to_numpy(dtype=float)
        point_sd = used["score_sd"].fillna(float(np.median(given))).to_numpy(dtype=float)
        point_sd = np.maximum(point_sd, MIN_POINT_SD)
        source = "per-sample score_sd column (scenario 3)"
        n_missing = int((~has_sd).sum())
        if n_missing:
            source += (
                f"; WARNING: {n_missing} of {len(used)} rows had no score_sd and were "
                f"given the median of the others ({np.median(given):.1f})"
            )
        return TrainingData(X, scores, point_sd, float(np.median(point_sd)), source, used)
    if noise_sd is not None:
        return TrainingData(X, scores, None, noise_sd, "given by you (--noise-sd)", used)
    groups = repeat_groups(used)
    if groups:
        sd = max(pooled_sd(groups), MIN_POINT_SD)
        n = sum(len(g) for g in groups)
        return TrainingData(
            X, scores, None, sd,
            f"pooled SD of {len(groups)} repeated recipe(s), {n} samples (scenario 1)", used,
        )
    return TrainingData(
        X, scores, None, KNOWN_NOISE_SD,
        f"DEFAULT ASSUMPTION ({KNOWN_NOISE_SD}); no repeats or score_sd in the log. "
        "Repeat one recipe 3-5 times to measure it.",
        used,
    )
