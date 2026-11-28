"""How far animals really move in a run, as a function of time.

The identity solver judges "can one animal get from here to there in this
gap?" with a straight line, ``slack + speed * gap``. Real displacement grows
sub-linearly with the gap (animals turn, stop, double back), so a speed that
is right for a 1 s gap lets a label cross the whole arena over a 10 s gap.

``MotionEnvelope`` is measured from the run's own trajectories: for each lag
it is the farthest any trajectory moved between two of its detections that
many frames apart. Trajectories are linked frame-to-frame by motion, so this
is what the animals in this video actually did, in its pixels and frame rate,
with no species constants. It only ever tightens the straight-line rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Geometric lag grid (frames); the envelope is linear in between.
LAG_GRID = np.array(
    [1, 2, 3, 5, 8, 12, 18, 27, 40, 60, 90, 135, 200, 300, 450, 675, 1000, 1500],
    dtype=np.int64,
)
# A lag's maximum is trusted only when this many trajectories span it.
DEFAULT_MIN_TRACKS = 30


@dataclass(frozen=True, eq=False)
class MotionEnvelope:
    """Farthest real displacement (px) at each lag (frames).

    ``cap(gap)`` is linear between lags, the running maximum over lags (the
    farthest reachable distance cannot shrink with more time), and infinite
    beyond the last measured lag (no limit where there is no data).
    """

    lags: np.ndarray
    caps: np.ndarray

    def __post_init__(self):
        object.__setattr__(
            self, "caps", np.maximum.accumulate(np.asarray(self.caps, dtype=float))
        )
        object.__setattr__(self, "lags", np.asarray(self.lags, dtype=float))

    def cap(self, gap: float) -> float:
        if not len(self.lags) or gap > self.lags[-1]:
            return float("inf")
        return float(np.interp(gap, self.lags, self.caps))


def motion_envelope_from_tracks(
    df: pd.DataFrame, min_tracks: int = DEFAULT_MIN_TRACKS
) -> MotionEnvelope | None:
    """Within-trajectory displacement envelope of ``df``.

    Uses detection-backed rows with a position (``DetectionID`` present when
    the column exists): predicted rows are where the tracker guessed, not
    where an animal was. Returns ``None`` when no lag is spanned by
    ``min_tracks`` trajectories.
    """
    need = {"TrajectoryID", "FrameID", "X", "Y"}
    if df is None or df.empty or not need <= set(df.columns):
        return None
    keep = df["X"].notna() & df["Y"].notna()
    if "DetectionID" in df.columns:
        keep &= df["DetectionID"].notna()
    d = df.loc[keep, ["TrajectoryID", "FrameID", "X", "Y"]]
    if d.empty:
        return None
    tid = pd.factorize(d["TrajectoryID"])[0].astype(np.int64)
    frame = d["FrameID"].to_numpy(dtype=np.int64)
    span = 1 + int(frame.max()) - int(frame.min())
    key = tid * (span + LAG_GRID[-1] + 1) + (frame - int(frame.min()))
    order = np.argsort(key, kind="stable")
    key = key[order]
    key, first = np.unique(key, return_index=True)  # one row per (track, frame)
    x = d["X"].to_numpy(dtype=float)[order][first]
    y = d["Y"].to_numpy(dtype=float)[order][first]
    t = tid[order][first]

    # Trajectories whose detections span at least each lag.
    f = frame[order][first]
    lo = np.full(t.max() + 1, np.iinfo(np.int64).max)
    hi = np.full(t.max() + 1, np.iinfo(np.int64).min)
    np.minimum.at(lo, t, f)
    np.maximum.at(hi, t, f)
    extent = hi - lo

    lags, caps = [], []
    for lag in LAG_GRID:
        if int((extent >= lag).sum()) < min_tracks:
            break
        j = np.searchsorted(key, key + lag)
        j_ok = j < len(key)
        hit = np.zeros(len(key), dtype=bool)
        hit[j_ok] = key[j[j_ok]] == key[j_ok] + lag
        if not hit.any():
            break
        jj = j[hit]
        lags.append(int(lag))
        caps.append(float(np.hypot(x[jj] - x[hit], y[jj] - y[hit]).max()))
    if not lags:
        return None
    return MotionEnvelope(np.array(lags), np.array(caps))


def motion_envelope_for_solver(df: pd.DataFrame, params: dict) -> MotionEnvelope | None:
    """The envelope the identity solver uses, or ``None`` when disabled.

    ``IDENTITY_MOTION_ENVELOPE`` (default on) gates it;
    ``IDENTITY_ENVELOPE_MIN_TRACKS`` (default 30) is how many trajectories
    must span a lag before its maximum is trusted as a limit.
    """
    if not params.get("IDENTITY_MOTION_ENVELOPE", True):
        return None
    try:
        min_tracks = int(params.get("IDENTITY_ENVELOPE_MIN_TRACKS", DEFAULT_MIN_TRACKS))
    except (TypeError, ValueError):
        min_tracks = DEFAULT_MIN_TRACKS
    return motion_envelope_from_tracks(df, min_tracks=max(1, min_tracks))
