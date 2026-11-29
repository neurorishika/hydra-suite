"""Identity jumps are judged against how far animals really move in this run.

Root-caused on the Libby emigration clips: the solver's same-animal rule is a
straight line, ``slack + speed * gap``. At 10 body/s that is a burst speed, and
held over a 10 s gap it lets a label cross the whole arena (4,100-4,700 px in
87-100 frames) where no animal in the run ever moved more than 3,010 px in 90
frames. 346 of 94k same-identity switches were beyond that envelope; the
crops showed a label on two different ants (the first was still sitting where
it lost the label). Real displacement grows sub-linearly with the gap, so the
rule is capped by the run's own within-track envelope.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from hydra_suite.core.individual.identity.motion_envelope import (
    MotionEnvelope,
    motion_envelope_from_tracks,
)
from hydra_suite.core.individual.identity.offline import (
    _jump_allowed,
    _spatial_score_for_fragment,
)


def _walkers(n_tracks, n_frames, speed, turn_every=None):
    """``n_tracks`` straight walkers at ``speed`` px/frame (optionally doubling
    back every ``turn_every`` frames, so long-lag displacement saturates)."""
    rows = []
    for t in range(n_tracks):
        x = 0.0
        for f in range(n_frames):
            if f:
                step = speed
                if turn_every and (f // turn_every) % 2:
                    step = -speed
                x += step
            rows.append((t + 1, f, x + 10_000.0 * t, 0.0))
    return pd.DataFrame(rows, columns=["TrajectoryID", "FrameID", "X", "Y"])


def test_straight_walkers_give_a_linear_envelope():
    env = motion_envelope_from_tracks(_walkers(40, 200, 5.0), min_tracks=30)
    for lag in (1, 10, 90):
        assert env.cap(lag) == pytest.approx(5.0 * lag)


def test_envelope_interpolates_and_never_decreases():
    env = MotionEnvelope(lags=np.array([1, 10, 30]), caps=np.array([5.0, 50.0, 40.0]))
    assert env.cap(5) == pytest.approx(5.0 + 4 * 45.0 / 9)
    # 40 < 50 at lag 30 is not physical (the farthest move cannot shrink with
    # more time); the envelope holds the running maximum.
    assert env.cap(30) == pytest.approx(50.0)


def test_lags_too_few_tracks_span_are_not_capped():
    # 40 tracks span 100 frames, only 5 span 300: the 300-frame maximum is
    # measured on too few animals to be trusted as a limit.
    df = pd.concat(
        [
            _walkers(40, 100, 5.0),
            _walkers(5, 300, 5.0).assign(TrajectoryID=lambda d: d.TrajectoryID + 100),
        ]
    )
    env = motion_envelope_from_tracks(df, min_tracks=30)
    assert env.cap(90) == pytest.approx(450.0)
    assert math.isinf(env.cap(250))


def test_doubling_back_saturates_long_lags():
    env = motion_envelope_from_tracks(
        _walkers(40, 400, 5.0, turn_every=60), min_tracks=30
    )
    assert env.cap(60) == pytest.approx(300.0)
    assert env.cap(200) <= 300.0 + 1e-9


def test_rows_without_a_detection_or_position_are_ignored():
    df = _walkers(40, 50, 5.0)
    df.loc[df.FrameID.eq(49), "X"] = 1e9  # a predicted row far away
    df["DetectionID"] = np.where(df.FrameID.eq(49), np.nan, 1.0)
    env = motion_envelope_from_tracks(df, min_tracks=30)
    assert env.cap(1) == pytest.approx(5.0)


def test_jump_rule_is_capped_by_the_envelope():
    env = MotionEnvelope(
        lags=np.array([1, 30, 90]), caps=np.array([142.0, 1545.0, 3010.0])
    )
    speed, slack = 47.08, 141.24  # 10 body/s at 10 fps, 3 bodies
    # X4_d6 blue_yellow: 4,221 px in 87 frames. The straight line allows it.
    assert _jump_allowed(4221.0, 87, speed, slack)
    assert not _jump_allowed(4221.0, 87, speed, slack, env)
    # The farthest real 90-frame move stays allowed.
    assert _jump_allowed(3010.0, 90, speed, slack, env)
    # The envelope only tightens: short gaps keep the straight-line rule.
    assert _jump_allowed(185.0, 1, speed, slack, env) == _jump_allowed(
        185.0, 1, speed, slack
    )


def test_spatial_veto_uses_the_envelope():
    env = MotionEnvelope(
        lags=np.array([1, 30, 90]), caps=np.array([142.0, 1545.0, 3010.0])
    )
    frag = pd.Series(
        {
            "StartFrame": 187,
            "EndFrame": 200,
            "StartX": 4221.0,
            "StartY": 0.0,
            "EndX": 4221.0,
            "EndY": 0.0,
        }
    )
    sched = {
        "a": [
            {
                "start_frame": 0,
                "end_frame": 100,
                "start_X": 0.0,
                "start_Y": 0.0,
                "end_X": 0.0,
                "end_Y": 0.0,
            }
        ]
    }
    kw = dict(max_velocity=50.0, veto_speed=47.08, veto_slack=141.24)
    assert _spatial_score_for_fragment(frag, "a", sched, **kw)[0] > 0.0
    assert _spatial_score_for_fragment(frag, "a", sched, **kw, veto_envelope=env) == (
        0.0,
        True,
    )
