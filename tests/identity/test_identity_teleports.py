"""Identity labels must never teleport between tracks.

Root-caused on the Libby emigration clips (1,331 same-identity jumps faster
than any real animal across 66 clips):

1. Two same-label fragments sharing a few detection-backed frames were taken as
   a hand-off of ONE animal without checking that the two detections are in
   the same place -- tracks 2,700 px apart shared a label.
2. On the frames both held the label, the winner was picked per frame, so the
   label flickered between the two tracks.
3. A refinement move could leave another fragment holding a label that its own
   spatial veto (or a temporal-overlap conflict) rejects in the final schedule.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from hydra_suite.core.individual.identity import columns as C
from hydra_suite.core.individual.identity.offline import (
    _iterative_assign,
    _seg_from_row,
    _spatial_score_for_fragment,
    _split_off_shared_label_rows,
    handoff_limits,
)

LABELS = ["a", "b", "c"]
PARAMS = {
    "FRAGMENT_CNN_WEIGHT": 0.4,
    "FRAGMENT_TAG_WEIGHT": 0.0,
    "ONLINE_PRIOR_WEIGHT": 0.0,
    "FRAGMENT_LENGTH_WEIGHT": 0.6,
    "MAX_VELOCITY_BREAK": 50.0,
    "MAX_BRIDGE_GAP_FRAMES": 30,
    "SPATIAL_NO_NEIGHBOR_SCORE": 0.3,
    "FRAGMENT_SPATIAL_VETO_THRESHOLD": 0.05,
    "ASSIGNMENT_MARGIN_THRESHOLD": 0.0,
    "FRAGMENT_TOP_K": 3,
    "FRAGMENT_MAX_PASSES": 10,
    "FRAGMENT_MIN_SUPPORT": 0.5,
    "FRAGMENT_MAX_BLOCKERS": 4,
    "FPS": 10.0,
    "REFERENCE_BODY_SIZE": 50.0,
}
A = {"a": 0.99, "b": 0.005, "c": 0.005}


def _frag(tid, s, e, start=(0.0, 0.0), end=(0.0, 0.0), probs=A):
    log = {l: math.log(max(probs.get(l, 1e-6), 1e-6)) for l in LABELS}
    return {
        "TrajectoryID": tid,
        "StartFrame": s,
        "EndFrame": e,
        "StartX": float(start[0]),
        "StartY": float(start[1]),
        "EndX": float(end[0]),
        "EndY": float(end[1]),
        "MeanCNNProbs": probs,
        "MeanTagProbs": {},
        "CNNLogEvidence": log,
        "TagLogEvidence": {},
        "Stability": 1.0,
        "OnlineLabel": "unknown",
        "OnlineConfidence": 0.0,
    }


def _positions(frames, xy):
    return {int(f): (float(xy[0]), float(xy[1])) for f in frames}


# --- 1. a hand-off needs both detections in the same place -------------------


def test_far_apart_overlap_is_two_animals_not_a_handoff():
    # Six shared detection-backed frames is within the hand-off allowance, but
    # the two detections are 2,700 px apart on those frames: two animals.
    frags = pd.DataFrame(
        [
            _frag(0, 0, 300, (0, 0), (0, 0)),
            _frag(1, 290, 700, (2700, 0), (2700, 0)),
        ]
    )
    detected = [frozenset(range(0, 296)), frozenset(range(290, 701))]
    positions = [
        _positions(range(0, 296), (0, 0)),
        _positions(range(290, 701), (2700, 0)),
    ]
    out = _iterative_assign(
        frags, LABELS, PARAMS, detected_frames=detected, detected_positions=positions
    )
    assert sorted(v for v in out.values() if v == "a") == ["a"]


def test_co_located_overlap_is_still_a_handoff():
    frags = pd.DataFrame(
        [_frag(0, 0, 300, (0, 0), (0, 0)), _frag(1, 290, 700, (30, 0), (30, 0))]
    )
    detected = [frozenset(range(0, 296)), frozenset(range(290, 701))]
    positions = [
        _positions(range(0, 296), (0, 0)),
        _positions(range(290, 701), (30, 0)),
    ]
    out = _iterative_assign(
        frags, LABELS, PARAMS, detected_frames=detected, detected_positions=positions
    )
    assert out == {0: "a", 1: "a"}


def test_handoff_distance_is_body_size_relative_and_configurable():
    from hydra_suite.core.individual.identity.offline import handoff_max_distance

    assert handoff_max_distance({"REFERENCE_BODY_SIZE": 50.0}) == 100.0
    assert (
        handoff_max_distance(
            {"REFERENCE_BODY_SIZE": 50.0, "IDENTITY_HANDOFF_MAX_DISTANCE_BODY": 1.0}
        )
        == 50.0
    )
    # No body size known -> no distance check (previous behaviour).
    assert handoff_max_distance({}) is None
    assert handoff_limits({"FPS": 10.0}) == (15, 0.25)


# --- 2. one switch point per hand-off, never a flicker ------------------------


class _Catalog:
    unknown_index = 0


def test_label_passes_once_between_overlapping_trajectories():
    # Track 0 holds 'a' with the higher score but is only detected on even
    # frames inside the overlap; track 1 is detected throughout. Picking a
    # winner per frame alternates the label between the two tracks.
    rows = []
    for f in range(0, 30):
        det = float(f) if (f < 10 or f % 2 == 0) else float("nan")
        rows.append(dict(TrajectoryID=0, FrameID=f, DetectionID=det))
    for f in range(10, 50):
        rows.append(dict(TrajectoryID=1, FrameID=f, DetectionID=1000.0 + f))
    df = pd.DataFrame(rows)
    df[C.FINAL_LABEL] = "a"
    df[C.FINAL_ID] = 1
    df[C.FINAL_CONFIDENCE] = 0.9
    df[C.FINAL_FRAGMENT_SCORE] = [0.9] * 30 + [0.5] * 40
    df[C.FINAL_SOURCE] = C.IdentityFinalSource.OFFLINE
    out = _split_off_shared_label_rows(df, _Catalog())
    lab = out[out[C.FINAL_LABEL] == "a"].sort_values("FrameID")
    assert not lab.duplicated("FrameID").any()
    owners = lab.TrajectoryID.to_numpy()
    switches = int((owners[1:] != owners[:-1]).sum())
    assert switches <= 1, f"label switched {switches} times: {owners.tolist()}"


# --- 3. no fragment keeps a label its own checks reject -----------------------


def _violations(frags, out, params, detected):
    rows = frags.to_dict("records")
    segs = [_seg_from_row(r) for r in rows]
    sched: dict[str, list[int]] = {}
    for i, lbl in out.items():
        if lbl is not None:
            sched.setdefault(lbl, []).append(i)
    bad = []
    for i, lbl in out.items():
        if lbl is None:
            continue
        others = [j for j in sched[lbl] if j != i]
        from hydra_suite.core.individual.identity.offline import identity_jump_limits

        speed, slack = identity_jump_limits(params)
        s, has = _spatial_score_for_fragment(
            rows[i],
            lbl,
            {lbl: [segs[j] for j in others]},
            float(params["MAX_VELOCITY_BREAK"]),
            0.3,
            int(params["MAX_BRIDGE_GAP_FRAMES"]),
            veto_speed=speed,
            veto_slack=slack,
        )
        if has and s < params["FRAGMENT_SPATIAL_VETO_THRESHOLD"]:
            bad.append(i)
    return bad


def test_no_fragment_keeps_a_label_its_own_veto_rejects():
    rng = np.random.default_rng(7)
    total = 0
    for _ in range(150):
        n = int(rng.integers(6, 14))
        rows, detected = [], []
        t = 0
        for i in range(n):
            s = int(rng.integers(0, 400))
            e = s + int(rng.integers(3, 60))
            start = rng.uniform(0, 3000, 2)
            end = start + rng.normal(0, 60, 2)
            p = rng.dirichlet([0.6, 0.6, 0.6])
            probs = {"a": p[0], "b": p[1], "c": p[2]}
            rows.append(_frag(i, s, e, start, end, probs))
            detected.append(frozenset(range(s, e + 1)))
            t += 1
        frags = pd.DataFrame(rows)
        out = _iterative_assign(frags, LABELS, PARAMS, detected_frames=detected)
        total += len(_violations(frags, out, PARAMS, detected))
    assert total == 0, f"{total} fragments hold a vetoed label"


# --- 4. the same-animal jump rule: real gap, own speed, slack -----------------
#
# Measured on 38M within-track displacements (66 Libby clips, body 47 px,
# 10 fps): the farthest a tracked ant moved was 142 px in 1 frame, 1,545 px in
# 30, 3,010 px in 90 and 4,597 px in 300. The old rule divided by
# min(gap, MAX_BRIDGE_GAP_FRAMES), so past 30 frames it allowed a flat
# 30 x MAX_VELOCITY_BREAK (4,237 px here, the arena diagonal) whatever the
# gap: 4,188 px in 56 frames passed, 4,400 px in 300 frames was vetoed.

LIBBY = dict(
    PARAMS,
    MAX_VELOCITY_BREAK=141.24,  # the track-break threshold (30 body/s)
    IDENTITY_MAX_SPEED=47.08,  # 10 body/s
    REFERENCE_BODY_SIZE=47.08,
)


def _pair(gap, dist):
    return pd.DataFrame(
        [
            _frag(0, 0, 100, (0, 0), (0, 0)),
            _frag(1, 100 + gap, 200 + gap, (dist, 0), (dist, 0)),
        ]
    )


def test_identity_speed_is_its_own_setting_not_the_track_break():
    out = _iterative_assign(_pair(56, 4188), LABELS, LIBBY)
    assert sorted(v for v in out.values() if v == "a") == ["a"]


def test_long_gap_is_judged_on_the_real_gap():
    # 4,400 px in 300 frames is inside what real ants did.
    out = _iterative_assign(_pair(300, 4400), LABELS, LIBBY)
    assert out == {0: "a", 1: "a"}


def test_jump_limits_are_body_size_relative_and_configurable():
    from hydra_suite.core.individual.identity.offline import identity_jump_limits

    assert identity_jump_limits(LIBBY) == pytest.approx((47.08, 3 * 47.08))
    custom = dict(LIBBY, IDENTITY_VETO_SLACK_BODY=1.0)
    assert identity_jump_limits(custom) == pytest.approx((47.08, 47.08))
    # Hand-built params without the identity speed fall back to the break.
    assert identity_jump_limits({"MAX_VELOCITY_BREAK": 50.0}) == (50.0, 0.0)


# --- 5. a fragment inside another's detection hole must be reachable ---------


def _nested(xy_inner):
    frags = pd.DataFrame(
        [_frag(0, 0, 900, (0, 0), (0, 0)), _frag(1, 130, 140, xy_inner, xy_inner)]
    )
    outer = list(range(0, 101)) + list(range(800, 901))
    detected = [frozenset(outer), frozenset(range(130, 141))]
    positions = [_positions(outer, (0, 0)), _positions(range(130, 141), xy_inner)]
    return frags, detected, positions


def test_fragment_inside_a_hole_far_away_is_another_animal():
    # No shared detected frame, so the count- and co-location checks never
    # fire; the outer track's last detection (frame 100) and the inner one's
    # first (frame 130) are 3,500 px apart: two animals.
    frags, detected, positions = _nested((3500, 0))
    out = _iterative_assign(
        frags, LABELS, PARAMS, detected_frames=detected, detected_positions=positions
    )
    assert sorted(v for v in out.values() if v == "a") == ["a"]


def test_fragment_inside_a_hole_nearby_is_the_same_animal():
    frags, detected, positions = _nested((30, 0))
    out = _iterative_assign(
        frags, LABELS, PARAMS, detected_frames=detected, detected_positions=positions
    )
    assert out == {0: "a", 1: "a"}
