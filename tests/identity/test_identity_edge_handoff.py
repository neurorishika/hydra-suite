"""An edge hand-off may sit a little farther apart than a nested overlap.

Regression (Libby emigration clips): long, well-read fragments stayed unknown
because they shared 3-10 detection-backed frames with the label's previous
holder at their very start or end, and on those frames the two detections were
100-136 px apart -- just over the 2-body hand-off distance. The old track had
slid off its animal onto a neighbour for its last few frames; the solver read
that as two animals and withheld the label for the whole 300-1,600 frame
fragment.
"""

from __future__ import annotations

import math

import pandas as pd

from hydra_suite.core.individual.identity.offline import (
    _iterative_assign,
    handoff_edge_max_distance,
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
    "REFERENCE_BODY_SIZE": 50.0,  # hand-off 100 px, edge hand-off 150 px
}
A = {"a": 0.99, "b": 0.005, "c": 0.005}


def _frag(tid, s, e, xy):
    log = {l: math.log(max(A.get(l, 1e-6), 1e-6)) for l in LABELS}
    return {
        "TrajectoryID": tid,
        "StartFrame": s,
        "EndFrame": e,
        "StartX": float(xy[0]),
        "StartY": float(xy[1]),
        "EndX": float(xy[0]),
        "EndY": float(xy[1]),
        "MeanCNNProbs": A,
        "MeanTagProbs": {},
        "CNNLogEvidence": log,
        "TagLogEvidence": {},
        "Stability": 1.0,
        "OnlineLabel": "unknown",
        "OnlineConfidence": 0.0,
    }


def _solve(spans, params=PARAMS):
    """spans: [(start, end, detected_frames, xy)]."""
    frags = pd.DataFrame([_frag(k, s, e, xy) for k, (s, e, _d, xy) in enumerate(spans)])
    detected = [frozenset(d) for _s, _e, d, _xy in spans]
    positions = [
        {f: (float(xy[0]), float(xy[1])) for f in d} for _s, _e, d, xy in spans
    ]
    return _iterative_assign(
        frags, LABELS, params, detected_frames=detected, detected_positions=positions
    )


EDGE = [
    (0, 300, range(0, 296), (0, 0)),
    (290, 700, range(290, 701), (120, 0)),  # 6 shared frames, 120 px apart
]


def test_edge_handoff_beyond_two_bodies_keeps_both_labels():
    assert _solve(EDGE) == {0: "a", 1: "a"}


def test_nested_overlap_at_the_same_distance_is_still_two_animals():
    # The short fragment sits inside the long one's span: not a hand-off at
    # either end, so the ordinary 2-body limit applies and 120 px conflicts.
    out = _solve(
        [
            (0, 700, list(range(0, 296)) + list(range(400, 701)), (0, 0)),
            (290, 350, range(290, 351), (120, 0)),
        ]
    )
    assert sorted(v for v in out.values() if v == "a") == ["a"]


def test_edge_distance_is_configurable_and_never_below_the_handoff_distance():
    assert handoff_edge_max_distance(PARAMS) == 150.0
    tight = dict(PARAMS, IDENTITY_HANDOFF_EDGE_DISTANCE_BODY=2.0)
    assert handoff_edge_max_distance(tight) == 100.0
    assert sorted(v for v in _solve(EDGE, tight).values() if v == "a") == ["a"]
    below = dict(PARAMS, IDENTITY_HANDOFF_EDGE_DISTANCE_BODY=1.0)
    assert handoff_edge_max_distance(below) == 100.0
    assert handoff_edge_max_distance({}) is None


def test_far_apart_edge_overlap_is_still_two_animals():
    out = _solve(
        [
            (0, 300, range(0, 296), (0, 0)),
            (290, 700, range(290, 701), (400, 0)),  # 8 bodies apart
        ]
    )
    assert sorted(v for v in out.values() if v == "a") == ["a"]
