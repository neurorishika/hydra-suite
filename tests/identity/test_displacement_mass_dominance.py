"""A displacement must not strip a heavier fragment of its only label.

Root-caused on the Libby emigration clips (X2_d12): a 14,394-frame ant with 64
trusted views of blue_orange seeded the label, then lost it in refinement to a
219-frame fragment with ONE trusted view (a misread at a fixed spot by the
tunnel lid). The move raised the summed fragment score by 0.023, because that
objective counts every fragment's score in [0, 1] regardless of how much
evidence stands behind it. The evicted track had no other candidate label, so
the whole ant went unknown, and the 20+ short fragments that then filled its
span exceeded FRAGMENT_MAX_BLOCKERS, so it could never win the label back.
"""

from __future__ import annotations

import math

import pandas as pd

from hydra_suite.core.individual.identity.offline import _iterative_assign

LABELS = ["a", "b", "c"]

BASE = {
    "FRAGMENT_CNN_WEIGHT": 1.0,
    "FRAGMENT_TAG_WEIGHT": 0.0,
    "ONLINE_PRIOR_WEIGHT": 0.0,
    "FRAGMENT_LENGTH_WEIGHT": 0.0,  # isolate the evidence comparison
    "MAX_VELOCITY_BREAK": 50.0,
    "MAX_BRIDGE_GAP_FRAMES": 30,
    "SPATIAL_NO_NEIGHBOR_SCORE": 0.3,
    "FRAGMENT_SPATIAL_VETO_THRESHOLD": 0.05,
    "ASSIGNMENT_MARGIN_THRESHOLD": 0.01,
    "FRAGMENT_MAX_PASSES": 10,
    "FRAGMENT_MIN_SUPPORT": 0.5,
    "FRAGMENT_MAX_BLOCKERS": 4,
}


def _frag(tid, s, e, probs, views=None):
    row = {
        "TrajectoryID": tid,
        "StartFrame": s,
        "EndFrame": e,
        "StartX": 0.0,
        "StartY": 0.0,
        "EndX": 0.0,
        "EndY": 0.0,
        "MeanCNNProbs": probs,
        "MeanTagProbs": {},
        "CNNLogEvidence": {l: math.log(max(probs.get(l, 1e-6), 1e-6)) for l in LABELS},
        "TagLogEvidence": {},
        "Stability": 1.0,
        "OnlineLabel": "unknown",
        "OnlineConfidence": 0.0,
    }
    if views is not None:
        row["TrustedViews"] = views
        row["TrustedSupport"] = dict(probs)
    return row


def test_one_view_misread_cannot_strip_a_well_evidenced_track():
    # Both trusted. The long track seeds "a" first (64 views); the short one
    # sits inside its span with one confident view of "a". Swapping would raise
    # the summed score (0.95 > 0.80), but it throws away 64 views of evidence
    # and leaves the long track with no label at all.
    long = _frag(0, 0, 14000, {"a": 0.80, "b": 0.01, "c": 0.01}, views=64)
    short = _frag(1, 7000, 7219, {"a": 0.95, "b": 0.01, "c": 0.01}, views=1)
    out = _iterative_assign(pd.DataFrame([long, short]), LABELS, BASE)
    assert out[0] == "a"
    assert out[1] is None


def test_short_fragment_cannot_strip_a_long_untrusted_track():
    long = _frag(0, 0, 14000, {"a": 0.80, "b": 0.15, "c": 0.05})
    short = _frag(1, 7000, 7020, {"a": 0.95, "b": 0.03, "c": 0.02})
    out = _iterative_assign(pd.DataFrame([long, short]), LABELS, BASE)
    assert out[0] == "a"
    assert out[1] is None


def test_a_heavier_blocker_may_still_be_moved_to_another_label():
    # Displacing a heavier fragment is fine when it keeps a label: here the
    # long track can take "b" and the short one gets "a" -- both labelled.
    params = dict(BASE, FRAGMENT_MIN_SUPPORT=0.3)
    long = _frag(0, 0, 14000, {"a": 0.52, "b": 0.47, "c": 0.01})
    short = _frag(1, 7000, 7020, {"a": 0.99, "b": 0.005, "c": 0.005})
    out = _iterative_assign(pd.DataFrame([long, short]), LABELS, params)
    assert out == {0: "b", 1: "a"}


def test_mass_not_per_view_confidence_decides():
    # Mass is views x support (the seeding key): two confident views outweigh
    # one slightly more confident view, even on a much longer fragment.
    light = _frag(0, 100, 300, {"a": 0.60, "b": 0.01, "c": 0.01}, views=2)
    heavy = _frag(1, 0, 14000, {"a": 0.95, "b": 0.01, "c": 0.01}, views=1)
    # views*support: light 1.2 vs heavy 0.95 -> light seeds first; heavy has
    # the stronger evidence per view but less mass, so it must NOT evict it.
    out = _iterative_assign(pd.DataFrame([light, heavy]), LABELS, BASE)
    assert out[0] == "a"
