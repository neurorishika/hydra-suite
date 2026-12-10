"""Optionally leave fragments that were never seen isolated unlabelled.

Proofreading 106 impossible label jumps on the Libby emigration clips (66
clips): 69 of the 78 jump sides the proofreader called a "clump fragment"
(partial or spurious detections inside a pile of ants) belonged to tracks with
no isolated view, and 65 of the 68 jumps touching such a track were real
errors, while 25 of the 26 jumps that were the same ant moving had both sides
seen isolated. With IDENTITY_TRUST_LABEL_CROWD_FRAGMENTS off, a fragment whose
TrustedViews count is zero (the trust layer ran and never saw it clear of
other detections) gets no label: unknown instead of a guess from crowded reads.
"""

from __future__ import annotations

import math

import pandas as pd

from hydra_suite.core.individual.identity.offline import _iterative_assign

LABELS = ["a", "b", "c"]

PARAMS = {
    "FRAGMENT_CNN_WEIGHT": 1.0,
    "FRAGMENT_TAG_WEIGHT": 0.0,
    "ONLINE_PRIOR_WEIGHT": 0.0,
    "FRAGMENT_LENGTH_WEIGHT": 0.0,
    "MAX_VELOCITY_BREAK": 200.0,
    "MAX_BRIDGE_GAP_FRAMES": 30,
    "SPATIAL_NO_NEIGHBOR_SCORE": 0.3,
    "FRAGMENT_SPATIAL_VETO_THRESHOLD": 0.05,
    "ASSIGNMENT_MARGIN_THRESHOLD": 0.01,
    "FRAGMENT_MAX_PASSES": 10,
    "FRAGMENT_MIN_SUPPORT": 0.5,
    "FRAGMENT_MAX_BLOCKERS": 4,
}

A = {"a": 0.9, "b": 0.05, "c": 0.05}
B = {"a": 0.05, "b": 0.9, "c": 0.05}


def _frag(tid, s, e, probs, views):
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
        "TrustedViews": views,
        "TrustedSupport": dict(probs) if views else {},
    }
    return row


def _run(frags, **extra):
    return _iterative_assign(pd.DataFrame(frags), LABELS, dict(PARAMS, **extra))


def test_crowd_fragments_are_labelled_by_default():
    out = _run([_frag(0, 0, 100, A, views=0)])
    assert out[0] == "a"


def test_option_off_leaves_never_isolated_fragments_unknown():
    frags = [_frag(0, 0, 100, A, views=0), _frag(1, 0, 100, B, views=7)]
    out = _run(frags, IDENTITY_TRUST_LABEL_CROWD_FRAGMENTS=False)
    assert out[0] is None
    assert out[1] == "b"


def test_option_off_keeps_fragments_seen_isolated_below_the_trusted_tier():
    # One isolated view is below IDENTITY_TRUST_MIN_VIEWS=3 (so the fragment is
    # not trusted-tier), but it WAS seen clear of other animals: keep it.
    out = _run(
        [_frag(0, 0, 100, A, views=1)],
        IDENTITY_TRUST_LABEL_CROWD_FRAGMENTS=False,
        IDENTITY_TRUST_MIN_VIEWS=3,
    )
    assert out[0] == "a"


def test_option_off_is_inert_when_the_trust_layer_did_not_run():
    row = _frag(0, 0, 100, A, views=0)
    del row["TrustedViews"], row["TrustedSupport"]
    out = _run([row], IDENTITY_TRUST_LABEL_CROWD_FRAGMENTS=False)
    assert out[0] == "a"


def test_option_off_is_inert_when_the_trust_layer_is_disabled():
    out = _run(
        [_frag(0, 0, 100, A, views=0)],
        IDENTITY_TRUST_LABEL_CROWD_FRAGMENTS=False,
        IDENTITY_EVIDENCE_TRUST=False,
    )
    assert out[0] == "a"
