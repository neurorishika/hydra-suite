"""Label-switch cuts belong in the contact where the swap happened.

Root-caused on the Libby proofread set (segment S31, X4_d4): the classifier
misread an isolated ant for ~80 frames before it touched another ant, so the
trusted evidence changed label *before* the contact. ``find_label_switches``
cuts where the evidence changes, so the misread stretch of the first ant went
to the second ant's piece (63 proofread rows wrong). Two animals can only
swap while they touch, so a switch cut is moved into the contact between the
last confident view of the old label and the first confident view of the new
one, when there is one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hydra_suite.core.individual.identity.evidence_trust import (
    EvidenceTrust,
    FragmentViews,
    TrustCalibration,
    TrustSettings,
    find_label_switches,
    snap_cuts_to_contacts,
)

N = 100
A, B, X = 0, 1, 2  # X: a third label the classifier misreads A as


def _trust(nn_bl_by_det, **settings):
    cal = TrustCalibration(10.0, 10.0, 100.0, 4.0, 1000, 1000, True, True, False)
    s = TrustSettings(enabled=True, **settings)
    return EvidenceTrust(
        s, cal, trusted={}, det_nn_bl=pd.Series(nn_bl_by_det, dtype=float)
    )


def _rows(contacts):
    nn = {}
    for f in range(N):
        nn[f] = 3.0
    for a, b in contacts:
        for f in range(a, b + 1):
            nn[f] = 0.2
    rows = pd.DataFrame(
        {"TrajectoryID": 1, "FrameID": range(N), "DetectionID": range(N)}
    )
    return rows, nn


def _views(spec):
    """``spec``: [(first, last, label, p)] -> FragmentViews over 3 labels."""
    frames, probs = [], []
    for a, b, lbl, p in spec:
        v = np.full(3, (1.0 - p) / 2)
        v[lbl] = p
        frames.append((a, b))
        probs.append(v)
    return FragmentViews(frames, np.array(probs))


# A confidently up to 39, misread as X on 40-49 while still isolated, the
# swap during a contact at 60-70, B confidently from 75.
MISREAD = _views(
    [(0, 9, A, 0.9), (10, 19, A, 0.9), (20, 29, A, 0.9), (30, 39, A, 0.9)]
    + [(40, 49, X, 0.8)]
    + [(75, 79, B, 0.9), (80, 89, B, 0.9), (90, 99, B, 0.9)]
)


def test_switch_cut_moves_into_the_contact():
    rows, nn = _rows([(60, 70)])
    trust = _trust(nn)
    stock = find_label_switches(MISREAD, trust.settings)
    assert stock and stock[0] < 60  # the evidence changes before the contact
    assert snap_cuts_to_contacts(rows, MISREAD, stock, trust) == [59, 70]


def test_without_a_contact_the_cut_stays():
    rows, nn = _rows([])
    trust = _trust(nn)
    stock = find_label_switches(MISREAD, trust.settings)
    assert snap_cuts_to_contacts(rows, MISREAD, stock, trust) == stock


def test_contact_outside_the_switch_window_is_ignored():
    # A touch while still confidently A is not where the swap happened.
    rows, nn = _rows([(12, 16)])
    trust = _trust(nn)
    stock = find_label_switches(MISREAD, trust.settings)
    assert snap_cuts_to_contacts(rows, MISREAD, stock, trust) == stock


def test_several_contacts_in_the_window_become_one_piece():
    # The animals touch, separate briefly and touch again: the swap may be
    # in either, so the whole stretch is cut out as one evidence-free piece.
    rows, nn = _rows([(52, 56), (62, 70)])
    trust = _trust(nn)
    stock = find_label_switches(MISREAD, trust.settings)
    assert snap_cuts_to_contacts(rows, MISREAD, stock, trust) == [51, 70]


def test_contact_split_off_leaves_cuts_alone():
    rows, nn = _rows([(60, 70)])
    trust = _trust(nn, contact_split=False)
    stock = find_label_switches(MISREAD, trust.settings)
    assert snap_cuts_to_contacts(rows, MISREAD, stock, trust) == stock
