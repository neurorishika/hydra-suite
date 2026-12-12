"""Global identity fragment solver.

Identity post-processing pipeline:
1. PELT changepoint detection on per-trajectory smoothed identity posteriors.
2. Fragment building from detected changepoints.
3. Mass-first seeding + doubt-ordered refinement (``_iterative_assign``):
   fragments are first seeded in descending evidence-mass order (duration x
   top support) so long, high-confidence tracks claim their label before
   short, noisy fragments get a turn (2026-08-27 identity-final-consistency:
   replaces a dead component-Hungarian base step whose temporal-overlap
   connected components collapsed to one giant component on any
   multi-animal clip). Refinement then walks fragments in order of doubt
   score (low CNN stability × short length × poor spatial fit + Unknown
   bonus), evaluates the top-K candidate labels for each, and commits a
   flip -- or a multi-blocker displacement of the label's current
   occupant(s) -- only if it strictly increases (by at least
   ``ASSIGNMENT_MARGIN_THRESHOLD``, floored at 1e-3) the exact objective
   (sum of evidence × spatial × length) over every fragment the move
   touches. Iterates to a fixed point. Long fragments with stable
   per-frame CNN agreement settle to the bottom of the queue and act as
   anchors; short or jittery fragments yield to the schedule formed by them.
"""

from __future__ import annotations

import functools
import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from hydra_suite.core.individual.identity import columns as C
from hydra_suite.core.individual.identity.catalog import IdentityCatalog
from hydra_suite.core.individual.identity.motion_envelope import (
    MotionEnvelope,
    motion_envelope_for_solver,
)
from hydra_suite.core.individual.identity.smoothing import (
    load_trajectory_evidence,
    smooth_trajectory_posteriors,
    smoothed_label_and_conf,
)

log = logging.getLogger(__name__)

_LABEL_COL = C.FINAL_LABEL
_CONF_COL = C.FINAL_CONFIDENCE
_UNKNOWN_VALUES = frozenset({"", "unknown"})


def _fragment_stability(per_row_probs: np.ndarray) -> float:
    """Combined agreement × mean-margin stability score in [0, 1].

    Stability is high for fragments whose per-frame argmax is consistently the
    same label (high agreement) *and* whose top-1 / top-2 separation is wide
    (high mean margin). A long fragment with jittery per-frame predictions or
    a small margin scores low even though it has many rows; a short fragment
    that is internally consistent and confident scores high.

    Returns 0.0 when no per-frame evidence is present. Used by
    ``_evidence_dicts_for_fragment`` on cache-sourced per-frame catalog
    posteriors (Task 5: the only evidence source; no CSV-column fallback).
    """
    if per_row_probs.size == 0:
        return 0.0
    valid_mask = np.isfinite(per_row_probs).any(axis=1)
    if not valid_mask.any():
        return 0.0
    valid = per_row_probs[valid_mask]
    valid = np.where(np.isfinite(valid), valid, 0.0)
    n = valid.shape[0]
    n_labels = valid.shape[1]

    top1_idx = np.argmax(valid, axis=1)
    if n_labels >= 2:
        sorted_desc = np.sort(valid, axis=1)[:, ::-1]
        top1 = sorted_desc[:, 0]
        top2 = sorted_desc[:, 1]
    else:
        top1 = valid[:, 0]
        top2 = np.zeros(n, dtype=np.float64)

    counts = np.bincount(top1_idx, minlength=n_labels)
    agreement = float(counts.max()) / float(n)
    margin = float(np.mean(top1 - top2))
    return float(agreement * max(0.0, margin))


def _normalize_support_scores(
    known_labels: list[str],
    log_scores: dict[str, float],
) -> dict[str, float]:
    """Convert log-supports into a normalized per-label score distribution."""
    raw = np.array(
        [
            math.exp(float(log_scores[label])) if label in log_scores else 0.0
            for label in known_labels
        ],
        dtype=np.float64,
    )
    raw[~np.isfinite(raw)] = 0.0
    total = float(raw.sum())
    if total <= 1e-12:
        if not known_labels:
            return {}
        uniform = 1.0 / len(known_labels)
        return {label: uniform for label in known_labels}
    raw /= total
    return {label: float(raw[idx]) for idx, label in enumerate(known_labels)}


def _build_prior_log_scores(
    known_labels: list[str],
    online_label: str,
    online_confidence: float,
) -> dict[str, float]:
    """Build a soft prior over labels from the online label/confidence pair."""
    if online_label not in known_labels or not np.isfinite(online_confidence):
        return {label: 0.0 for label in known_labels}

    conf = float(np.clip(online_confidence, 1e-4, 1.0 - 1e-4))
    n_labels = len(known_labels)
    if n_labels <= 1:
        return {known_labels[0]: math.log(conf)} if known_labels else {}
    other = max((1.0 - conf) / (n_labels - 1), 1e-6)
    return {
        label: math.log(conf if label == online_label else other)
        for label in known_labels
    }


def _combined_support(
    frag_row: pd.Series, known_labels: list[str], params: dict[str, Any]
) -> dict[str, float]:
    """Normalised per-label support from the *informative* sources of one
    fragment, blended convexly: ``Σ w_s·log_s / Σ w_s``. With one informative
    source this is that source's geometric-mean posterior itself -- the
    ``FRAGMENT_*_WEIGHT`` knobs are relative source weights, never a softmax
    temperature (the 2026-08-27 audit found ``cnn_w=0.1`` flattening 0.99999
    evidence to 0.2 support).

    A source only counts as "present" when it is actually informative, not
    merely non-empty: e.g. an online-label prior for a label that is not in
    ``known_labels`` carries no information and must be excluded from the
    blend rather than included as an all-zero vector that would otherwise
    dilute a genuinely informative source's weighted average.
    """
    cnn_w = float(params.get("FRAGMENT_CNN_WEIGHT", 0.40))
    tag_w = float(params.get("FRAGMENT_TAG_WEIGHT", 0.15))
    prior_w = float(params.get("ONLINE_PRIOR_WEIGHT", 0.25))
    cnn_log = frag_row.get("CNNLogEvidence") or {}
    tag_log = frag_row.get("TagLogEvidence") or {}
    online_lbl = str(frag_row.get("OnlineLabel", "unknown"))
    online_conf = float(frag_row.get("OnlineConfidence", 0.0))
    sources: list[tuple[float, dict[str, float]]] = []
    if cnn_log and cnn_w > 0:
        sources.append((cnn_w, cnn_log))
    if tag_log and tag_w > 0:
        sources.append((tag_w, tag_log))
    if prior_w > 0 and online_lbl in known_labels and np.isfinite(online_conf):
        sources.append(
            (prior_w, _build_prior_log_scores(known_labels, online_lbl, online_conf))
        )
    if not sources:
        return _normalize_support_scores(known_labels, {})
    total_w = sum(w for w, _ in sources)
    combined = {
        label: sum(w * float(src.get(label, 0.0)) for w, src in sources) / total_w
        for label in known_labels
    }
    return _normalize_support_scores(known_labels, combined)


_LENGTH_WEIGHT_WARNED: set[float] = set()


def _length_weight(params: dict[str, Any]) -> float:
    """``FRAGMENT_LENGTH_WEIGHT`` clamped to [0, 1] -- loudly.

    The value has always been clamped; a configured value outside the range
    used to be clamped silently, so a user setting 2.0 never learned it acted
    as 1.0. Warns once per distinct out-of-range value.
    """
    raw = float(params.get("FRAGMENT_LENGTH_WEIGHT", 0.60))
    clamped = min(1.0, max(0.0, raw))
    if clamped != raw and raw not in _LENGTH_WEIGHT_WARNED:
        _LENGTH_WEIGHT_WARNED.add(raw)
        log.warning(
            "FRAGMENT_LENGTH_WEIGHT=%g is outside [0, 1] and is clamped to %g "
            "(fragment_length_weight in the config).",
            raw,
            clamped,
        )
    return clamped


def _min_absolute_posterior(params: dict[str, Any]) -> float:
    """``FRAGMENT_MIN_ABSOLUTE_POSTERIOR`` (default 0.3; 0 = off).

    On by default as part of the evidence-trust package (see
    docs/user-guide/post-processing.md).
    """
    try:
        return max(0.0, float(params.get("FRAGMENT_MIN_ABSOLUTE_POSTERIOR", 0.3)))
    except (TypeError, ValueError):
        return 0.0


def _is_trusted_tier(frag_row, params: dict[str, Any]) -> bool:
    """True when the fragment has enough distinct trusted views to be seeded
    from trusted evidence (only ever true when the trust layer ran)."""
    n_views = frag_row.get("TrustedViews")
    if n_views is None or not np.isfinite(float(n_views)):
        return False
    return int(n_views) >= max(1, int(params.get("IDENTITY_TRUST_MIN_VIEWS", 1)))


def _never_isolated(frag_row) -> bool:
    """True when the trust layer ran on this fragment and found no view of it
    clear of other detections (TrustedViews == 0). Unknown counts are False."""
    n_views = frag_row.get("TrustedViews")
    try:
        n_views = float(n_views)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(n_views) and n_views <= 0)


def _fragment_support(
    frag_row, known_labels: list[str], params: dict[str, Any]
) -> dict[str, float]:
    """Per-label support the solver scores a fragment with.

    - Trusted tier (evidence-trust layer active and the fragment has at least
      ``IDENTITY_TRUST_MIN_VIEWS`` distinct trusted views): the mean over
      views of the ABSOLUTE posterior -- not renormalized over the known
      labels, so mass the classifier put on ``unknown``/non-identifying
      classes stays out of every label's support.
    - Otherwise: the relative, known-label-renormalized
      :func:`_combined_support`.

    Either way, when the fragment has cache evidence, a label whose ABSOLUTE
    mean posterior over the fragment (``MeanCNNProbs``, which keeps the
    ``unknown`` mass in the denominator) is below
    ``FRAGMENT_MIN_ABSOLUTE_POSTERIOR`` gets zero support. Relative
    support alone cannot tell "0.9 of a 0.05 posterior" from "0.9 of a 0.95
    posterior": renormalizing over the known labels makes a long fragment
    whose every frame says "probably no identity" read as near-certain.
    """
    if _is_trusted_tier(frag_row, params):
        support = dict(frag_row.get("TrustedSupport") or {})
        absolute = support
    else:
        support = _combined_support(frag_row, known_labels, params)
        absolute = frag_row.get("MeanCNNProbs") or {}
    gate = _min_absolute_posterior(params)
    if gate <= 0.0 or not absolute:
        # No cache evidence at all (e.g. no sidecar, or rows with no
        # DetectionID): there is no absolute posterior to gate on, and the
        # fragment keeps whatever the online prior alone supports, as before.
        return support
    return {
        lbl: (v if float(absolute.get(lbl, 0.0)) >= gate else 0.0)
        for lbl, v in support.items()
    }


def _seed_mass(frag_row, support: dict[str, float], duration: float, params) -> float:
    """Seeding / Unknown-rescue priority of one fragment (higher first).

    Trusted tier: ``distinct trusted views x top support``. Otherwise
    ``duration x top evidence``, where the evidence is the fragment's
    ABSOLUTE mean posterior on its top-support label when
    ``FRAGMENT_ABSOLUTE_SEEDING`` is on (default on) -- so a long fragment
    whose relative support saturated on weak absolute evidence does not
    seed ahead of a shorter, genuinely identified one -- and the relative
    top support otherwise (the historical key).
    """
    top_label = max(support, key=support.get) if support else None
    top = float(support[top_label]) if top_label is not None else 0.0
    if _is_trusted_tier(frag_row, params):
        return float(frag_row.get("TrustedViews") or 0) * top
    if top_label is not None and bool(params.get("FRAGMENT_ABSOLUTE_SEEDING", True)):
        if top <= 0.0:
            return 0.0
        top = float((frag_row.get("MeanCNNProbs") or {}).get(top_label, 0.0))
    return _evidence_mass(duration, top)


def detect_identity_changepoints(
    smoothed_by_traj: dict[Any, list[tuple[int, np.ndarray]]],
    catalog: IdentityCatalog,
    params: dict[str, Any],
) -> dict[Any, list[int]]:
    """Return {traj_id: [split_frame_indices]} using PELT on the smoothed
    per-frame identity posterior (Phase 5 Task 2's forward-backward
    smoothing output), not the ``CNN_*_Prob`` CSV columns.

    Each split_frame_index is the *inclusive end* (last FrameID) of a segment.
    ``build_fragments`` treats these as inclusive boundaries: segment k spans
    FrameIDs [split_indices[k-1]+1, split_indices[k]].
    Trajectories with no evidence or fewer than min_fragment_frames*2
    rows are returned with no splits.

    PELT model is read from params["PELT_MODEL"] (l1 / l2 / rbf; default rbf).

    Args:
        smoothed_by_traj: ``{TrajectoryID: [(FrameID, smoothed_log_probs), ...]}``,
            e.g. ``zip(frame_ids, smooth_trajectory_posteriors(...))`` per
            trajectory (see ``identity/smoothing.py``). Each ``smoothed_log_probs``
            is a normalized log-posterior over the full catalog (``unknown`` at
            index 0, known labels at 1..N). Sequences need not be pre-sorted by
            FrameID; this function sorts defensively.
        catalog: the identity catalog the smoothed posteriors are indexed
            against (used only to size the known-label slice of the signal).
        params: see module docstring; keys ``CHANGEPOINT_PENALTY``,
            ``MIN_FRAGMENT_FRAMES``, ``PELT_MODEL``.
    """
    try:
        import ruptures as rpt
    except ImportError:
        log.warning(
            "ruptures not installed; changepoint detection skipped — install ruptures>=1.1"
        )
        return {}

    penalty = float(params.get("CHANGEPOINT_PENALTY", 3.0))
    min_frames = int(params.get("MIN_FRAGMENT_FRAMES", 5))
    pelt_model = str(params.get("PELT_MODEL", "rbf")).lower()
    if pelt_model not in ("l1", "l2", "rbf"):
        pelt_model = "rbf"

    if len(catalog.labels) <= 1:
        return {}

    result: dict[Any, list[int]] = {}

    for traj_id, sequence in smoothed_by_traj.items():
        if len(sequence) < min_frames * 2:
            continue

        ordered = sorted(sequence, key=lambda item: item[0])
        frame_ids = np.array([frame_id for frame_id, _ in ordered])
        log_probs = np.stack([lp for _, lp in ordered]).astype(np.float64)
        # Guard against NaN/inf leaking in from upstream evidence/smoothing
        # (e.g. a degenerate all-zero-mass fusion) before the softmax below --
        # real cache-sourced wiring (Task 5) must never let a non-finite value
        # propagate into ruptures.
        log_probs = np.nan_to_num(log_probs, nan=-700.0, posinf=700.0, neginf=-700.0)

        # Known-label probabilities (exp of the smoothed log-posterior),
        # dropping the leading `unknown` column -- mirrors the old CNN_*_Prob
        # column set (one column per known identity label).
        probs = np.exp(log_probs - log_probs.max(axis=1, keepdims=True))
        probs /= np.clip(probs.sum(axis=1, keepdims=True), 1e-300, None)
        signal = probs[:, 1:]

        # The signal is a probability simplex slice in [0, 1]; the penalty is in
        # those units. Per-trajectory z-scoring made the penalty's units
        # trajectory-dependent and inflated float noise on constant posteriors
        # into unit-variance "signal" (660 splits on 128 tracks, 2026-08-27).

        try:
            splits = (
                rpt.Pelt(model=pelt_model, min_size=min_frames, jump=1)
                .fit(signal)
                .predict(pen=penalty)
            )
        except Exception as exc:
            log.warning("PELT failed for traj %s: %s", traj_id, exc)
            continue

        # ruptures returns end-of-segment indices (1-indexed frame position in
        # `ordered`). Convert to FrameID values (drop the final sentinel which
        # equals len).
        split_frames = [
            int(frame_ids[s - 1]) for s in splits[:-1] if s < len(frame_ids)
        ]
        if split_frames:
            result[traj_id] = split_frames

    return result


def detect_trusted_label_switches(
    df: pd.DataFrame,
    raw_evidence_by_traj: dict[Any, list[tuple[int, np.ndarray]]],
    evidence_trust: Any,
) -> dict[Any, list[int]]:
    """``{TrajectoryID: [inclusive segment ends]}`` from TRUSTED evidence only.

    The replacement for :func:`detect_identity_changepoints` when the
    evidence-trust layer is active. PELT on every frame's smoothed posterior
    splits on any distribution change -- including the ones crowding and
    occlusion cause -- with a constant penalty. Here a trajectory is split
    only where its distinct trusted views switch from confidently one label
    to confidently another, by an evidence log-odds margin
    (``IDENTITY_TRUST_SPLIT_*``, see ``evidence_trust.find_label_switches``).
    Each cut is then moved into the contact between the two labels' confident
    views, when there is one (``evidence_trust.snap_cuts_to_contacts``): the
    evidence can change before the animals actually touch and swap.
    """
    from hydra_suite.core.individual.identity.evidence_trust import (
        find_label_switches,
        fragment_views,
        snap_cuts_to_contacts,
    )

    result: dict[Any, list[int]] = {}
    if not raw_evidence_by_traj or df is None or df.empty:
        return result
    for traj_id, grp in df.groupby("TrajectoryID", sort=False):
        seq = raw_evidence_by_traj.get(traj_id)
        if not seq:
            continue
        views = fragment_views(grp, seq, evidence_trust)
        cuts = find_label_switches(views, evidence_trust.settings)
        cuts = snap_cuts_to_contacts(grp, views, cuts, evidence_trust)
        if cuts:
            result[traj_id] = cuts
    return result


def detect_contact_label_switches(
    df: pd.DataFrame,
    raw_evidence_by_traj: dict[Any, list[tuple[int, np.ndarray]]],
    evidence_trust: Any,
) -> dict[Any, list[int]]:
    """``{TrajectoryID: [inclusive segment ends]}`` at contacts across which
    the identity evidence switches label (``IDENTITY_TRUST_CONTACT_*``, see
    ``evidence_trust.find_contact_switches``)."""
    from hydra_suite.core.individual.identity.evidence_trust import (
        find_contact_switches,
    )

    result: dict[Any, list[int]] = {}
    if not raw_evidence_by_traj or df is None or df.empty:
        return result
    for traj_id, grp in df.groupby("TrajectoryID", sort=False):
        seq = raw_evidence_by_traj.get(traj_id)
        if not seq:
            continue
        cuts = find_contact_switches(grp, seq, evidence_trust)
        if cuts:
            result[traj_id] = cuts
    return result


def _drop_detectionless_split_pieces(
    df: pd.DataFrame, changepoints: dict[Any, list[int]]
) -> pd.DataFrame:
    """Drop pieces of split trajectories that contain no detection.

    A cut at an occlusion (e.g. a contact-gated switch, where rows without a
    detection count as contact) leaves the occluded stretch as a piece of its
    own. With no detection in it, that piece is only predicted positions
    between two different animals' tracks: it describes no animal, so it is
    removed instead of being emitted as an unlabelled track.
    """
    if "DetectionID" not in df.columns or "OriginalTrajectoryID" not in df.columns:
        return df
    split_ids = {tid for tid, cuts in changepoints.items() if cuts}
    if not split_ids:
        return df
    pieces = df[df["OriginalTrajectoryID"].isin(split_ids)]
    has_det = pd.to_numeric(pieces["DetectionID"], errors="coerce").notna()
    real = has_det.groupby(pieces["TrajectoryID"]).any()
    empty = real.index[~real.to_numpy()]
    if not len(empty):
        return df
    drop = df["TrajectoryID"].isin(empty)
    log.info(
        "fragment_solver: dropped %d split piece(s) (%d rows) with no detection.",
        len(empty),
        int(drop.sum()),
    )
    return df[~drop].reset_index(drop=True)


def split_trajectories_at_changepoints(
    df: pd.DataFrame,
    changepoints: dict[Any, list[int]],
    params: dict[str, Any],
    trajectory_id_floor: int | None = None,
) -> pd.DataFrame:
    """Split trajectories at PELT-detected changepoints, assigning new TrajectoryIDs.

    New IDs start above ``max(df.TrajectoryID)`` and at or above
    ``trajectory_id_floor`` -- the caller's way of keeping IDs unique when
    several frames (e.g. arenas) are split independently and concatenated.

    Each value in changepoints is a list of FrameID values that are the
    *inclusive end* of a segment (same convention as detect_identity_changepoints).
    Sub-segments shorter than MIN_FRAGMENT_FRAMES rows are merged into their
    neighbour (never dropped).
    OriginalTrajectoryID is set to the pre-split TrajectoryID on all rows.
    Trajectories with no changepoints pass through unchanged.
    """
    min_frames = int(params.get("MIN_FRAGMENT_FRAMES", 5))

    to_split = {tid: sorted(sfs) for tid, sfs in changepoints.items() if sfs}
    if not to_split:
        out = df.copy()
        if "OriginalTrajectoryID" not in out.columns:
            out["OriginalTrajectoryID"] = out["TrajectoryID"]
        return out

    out = df.copy()
    if "OriginalTrajectoryID" not in out.columns:
        out["OriginalTrajectoryID"] = out["TrajectoryID"]

    next_id = _next_trajectory_id(out, trajectory_id_floor)

    unchanged = out[~out["TrajectoryID"].isin(to_split)].copy()
    parts: list[pd.DataFrame] = [unchanged]

    for traj_id, split_frames in to_split.items():
        grp = out[out["TrajectoryID"] == traj_id].sort_values("FrameID")
        if grp.empty:
            continue

        first_frame = int(grp["FrameID"].min())
        last_frame = int(grp["FrameID"].max())

        # Build inclusive (start, end) boundaries from split_frames.
        boundaries: list[tuple[int, int]] = []
        prev = first_frame
        for sf in split_frames:
            if prev <= sf < last_frame:
                boundaries.append((prev, sf))
                prev = sf + 1
        boundaries.append((prev, last_frame))

        segments: list[pd.DataFrame] = []
        for start_f, end_f in boundaries:
            seg = grp[(grp["FrameID"] >= start_f) & (grp["FrameID"] <= end_f)]
            if seg.empty:
                continue
            if len(seg) < min_frames and segments:
                segments[-1] = pd.concat([segments[-1], seg])  # fold into previous
            elif len(seg) < min_frames:
                segments.append(seg)  # leading remnant: fold into next
                continue
            elif segments and len(segments[-1]) < min_frames:
                segments[-1] = pd.concat([segments[-1], seg])
            else:
                segments.append(seg)
        for seg in segments:
            seg = seg.copy()
            seg["TrajectoryID"] = next_id
            seg["OriginalTrajectoryID"] = traj_id
            next_id += 1
            parts.append(seg)

    result = pd.concat(parts, ignore_index=True)
    result = result.sort_values(["TrajectoryID", "FrameID"], kind="stable").reset_index(
        drop=True
    )
    return result


def _spatial_score_for_fragment(
    frag: pd.Series,
    identity: str,
    schedule: dict[str, list[dict]],
    max_velocity: float,
    no_neighbor_score: float = 0.3,
    max_bridge_gap: int = 30,
    *,
    veto_speed: float | None = None,
    veto_slack: float = 0.0,
    veto_envelope: MotionEnvelope | None = None,
) -> tuple[float, bool]:
    """Velocity-based spatial continuity score against nearest neighboring segment.

    Returns (score, has_neighbors).

    Scoring:
    - Hard veto: the jump to the previous / next same-label segment must pass
      ``_jump_allowed`` on the REAL gap (``veto_speed`` px/frame, default
      ``max_velocity``, plus ``veto_slack`` px, capped by ``veto_envelope``
      when given); otherwise return (0.0, True)
      -- physically implausible, caller should mark ineligible.
    - Otherwise: score = exp(-2 * min(1, velocity / max_velocity)^2) with
      velocity = dist / min(gap, ``max_bridge_gap``). A velocity-space
      Gaussian with max_velocity as one sigma; scores range from ~1.0
      (stationary) through ~0.61 (half max) to ~0.14 (at or above max).
    - When has_neighbors is False the spatial score cannot be trusted;
      the caller should use evidence-only scoring.
    """
    if veto_speed is None:
        veto_speed = max_velocity
    t0 = int(frag["StartFrame"])
    t1 = int(frag["EndFrame"])
    x0, y0 = float(frag["StartX"]), float(frag["StartY"])
    x1, y1 = float(frag["EndX"]), float(frag["EndY"])
    segs = schedule.get(identity, [])
    term_scores: list[float] = []
    cap = max(1, int(max_bridge_gap))

    prior = max(
        (s for s in segs if s["end_frame"] < t0),
        key=lambda s: s["end_frame"],
        default=None,
    )
    if prior and all(
        math.isfinite(v) for v in [x0, y0, prior["end_X"], prior["end_Y"]]
    ):
        gap = max(1, t0 - prior["end_frame"])
        dist = math.hypot(x0 - prior["end_X"], y0 - prior["end_Y"])
        if not _jump_allowed(dist, gap, veto_speed, veto_slack, veto_envelope):
            return 0.0, True  # physically implausible — hard veto
        term_scores.append(_continuity_score(dist / min(gap, cap), max_velocity))

    following = min(
        (s for s in segs if s["start_frame"] > t1),
        key=lambda s: s["start_frame"],
        default=None,
    )
    if following and all(
        math.isfinite(v) for v in [x1, y1, following["start_X"], following["start_Y"]]
    ):
        gap = max(1, following["start_frame"] - t1)
        dist = math.hypot(x1 - following["start_X"], y1 - following["start_Y"])
        if not _jump_allowed(dist, gap, veto_speed, veto_slack, veto_envelope):
            return 0.0, True  # physically implausible — hard veto
        term_scores.append(_continuity_score(dist / min(gap, cap), max_velocity))

    if term_scores:
        return float(np.mean(term_scores)), True
    return no_neighbor_score, False


def _continuity_score(velocity: float, max_velocity: float) -> float:
    ratio = min(1.0, velocity / max_velocity) if max_velocity > 0 else 1.0
    return math.exp(-2.0 * ratio**2)


def _jump_allowed(
    dist: float,
    gap: int,
    speed: float,
    slack: float,
    envelope: MotionEnvelope | None = None,
) -> bool:
    """Can one animal cover ``dist`` px in ``gap`` frames?

    ``dist <= slack + speed * gap`` on the real gap: ``speed`` (px/frame) is a
    sustained bound, ``slack`` (px) absorbs centroid jitter and a short burst.
    With ``envelope`` (the run's own farthest within-track move per gap), the
    straight line is capped by it: over long gaps a burst speed is not
    sustainable, and the envelope is what the animals actually did.
    """
    gap = max(1, int(gap))
    reach = speed * gap
    if envelope is not None:
        reach = min(reach, envelope.cap(gap))
    return dist <= slack + reach


def identity_jump_limits(params: dict[str, Any]) -> tuple[float, float]:
    """``(speed px/frame, slack px)`` of the identity solver's same-animal rule.

    ``IDENTITY_MAX_SPEED`` is the solver's own speed (px/frame; the config sets
    it in body sizes/s, default 10). It is NOT ``MAX_VELOCITY_BREAK``: that
    one splits tracks at a single fast step, so it must sit well above the
    fastest real step, while this bounds sustained displacement across a gap.
    Params without it (hand-built dicts) fall back to ``MAX_VELOCITY_BREAK``.
    Slack is ``IDENTITY_VETO_SLACK_BODY`` (default 3) x ``REFERENCE_BODY_SIZE``,
    0 when no body size is known.
    """

    def _f(key, default):
        try:
            value = params.get(key)
            return default if value is None else float(value)
        except (TypeError, ValueError):
            return default

    speed = _f("IDENTITY_MAX_SPEED", None)
    if speed is None or speed <= 0:
        speed = _f("MAX_VELOCITY_BREAK", 50.0)
    body = _f("REFERENCE_BODY_SIZE", 0.0)
    mult = _f("IDENTITY_VETO_SLACK_BODY", 3.0)
    slack = body * mult if body > 0 and mult > 0 else 0.0
    return speed, slack


def _seg_from_row(row: pd.Series) -> dict:
    return {
        "start_frame": int(row["StartFrame"]),
        "end_frame": int(row["EndFrame"]),
        "start_X": float(row["StartX"]),
        "start_Y": float(row["StartY"]),
        "end_X": float(row["EndX"]),
        "end_Y": float(row["EndY"]),
    }


def _evidence_mass(duration: float, top_support: float) -> float:
    """Descending-mass seeding key: duration x top per-label support.

    A long, confidently-evidenced fragment is seeded (and rescued) before a
    short, weakly-evidenced one, so it claims its label first rather than
    losing a race to whichever short fragment the old component-Hungarian
    step happened to grant a slot to.
    """
    return float(duration) * float(top_support)


def handoff_limits(params: dict[str, Any]) -> tuple[int, float]:
    """``(max_frames, max_fraction)`` of detection-backed overlap that two
    same-label fragments may share and still count as a hand-off.

    When a track loses its animal it coasts on predictions for a few frames
    while a new track already holds the animal, and both passes can keep a few
    detection-backed frames on each side of the hand-off. Such an overlap is
    not evidence of two animals. It stays a conflict once it exceeds either
    ``IDENTITY_HANDOFF_MAX_SECONDS`` (default 1.5 s, converted with ``FPS``;
    15 frames without a frame rate) or ``IDENTITY_HANDOFF_MAX_FRACTION``
    (default 0.25) of the shorter fragment's detection-backed frames.
    """

    def _value(key, default):
        raw = params.get(key)
        if raw is None:
            return default
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return default
        return value if value >= 0 else default

    seconds = _value("IDENTITY_HANDOFF_MAX_SECONDS", 1.5)
    fps = _value("FPS", 0.0)
    frames = int(round(seconds * fps)) if fps > 0 else int(round(10 * seconds))
    return max(0, frames), _value("IDENTITY_HANDOFF_MAX_FRACTION", 0.25)


def handoff_max_distance(params: dict[str, Any]) -> float | None:
    """Largest distance (px) between two same-label fragments' detections on a
    shared frame for the overlap to still count as a hand-off of ONE animal.

    ``IDENTITY_HANDOFF_MAX_DISTANCE_BODY`` (default 2.0) x ``REFERENCE_BODY_SIZE``.
    Two detections farther apart on the same frame are two animals, so the
    fragments conflict however few frames they share. ``None`` (no body size
    known) disables the check.
    """
    try:
        body = float(params.get("REFERENCE_BODY_SIZE") or 0.0)
        mult = float(params.get("IDENTITY_HANDOFF_MAX_DISTANCE_BODY", 2.0))
    except (TypeError, ValueError):
        return None
    if body <= 0 or mult <= 0:
        return None
    return body * mult


def handoff_edge_max_distance(params: dict[str, Any]) -> float | None:
    """Distance limit (px) on shared frames when the overlap is an EDGE hand-off.

    When one fragment ends just after the next one starts (neither span holds
    the other), the old track often slides off its animal onto a neighbour for
    its last few frames while the new track already holds the animal, so the
    two detections sit a body length or two apart. Judging that as two animals
    leaves a long, well-read fragment without its label for the sake of a few
    edge frames. ``IDENTITY_HANDOFF_EDGE_DISTANCE_BODY`` (default 3.0, the
    jump rule's slack) x ``REFERENCE_BODY_SIZE``; never below the ordinary
    hand-off distance. ``None`` when no body size is known.
    """
    base = handoff_max_distance(params)
    if base is None:
        return None
    try:
        mult = float(params.get("IDENTITY_HANDOFF_EDGE_DISTANCE_BODY", 3.0))
    except (TypeError, ValueError):
        return base
    body = float(params.get("REFERENCE_BODY_SIZE") or 0.0)
    return max(base, body * mult) if mult > 0 else base


def _iterative_assign(
    frags: pd.DataFrame,
    known_labels: list[str],
    params: dict[str, Any],
    _debug_counts: dict[str, Any] | None = None,
    detected_frames: list[frozenset] | None = None,
    _whole_schedule_objective: bool = False,
    detected_positions: list[dict] | None = None,
    motion_envelope: MotionEnvelope | None = None,
) -> dict[int, str | None]:
    """Mass-first seeding + doubt-ordered refinement with exact-objective
    multi-blocker displacement.

    Replaces the old component-Hungarian base assignment
    (``_base_assignment_via_substrate``, deleted): on any multi-animal clip
    the temporal-overlap connected components collapse to one giant
    component (every fragment overlaps some other fragment transitively),
    so the base step degenerated into every fragment competing for every
    label as if simultaneously visible, gated at a display threshold
    nothing could clear. This function never routes through that solver.

    Algorithm:
    1. **Mass-first seeding**: fragments are visited in descending
       ``_evidence_mass`` (duration x top support) order and each greedily
       claims its best free, unvetoed label. A label is a *candidate* for a
       fragment at all only if its support clears ``FRAGMENT_MIN_SUPPORT``
       and it ranks in the fragment's top ``FRAGMENT_TOP_K`` labels by
       support. For an untiered fragment that support is RELATIVE
       (renormalized over the known labels, see ``_combined_support``), so
       ``FRAGMENT_MIN_SUPPORT`` is a relative floor; the absolute floor is
       ``FRAGMENT_MIN_ABSOLUTE_POSTERIOR`` (see ``_fragment_support``).
       With the evidence-trust layer active, fragments with trusted views
       (the trusted tier) all seed before any other fragment, and an
       untrusted-tier fragment may never displace a trusted-tier one -- it
       can only take labels the trusted tier left free. Seeding
       long/confident fragments first means a 700-frame 0.999-evidence
       track claims its label before a swarm of short noisy fragments ever
       gets a turn — the inverse of the old doubt-ordered-only walk, which
       let short fragments grab labels first via the (broken) base step.
    2. **Doubt-ordered refinement**: fragments are revisited in descending
       doubt (low stability x short length x poor spatial fit, plus an
       Unknown bonus). A direct flip to a free/better label is accepted
       when it clears ``ASSIGNMENT_MARGIN_THRESHOLD``. When every
       candidate is blocked, ``_try_displacement`` evaluates evicting the
       blocker(s) (up to ``FRAGMENT_MAX_BLOCKERS``) and re-homing them to
       their own best remaining label.
    3. **Unknown rescue**: any fragment still unassigned after refinement
       (e.g. it never won its label during seeding) gets one more direct or
       displacing attempt, again in descending mass order.

    Termination argument (both move types): define the exact objective as
    ``sum(_score(j, current[j]) for j in touched)`` over a touched set that
    is FIXED before the tentative move is applied (never recomputed
    afterward — recomputing it after enlarging the schedule is exactly the
    asymmetry bug this code used to have: it made ``j_after`` sum over more
    fragments than ``j_before`` did, inflating the apparent gain). For a
    direct flip (no blocker), touched is ``schedule[cur] ∪ schedule[c] ∪
    {i}`` — the mover is always included explicitly, even when
    ``current[i] is None``, so an unassigned mover's own gain is never
    dropped. For a displacement, touched is the whole schedule
    (``range(n)``): the true minimal closure needs each evicted blocker's
    post-move re-homing (``best_alt_for_j``), which isn't known until the
    move is tentatively applied, and at this fragment scale (at most a few
    dozen) using the whole schedule is cheap and trivially a superset of any
    minimal closure, so it's simplest and still exact for this comparison.
    Both moves accept iff this fixed-set objective rises by at least
    ``monotone_eps`` between the before and after evaluations (floored at
    ``1e-3`` so a caller cannot request ASSIGNMENT_MARGIN_THRESHOLD=0 and
    accept infinitesimal or floating-point-noise "improvements"). Every
    per-fragment score is bounded in ``[0, 1]`` (``_score`` returns
    ``evidence * spatial_factor * length_factor`` — a product of three
    terms each in ``[0, 1]``), so the whole-schedule objective
    ``sum(_score(i, current[i]) for i in range(n))`` is bounded above by
    ``n``. Since every accepted move strictly increases that bounded
    monotone quantity by a fixed floor, only finitely many
    (``<= n / monotone_eps``) moves can be accepted in total — the
    refinement pass cannot cycle or loop forever on its own.
    ``FRAGMENT_MAX_PASSES`` remains a hard cap regardless, since a pass can
    also do no-op work (recomputing without flipping) and since this bound
    guarantees termination of accepted moves within a pass, not of the
    outer pass loop's fixed-point check ("no flips this pass").

    ``_debug_counts``: test-only observability hook. When given a dict, this
    function increments ``_debug_counts["displacements"]`` on every accepted
    multi-blocker displacement and ``_debug_counts["direct_flips"]`` on every
    accepted direct flip, so tests can assert a specific move type actually
    fired rather than inferring it indirectly from the final assignment.
    Production callers pass ``None`` (the default) and pay no cost.

    ``detected_frames``: per-fragment frames backed by a real detection.
    When given, two fragments conflict only if their detection-backed overlap
    exceeds the hand-off limits (``handoff_limits``); predicted rows are not
    evidence of a second animal. Without it, any frame overlap conflicts.

    ``detected_positions``: per-fragment ``{frame: (x, y)}`` of those detections.
    When given (and ``handoff_max_distance`` is known), a shared frame whose two
    detections are farther apart than that distance makes the pair conflict:
    two detections in different places on one frame are two animals.

    Returns ``{frag_index: assigned_label_or_None}`` (None means Unknown).
    """
    length_w = _length_weight(params)
    max_vel = float(params.get("MAX_VELOCITY_BREAK", 50.0))
    max_bridge_gap = max(1, int(params.get("MAX_BRIDGE_GAP_FRAMES", 30)))
    jump_speed, jump_slack = identity_jump_limits(params)
    no_neighbor_score = float(params.get("SPATIAL_NO_NEIGHBOR_SCORE", 0.3))
    spatial_veto = float(params.get("FRAGMENT_SPATIAL_VETO_THRESHOLD", 0.05))
    monotone_eps = max(1e-3, float(params.get("ASSIGNMENT_MARGIN_THRESHOLD", 0.10)))
    top_k = max(1, int(params.get("FRAGMENT_TOP_K", 3)))
    # TrustedViews is only added when the trust layer actually ran (enabled
    # AND geometry available); an inactive layer keeps the untiered path.
    if (
        params.get("IDENTITY_EVIDENCE_TRUST", True)
        and params.get("IDENTITY_TRUST_TOP_LABEL_ONLY", True)
        and "TrustedViews" in frags.columns
    ):
        # No runner-up fallback: a fragment whose best label is held stays
        # unknown instead of taking a lookalike label (blue_yellow for
        # green_yellow) that the real holder already owns.
        top_k = 1
    max_passes = max(1, int(params.get("FRAGMENT_MAX_PASSES", 10)))
    min_support = float(params.get("FRAGMENT_MIN_SUPPORT", 0.5))
    # Trusted-tier support is ABSOLUTE (unknown mass kept), so it gets its own
    # absolute floor; FRAGMENT_MIN_SUPPORT stays the relative floor of the
    # untiered path. Without this, honest-but-moderate trusted evidence
    # (0.45 on one label, 0.5 unknown) would never be a candidate while its
    # untiered twin reads as 0.9 relative support.
    trust_min_support = max(
        float(params.get("IDENTITY_TRUST_MIN_SUPPORT", 0.3)),
        _min_absolute_posterior(params),
    )
    max_blockers = max(1, int(params.get("FRAGMENT_MAX_BLOCKERS", 4)))
    unknown_doubt_bonus = float(params.get("FRAGMENT_UNKNOWN_DOUBT_BONUS", 0.5))

    n = len(frags)
    if n == 0:
        return {}

    # Plain dicts and arrays: pandas row access dominated the run time on
    # clips with thousands of fragments.
    rows = frags.to_dict("records")
    starts = np.array([int(r["StartFrame"]) for r in rows], dtype=np.int64)
    ends = np.array([int(r["EndFrame"]) for r in rows], dtype=np.int64)
    durations = np.array(
        [max(1, int(r["EndFrame"]) - int(r["StartFrame"]) + 1) for r in rows],
        dtype=np.float64,
    )
    log_max = math.log1p(float(durations.max()))
    length_scales = (
        np.log1p(durations) / log_max
        if log_max > 1e-9
        else np.ones(n, dtype=np.float64)
    )
    length_factors = 1.0 - length_w * (1.0 - length_scales)
    supports = [_fragment_support(r, known_labels, params) for r in rows]
    trusted_tier = np.array([_is_trusted_tier(r, params) for r in rows], dtype=bool)
    seed_mass = np.array(
        [_seed_mass(r, supports[i], durations[i], params) for i, r in enumerate(rows)],
        dtype=np.float64,
    )
    stabilities = np.array(
        [float(r.get("Stability", 0.0)) for r in rows], dtype=np.float64
    )
    segs = [_seg_from_row(r) for r in rows]
    candidates_of: list[list[str]] = [
        [
            lbl
            for lbl in sorted(known_labels, key=lambda lbl: -supports[i].get(lbl, 0.0))[
                :top_k
            ]
            if supports[i].get(lbl, 0.0)
            >= (trust_min_support if trusted_tier[i] else min_support)
        ]
        for i in range(n)
    ]
    # Fragments the trust layer never saw clear of other detections are, in
    # dense piles, mostly partial or spurious detections whose crowded reads
    # name the wrong ant. Opt-out: give them no candidate at all.
    if (
        not params.get("IDENTITY_TRUST_LABEL_CROWD_FRAGMENTS", True)
        and params.get("IDENTITY_EVIDENCE_TRUST", True)
        and "TrustedViews" in frags.columns
    ):
        for i, r in enumerate(rows):
            if _never_isolated(r):
                candidates_of[i] = []

    current: list[str | None] = [None] * n
    schedule: dict[str, list[int]] = {lbl: [] for lbl in known_labels}

    handoff_frames, handoff_fraction = handoff_limits(params)
    handoff_dist = handoff_max_distance(params)
    edge_dist = handoff_edge_max_distance(params)
    conflict_cache: dict[tuple[int, int], bool] = {}

    def _overlaps(i: int, j: int) -> bool:
        if not (starts[i] <= ends[j] and starts[j] <= ends[i]):
            return False
        if detected_frames is None:
            return True
        key = (i, j) if i < j else (j, i)
        if key not in conflict_cache:
            a, b = detected_frames[i], detected_frames[j]
            shared = len(a & b)
            shorter = min(len(a), len(b))
            # A fragment with no detection at all gives no hand-off evidence.
            conflict = (
                shorter == 0
                or shared > handoff_frames
                or shared > handoff_fraction * shorter
            )
            if not conflict and handoff_dist is not None and detected_positions:
                # An edge hand-off (one fragment's tail over the next one's
                # head) may be a little farther apart than a nested overlap.
                staggered = (starts[i] < starts[j]) == (ends[i] < ends[j]) and (
                    starts[i] != starts[j] and ends[i] != ends[j]
                )
                limit = edge_dist if staggered and edge_dist else handoff_dist
                pa, pb = detected_positions[i], detected_positions[j]
                for f in a & b:
                    xa, ya = pa.get(f, (math.nan, math.nan))
                    xb, yb = pb.get(f, (math.nan, math.nan))
                    if math.hypot(xa - xb, ya - yb) > limit:
                        conflict = True
                        break
            if not conflict and detected_positions:
                conflict = not _interleave_is_one_animal(i, j)
            conflict_cache[key] = conflict
        return conflict_cache[key]

    sorted_detected: dict[int, np.ndarray] = {}

    def _sorted_frames(i: int) -> np.ndarray:
        if i not in sorted_detected:
            sorted_detected[i] = np.fromiter(
                sorted(detected_positions[i]), dtype=np.int64
            )
        return sorted_detected[i]

    def _interleave_is_one_animal(i: int, j: int) -> bool:
        """Time-overlapping same-label fragments are one animal only if it can
        get from each one's detections to the other's: every switch between
        them across the overlap -- including into and out of a hole in the
        longer one -- must pass ``_jump_allowed``."""
        lo, hi = max(starts[i], starts[j]), min(ends[i], ends[j])
        seq = []
        for k in (i, j):
            frames = _sorted_frames(k)
            a = max(0, int(np.searchsorted(frames, lo, side="left")) - 1)
            b = min(len(frames), int(np.searchsorted(frames, hi, side="right")) + 1)
            pos = detected_positions[k]
            seq.extend((int(f), k, pos[int(f)]) for f in frames[a:b])
        seq.sort(key=lambda e: (e[0], e[1]))
        for (f0, k0, (x0, y0)), (f1, k1, (x1, y1)) in zip(seq, seq[1:]):
            if k0 == k1 or f1 == f0:
                continue  # same fragment, or a shared frame (hand-off check)
            if not _jump_allowed(
                math.hypot(x1 - x0, y1 - y0),
                f1 - f0,
                jump_speed,
                jump_slack,
                motion_envelope,
            ):
                return False
        return True

    def _blockers(i: int, label: str) -> list[int]:
        return [j for j in schedule[label] if j != i and _overlaps(i, j)]

    def _score(i: int, label: str | None) -> float:
        """Score of fragment i under ``label`` given the CURRENT schedule (i
        excluded). Returns 0.0 when unassigned, blocked (temporal-overlap
        collision), or spatially vetoed."""
        if label is None:
            return 0.0
        if _blockers(i, label):
            return 0.0
        sched = {label: [segs[j] for j in schedule[label] if j != i]}
        spatial_s, has_nb = _spatial_score_for_fragment(
            rows[i],
            label,
            sched,
            max_vel,
            no_neighbor_score,
            max_bridge_gap,
            veto_speed=jump_speed,
            veto_slack=jump_slack,
            veto_envelope=motion_envelope,
        )
        if has_nb and spatial_s < spatial_veto:
            return 0.0
        evidence = float(supports[i].get(label, 0.0))
        raw = evidence * spatial_s if has_nb else evidence
        return float(raw * length_factors[i])

    def _commit(i: int, label: str | None) -> None:
        cur = current[i]
        if cur is not None:
            schedule[cur].remove(i)
        if label is not None:
            schedule[label].append(i)
        current[i] = label

    def _objective(touched: set[int]) -> float:
        return sum(_score(j, current[j]) for j in touched)

    def _affected(label_a: str | None, label_b: str | None, extra) -> set[int]:
        s = set(extra)
        for lbl in (label_a, label_b):
            if lbl is not None:
                s.update(schedule[lbl])
        return s

    def _best_alternative(j: int, exclude: str | None) -> tuple[float, str | None]:
        best_s, best_l = 0.0, None
        for c in candidates_of[j]:
            if c == exclude:
                continue
            s = _score(j, c)
            if s > best_s:
                best_s, best_l = s, c
        return best_s, best_l

    def _try_displacement(i: int, c: str) -> bool:
        """Tentatively give ``c`` to fragment i, evicting and re-homing its
        blocker(s). Accept iff the exact objective rises by >= monotone_eps
        between the pre-move and post-move states, evaluated over one FIXED
        touched set for both states.

        A fragment's score depends only on the schedule of its own label, so
        a move can change scores only for fragments holding one of the labels
        it touches: ``c``, the mover's and blockers' old labels, and the
        blockers' new labels (known once the move is tentatively applied).
        The touched set is every fragment holding any of those labels in
        either state, plus the mover and blockers -- exact, and independent
        of the clip's fragment count. ``_whole_schedule_objective`` scores
        every fragment instead (the original formulation; tests compare the
        two).
        """
        blockers = _blockers(i, c)
        if not blockers or len(blockers) > max_blockers:
            return False
        if not trusted_tier[i] and any(trusted_tier[j] for j in blockers):
            # Untrusted evidence never evicts trusted evidence.
            return False
        # Exact snapshots: a rejected move restores the original list order.
        # (The old path re-committed rejected fragments, moving them to the
        # tail of their label lists; blocker iteration order can depend on
        # that. 480 random problems gave identical results either way.)
        before_state = ({k: list(v) for k, v in schedule.items()}, list(current))

        def _restore_state(state) -> None:
            sched_copy, current_copy = state
            for k, v in sched_copy.items():
                schedule[k][:] = v
            current[:] = current_copy

        labels = {c, current[i], *(current[j] for j in blockers)}
        members_before = {j for lbl in labels if lbl is not None for j in schedule[lbl]}

        for j in blockers:
            _commit(j, None)
        _commit(i, c)
        new_labels: dict[int, str | None] = {}
        for j in blockers:
            _, alt = _best_alternative(j, c)
            new_labels[j] = alt
            _commit(j, alt)
        labels.update(new_labels.values())
        if any(
            new_labels[j] is None
            and trusted_tier[j] == trusted_tier[i]
            and seed_mass[j] > seed_mass[i]
            for j in blockers
        ):
            # Never strip a fragment of its only label for a lighter one in
            # the same tier. The summed score below counts every fragment in
            # [0, 1] whatever evidence stands behind it, so without this a
            # one-view misread nested in a 14,000-frame ant's span evicted
            # its 64 trusted views for +0.023 (Libby X2_d12), and the swarm
            # of short fragments that then filled the span exceeded
            # FRAGMENT_MAX_BLOCKERS, so the ant never got its label back.
            # Same mass order as seeding; a blocker that re-homes keeps a
            # label, so that move stays open.
            _restore_state(before_state)
            return False
        if _whole_schedule_objective:
            touched = set(range(n))
        else:
            touched = members_before | {i, *blockers}
            for lbl in labels:
                if lbl is not None:
                    touched.update(schedule[lbl])
        j_after = _objective(touched)
        accepted_score = _score(i, c)
        after_state = ({k: list(v) for k, v in schedule.items()}, list(current))

        # Score the pre-move state over the same touched set.
        _restore_state(before_state)
        j_before = _objective(touched)

        if j_after - j_before >= monotone_eps and accepted_score > 0.0:
            _restore_state(after_state)
            if _debug_counts is not None:
                _debug_counts["displacements"] = (
                    _debug_counts.get("displacements", 0) + 1
                )
                _debug_counts.setdefault("gains", []).append(j_after - j_before)
            return True
        return False

    # --- 1. mass-first seeding ---
    # Trusted tier first (no-op when the trust layer is off: every fragment
    # is then untiered), each tier by descending seed mass. ``sorted`` is
    # stable, so ties keep fragment order exactly as before.
    order = sorted(range(n), key=lambda i: (not trusted_tier[i], -seed_mass[i]))
    for i in order:
        for c in candidates_of[i]:
            if _score(i, c) > 0.0:
                _commit(i, c)
                break

    # --- 2. doubt-ordered refinement ---
    def _doubt(i: int) -> float:
        s_norm = 1.0 - float(stabilities[i])
        l_norm = 1.0 - float(length_scales[i])
        if current[i] is None:
            return s_norm * l_norm + unknown_doubt_bonus
        sched = {current[i]: [segs[j] for j in schedule[current[i]] if j != i]}
        spatial_s, has_nb = _spatial_score_for_fragment(
            rows[i],
            current[i],
            sched,
            max_vel,
            no_neighbor_score,
            max_bridge_gap,
            veto_speed=jump_speed,
            veto_slack=jump_slack,
            veto_envelope=motion_envelope,
        )
        fit = float(spatial_s) if has_nb else no_neighbor_score
        return s_norm * l_norm * (1.0 - fit)

    def _try_direct_flip(i: int) -> str | None:
        """Find the best free candidate label for fragment i using the exact
        objective over a fixed touched set (``schedule[cur] ∪ schedule[c] ∪
        {i}``, computed BEFORE the tentative move -- and always including
        ``i`` explicitly, even when ``current[i] is None``, so an unassigned
        mover's own gain is never dropped from the delta). A direct flip
        only considers labels with no blockers; blocked candidates are left
        for ``_try_displacement``. Returns the best accepted label, or None
        if no candidate clears ``monotone_eps``.
        """
        cur = current[i]
        best_l: str | None = None
        best_gain = 0.0
        for c in candidates_of[i]:
            if c == cur or _blockers(i, c):
                continue
            touched = _affected(cur, c, {i})
            j_before = _objective(touched)
            _commit(i, c)
            j_after = _objective(touched)
            _commit(i, cur)
            gain = j_after - j_before
            if gain >= monotone_eps and gain > best_gain:
                best_l, best_gain = c, gain
        return best_l

    for pass_idx in range(max_passes):
        flips = 0
        for i in sorted(range(n), key=lambda i: -_doubt(i)):
            cur = current[i]
            best_l = _try_direct_flip(i)
            if best_l is not None:
                whole_before = (
                    _objective(set(range(n))) if _debug_counts is not None else 0.0
                )
                _commit(i, best_l)
                flips += 1
                if _debug_counts is not None:
                    _debug_counts["direct_flips"] = (
                        _debug_counts.get("direct_flips", 0) + 1
                    )
                    whole_after = _objective(set(range(n)))
                    _debug_counts.setdefault("gains", []).append(
                        whole_after - whole_before
                    )
                continue
            for c in candidates_of[i]:
                if c != cur and _blockers(i, c) and _try_displacement(i, c):
                    flips += 1
                    break
        log.debug("iterative fragment solver pass %d: %d flips", pass_idx + 1, flips)
        if flips == 0:
            break
    else:
        log.warning(
            "Iterative fragment solver hit FRAGMENT_MAX_PASSES (%d) without convergence.",
            max_passes,
        )

    # --- 3. unknown rescue by descending mass (may displace) ---
    for i in sorted(
        (i for i in range(n) if current[i] is None),
        key=lambda i: (not trusted_tier[i], -seed_mass[i]),
    ):
        placed = False
        for c in candidates_of[i]:
            if _score(i, c) > 0.0:
                _commit(i, c)
                placed = True
                break
        if not placed:
            for c in candidates_of[i]:
                if _try_displacement(i, c):
                    break

    # --- 4. feasibility sweep ---
    # Moves are accepted on total-objective gain, so a move can leave another
    # fragment holding a label its own spatial veto (or a temporal conflict)
    # now rejects -- a label teleport. Drop such labels, weakest fragment
    # first, until every committed label is feasible; dropping one can make
    # its neighbours adjacent, hence the loop.
    while True:
        infeasible = [
            i
            for i in range(n)
            if current[i] is not None and _score(i, current[i]) <= 0.0
        ]
        if not infeasible:
            break
        weakest = min(infeasible, key=lambda i: (seed_mass[i], i))
        _commit(weakest, None)

    return {i: current[i] for i in range(n)}


def _evidence_dicts_for_fragment(
    known_labels: list[str],
    sequence: list[tuple[int, np.ndarray]],
) -> tuple[dict[str, float], dict[str, float], float]:
    """Build ``(MeanCNNProbs, CNNLogEvidence, Stability)`` for one fragment from
    cache-sourced (smoothed) per-frame catalog posteriors instead of the
    reconstructed ``CNN_*_Prob`` CSV columns.

    ``sequence`` is this fragment's slice of a Task-5-resolved
    ``evidence_by_traj`` sequence (already restricted to this fragment's own
    FrameID set by the caller): ``[(FrameID, catalog_log_probs), ...]``, each
    ``catalog_log_probs`` a normalized log-posterior over the full catalog
    (unknown at index 0). Rows with no matched cache evidence contribute
    nothing (frames simply absent from ``sequence``) -- "no evidence, no
    belief", matching Task 1/2's join semantics.

    ``CNNLogEvidence``'s convention (mean of per-row log-probabilities, i.e.
    a geometric mean, not the log of an arithmetic mean) is preserved from
    the CSV-based reconstruction so ``_iterative_assign``'s downstream
    weighted blend is unaffected by the evidence source.
    """
    if not sequence:
        return {}, {}, 0.0

    log_probs = np.stack([lp for _, lp in sequence]).astype(np.float64)
    known_log = log_probs[:, 1:]  # drop the leading `unknown` column
    known_probs = np.exp(known_log)

    mean_probs = {
        label: float(np.mean(known_probs[:, idx]))
        for idx, label in enumerate(known_labels)
    }
    cnn_log_scores = {
        label: float(np.mean(known_log[:, idx]))
        for idx, label in enumerate(known_labels)
    }
    stability = _fragment_stability(known_probs)
    return mean_probs, cnn_log_scores, stability


def _build_traj_summaries(
    df: pd.DataFrame,
    catalog: IdentityCatalog,
    evidence_by_traj: dict[Any, list[tuple[int, np.ndarray]]] | None = None,
    raw_evidence_by_traj: dict[Any, list[tuple[int, np.ndarray]]] | None = None,
    evidence_trust: Any = None,
) -> pd.DataFrame:
    """Build a per-trajectory summary DataFrame consumed by the iterative solver.

    Columns: TrajectoryID, StartFrame, EndFrame, StartX, StartY, EndX, EndY,
    MeanCNNProbs (dict), MeanTagProbs (dict), CNNLogEvidence (dict),
    TagLogEvidence (dict), Stability (float), OnlineLabel, OnlineConfidence.

    Identity Phase 7 Task 5 (clean-break retirement): this solver is
    CACHE-ONLY. ``evidence_by_traj`` (``{OriginalTrajectoryID/TrajectoryID:
    [(FrameID, catalog_log_probs), ...]}``, the cache-sourced + optionally
    forward-backward-smoothed sequences ``run_fragment_solver`` builds via
    ``identity/smoothing.py``) is the *only* evidence source; each
    fragment's ``MeanCNNProbs``/``CNNLogEvidence``/``Stability`` are derived
    from it, restricted to the fragment's own FrameID range. There is no
    ``CNN_*_Prob``/``DetectedTag*`` wide-CSV column reconstruction fallback
    -- the live pipeline (``postprocess_df.py``) always opens the evidence
    cache Phase 3 writes unconditionally and passes ``evidence_by_traj``, so
    that fallback was dead in production. When ``evidence_by_traj`` is
    ``None``/empty, or a specific trajectory has no matched cache evidence,
    this produces the documented no-sidecar degrade: empty evidence dicts
    (``MeanCNNProbs``/``CNNLogEvidence`` = ``{}``, ``Stability`` = 0.0) --
    "no evidence, no belief" (Task 1's convention) -- rather than a
    reconstructed guess. ``TagLogEvidence``/``MeanTagProbs`` are always
    empty now, since ``load_trajectory_evidence`` already fuses every
    source (CNN + tag) into one catalog posterior per detection -- there is
    nothing left for a separate tag term to add.

    ``OnlineLabel``/``OnlineConfidence`` are always read from the
    ``IdentityFinalLabel``/``IdentityFinalConfidence`` CSV columns when
    present (an OPTIONAL weak prior from a prior resolution pass -- never a
    required input; a fragment with no such label defaults to "unknown"/0.0
    confidence and the cache evidence alone still drives assignment, which
    is the honesty fix).

    With an active ``evidence_trust`` (``evidence_trust.EvidenceTrust``) and
    ``raw_evidence_by_traj`` (the UNSMOOTHED per-frame evidence; smoothing
    would leak untrusted frames into trusted ones), two more columns are
    added: ``TrustedViews`` (distinct trusted views) and ``TrustedSupport``
    (absolute per-label posterior, mean over views).
    """
    known_labels = list(catalog.labels[1:])
    use_trust = bool(
        evidence_trust is not None
        and getattr(evidence_trust, "active", False)
        and raw_evidence_by_traj
    )
    if use_trust:
        from hydra_suite.core.individual.identity.evidence_trust import fragment_views
    has_orig_col = "OriginalTrajectoryID" in df.columns
    rows: list[dict] = []

    for traj_id, grp in df.groupby("TrajectoryID", sort=False):
        grp_sorted = grp.sort_values("FrameID").reset_index(drop=True)
        start_f = int(grp_sorted["FrameID"].iloc[0])
        end_f = int(grp_sorted["FrameID"].iloc[-1])

        valid_xy = (
            grp_sorted[grp_sorted["X"].notna() & grp_sorted["Y"].notna()].sort_values(
                "FrameID"
            )
            if "X" in grp_sorted.columns and "Y" in grp_sorted.columns
            else pd.DataFrame()
        )
        if not valid_xy.empty:
            sx = float(valid_xy.iloc[0]["X"])
            sy = float(valid_xy.iloc[0]["Y"])
            ex = float(valid_xy.iloc[-1]["X"])
            ey = float(valid_xy.iloc[-1]["Y"])
        else:
            sx = sy = ex = ey = math.nan

        fragment_evidence: list[tuple[int, np.ndarray]] = []
        orig_id = (
            grp_sorted["OriginalTrajectoryID"].iloc[0] if has_orig_col else traj_id
        )
        frame_set = {int(f) for f in grp_sorted["FrameID"]}
        if evidence_by_traj:
            fragment_evidence = [
                (f, lp) for f, lp in evidence_by_traj.get(orig_id, []) if f in frame_set
            ]
        trusted_extra: dict[str, Any] = {}
        if use_trust:
            raw_seq = [
                (f, lp)
                for f, lp in raw_evidence_by_traj.get(orig_id, [])
                if f in frame_set
            ]
            views = fragment_views(grp_sorted, raw_seq, evidence_trust)
            trusted_extra = {
                "TrustedViews": views.n_views,
                "TrustedSupport": views.support(known_labels),
            }

        if fragment_evidence:
            mean_probs, cnn_log_scores, stability = _evidence_dicts_for_fragment(
                known_labels, fragment_evidence
            )
        else:
            # No cache evidence for this trajectory (or none supplied at
            # all) -- "no evidence, no belief" (Task 1 convention). No
            # CSV-column reconstruction fallback.
            mean_probs, cnn_log_scores, stability = {}, {}, 0.0
        tag_probs, tag_log_scores = {}, {}

        label_col = grp_sorted.get(
            _LABEL_COL, pd.Series("unknown", index=grp_sorted.index, dtype=object)
        )
        unknown_mask = label_col.isna() | label_col.astype(str).str.strip().isin(
            _UNKNOWN_VALUES
        )
        known_rows = grp_sorted[~unknown_mask]
        if not known_rows.empty:
            online_label = str(known_rows[_LABEL_COL].astype(str).mode().iloc[0])
            if _CONF_COL in known_rows.columns:
                conf_vals = pd.to_numeric(known_rows[_CONF_COL], errors="coerce")
                online_conf = (
                    float(np.nanmean(conf_vals.values))
                    if conf_vals.notna().any()
                    else 0.0
                )
            else:
                online_conf = 0.0
        else:
            online_label = "unknown"
            online_conf = 0.0

        rows.append(
            {
                "TrajectoryID": traj_id,
                "StartFrame": start_f,
                "EndFrame": end_f,
                "StartX": sx,
                "StartY": sy,
                "EndX": ex,
                "EndY": ey,
                "MeanCNNProbs": mean_probs,
                "MeanTagProbs": tag_probs,
                "CNNLogEvidence": cnn_log_scores,
                "TagLogEvidence": tag_log_scores,
                "Stability": stability,
                "OnlineLabel": online_label,
                "OnlineConfidence": online_conf,
                **trusted_extra,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "TrajectoryID",
                "StartFrame",
                "EndFrame",
                "StartX",
                "StartY",
                "EndX",
                "EndY",
                "MeanCNNProbs",
                "MeanTagProbs",
                "CNNLogEvidence",
                "TagLogEvidence",
                "Stability",
                "OnlineLabel",
                "OnlineConfidence",
            ]
        )
    return pd.DataFrame(rows)


def _ensure_final_columns(out: pd.DataFrame) -> pd.DataFrame:
    """Create/coerce the ``IdentityFinal*`` columns to writable dtypes in-place.

    Shared by ``solve_global_assignment`` and the evidence-quality breaker's
    "no evidence, no belief" bypass in ``run_fragment_solver`` -- both need
    the same object-dtype coercion so string label writes don't raise a
    pandas ``LossySetitemError`` on an all-NaN float64 column. Mutates and
    returns ``out``.
    """
    if C.FINAL_LABEL not in out.columns:
        # object dtype (not the float64 a bare `np.nan` column init would get)
        # -- otherwise the string label writes below raise a pandas
        # LossySetitemError.
        out[C.FINAL_LABEL] = pd.Series(
            [np.nan] * len(out), index=out.index, dtype=object
        )
    elif out[C.FINAL_LABEL].dtype != object:
        # The honesty fix's target scenario (ENABLE_IDENTITY_IN_TRACKING off)
        # leaves this column present but all-NaN float64 (no prior pass wrote
        # strings). Writing a string label into a float64 column raises a
        # pandas LossySetitemError (pandas>=3), which the caller's broad
        # except would swallow, silently reverting the solver to "results
        # unchanged" -- i.e. exactly re-breaking the honesty fix. Coerce to
        # object so the per-trajectory writes below can land.
        out[C.FINAL_LABEL] = out[C.FINAL_LABEL].astype(object)
    if C.FINAL_SOURCE not in out.columns:
        out[C.FINAL_SOURCE] = pd.Series(
            [C.IdentityFinalSource.NONE] * len(out), index=out.index, dtype=object
        )
    elif out[C.FINAL_SOURCE].dtype != object:
        out[C.FINAL_SOURCE] = out[C.FINAL_SOURCE].astype(object)
    out[C.FINAL_SOURCE] = C.normalize_final_source_series(out[C.FINAL_SOURCE])
    if C.FINAL_ID not in out.columns:
        out[C.FINAL_ID] = np.nan
    if C.FINAL_CONFIDENCE not in out.columns:
        out[C.FINAL_CONFIDENCE] = np.nan
    if C.FINAL_FRAGMENT_SCORE not in out.columns:
        out[C.FINAL_FRAGMENT_SCORE] = np.nan
    if C.FINAL_CONFLICT_RESOLVED not in out.columns:
        out[C.FINAL_CONFLICT_RESOLVED] = False
    return out


def _write_no_evidence_outcome(
    df: pd.DataFrame, catalog: IdentityCatalog
) -> pd.DataFrame:
    """Write the "no evidence, no belief" outcome to every row of ``df``.

    Used by ``run_fragment_solver`` when the evidence-quality breaker trips:
    per the design spec (section 3.4), the solver must not commit any label
    -- not even via ``_iterative_assign``'s Unknown-rescue pass, which would
    otherwise assign a uniform-low-confidence label to every fragment even
    with zero informative evidence. Mirrors the exact per-row values
    ``solve_global_assignment`` writes when it explicitly decides a fragment
    is Unknown, applied unconditionally to every row since ALL rows share
    the same outcome when the breaker trips. Returns a modified copy of df.
    """
    out = df.copy()
    _ensure_final_columns(out)
    out[C.FINAL_LABEL] = "unknown"
    out[C.FINAL_ID] = catalog.unknown_index
    out[C.FINAL_CONFIDENCE] = 0.0
    out[C.FINAL_FRAGMENT_SCORE] = 0.0
    out[C.FINAL_SOURCE] = C.IdentityFinalSource.NONE
    return out


def solve_global_assignment(
    df: pd.DataFrame,
    catalog: IdentityCatalog,
    params: dict[str, Any],
    evidence_by_traj: dict[Any, list[tuple[int, np.ndarray]]] | None = None,
    raw_evidence_by_traj: dict[Any, list[tuple[int, np.ndarray]]] | None = None,
    evidence_trust: Any = None,
    trajectory_id_floor: int | None = None,
) -> pd.DataFrame:
    """Assign one identity label per trajectory via the iterative solver.

    Builds per-trajectory summaries internally, runs ``_iterative_assign`` with
    spatial continuity + CNN/tag evidence + online-label prior + per-fragment
    stability, then writes the ``IdentityFinal*`` family (``IdentityFinalLabel``,
    ``IdentityFinalID``, ``IdentityFinalConfidence``, ``IdentityFinalFragmentScore``,
    ``IdentityFinalSource``) back into every row of each trajectory -- a
    provenance-explicit record of what THIS (offline/post-hoc) solver decided.
    This function NEVER writes any ``IdentityRealtime*`` column: the offline
    solver's decision is cache-sourced when ``evidence_by_traj`` is given, so
    it is populated even when realtime identity never ran (the honesty fix's
    visible proof surface), and it never clobbers whatever the realtime
    decoder separately wrote. Returns a modified copy of df.

    ``evidence_by_traj`` (cache-sourced; the only evidence input -- Phase 7
    Task 5 deleted the ``CNN_*_Prob``/``DetectedTag*`` CSV-column
    reconstruction fallback): ``{OriginalTrajectoryID/TrajectoryID:
    [(FrameID, catalog_log_probs), ...]}`` -- see ``_build_traj_summaries``.
    When ``None``/empty (no evidence sidecar available), every trajectory
    degrades to the documented no-sidecar outcome (empty evidence; see
    ``_build_traj_summaries``), not a CSV-reconstructed guess.
    """
    known_labels = list(catalog.labels[1:])
    if not known_labels or df is None or df.empty:
        return df if df is not None else pd.DataFrame()

    traj_summaries = _build_traj_summaries(
        df,
        catalog,
        evidence_by_traj,
        raw_evidence_by_traj=raw_evidence_by_traj,
        evidence_trust=evidence_trust,
    )
    if traj_summaries.empty:
        return df

    summaries = traj_summaries.reset_index(drop=True)
    n_trajs = len(summaries)

    detected = _detected_frames_by_traj(df, summaries)
    positions = _detected_positions_by_traj(df, summaries)
    motion_envelope = motion_envelope_for_solver(df, params)
    assigned = _iterative_assign(
        summaries,
        known_labels,
        params,
        detected_frames=detected,
        detected_positions=positions,
        motion_envelope=motion_envelope,
    )

    # Per-fragment final score for committed labels (recomputed with the final
    # schedule so the value reflects the converged spatial configuration).
    final_schedule: dict[str, list[dict]] = {}
    for i in range(n_trajs):
        lbl = assigned.get(i)
        if lbl is None:
            continue
        final_schedule.setdefault(lbl, []).append(_seg_from_row(summaries.iloc[i]))

    length_w = _length_weight(params)
    max_vel = float(params.get("MAX_VELOCITY_BREAK", 50.0))
    max_bridge_gap = max(1, int(params.get("MAX_BRIDGE_GAP_FRAMES", 30)))
    jump_speed, jump_slack = identity_jump_limits(params)
    no_neighbor_score = float(params.get("SPATIAL_NO_NEIGHBOR_SCORE", 0.3))

    durations = np.array(
        [
            max(1, int(r["EndFrame"]) - int(r["StartFrame"]) + 1)
            for _, r in summaries.iterrows()
        ],
        dtype=np.float64,
    )
    log_max = math.log1p(float(durations.max()))
    length_scales = (
        np.log1p(durations) / log_max
        if log_max > 1e-9
        else np.ones(n_trajs, dtype=np.float64)
    )
    length_factors = 1.0 - length_w * (1.0 - length_scales)

    assigned_scores: list[float] = []
    for i in range(n_trajs):
        lbl = assigned.get(i)
        if lbl is None or lbl not in known_labels:
            assigned_scores.append(0.0)
            continue
        support = _fragment_support(summaries.iloc[i], known_labels, params)
        sched_minus_self = {
            lbl: [
                seg
                for j, seg in enumerate(final_schedule.get(lbl, []))
                if not (
                    seg["start_frame"] == int(summaries.iloc[i]["StartFrame"])
                    and seg["end_frame"] == int(summaries.iloc[i]["EndFrame"])
                )
            ]
        }
        spatial_s, has_neighbors = _spatial_score_for_fragment(
            summaries.iloc[i],
            lbl,
            sched_minus_self,
            max_vel,
            no_neighbor_score,
            max_bridge_gap,
            veto_speed=jump_speed,
            veto_slack=jump_slack,
            veto_envelope=motion_envelope,
        )
        evidence = float(support.get(lbl, 0.0))
        raw = evidence * spatial_s if has_neighbors else evidence
        assigned_scores.append(float(raw * float(length_factors[i])))

    # Write one label per trajectory back to every row -- the IdentityFinal*
    # family only. This function must NEVER write an IdentityRealtime* column.
    out = df.copy()
    _ensure_final_columns(out)

    for i in range(n_trajs):
        label = assigned.get(i)
        traj_id = summaries.iloc[i]["TrajectoryID"]
        mask = out["TrajectoryID"] == traj_id
        if label is None or label in _UNKNOWN_VALUES:
            # The solver explicitly chose Unknown for this fragment (e.g. its
            # spatial fit under every feasible label fails the veto). Record
            # the solver's decision, but with no attributable source (no
            # identity was actually resolved for this fragment).
            out.loc[mask, C.FINAL_LABEL] = "unknown"
            out.loc[mask, C.FINAL_ID] = catalog.unknown_index
            out.loc[mask, C.FINAL_CONFIDENCE] = 0.0
            out.loc[mask, C.FINAL_FRAGMENT_SCORE] = 0.0
            out.loc[mask, C.FINAL_SOURCE] = C.IdentityFinalSource.NONE
            continue
        try:
            catalog_index = catalog.index_of(label)
        except KeyError:
            catalog_index = np.nan
        out.loc[mask, C.FINAL_LABEL] = label
        out.loc[mask, C.FINAL_ID] = catalog_index
        out.loc[mask, C.FINAL_CONFIDENCE] = assigned_scores[i]
        out.loc[mask, C.FINAL_FRAGMENT_SCORE] = assigned_scores[i]
        out.loc[mask, C.FINAL_SOURCE] = C.IdentityFinalSource.OFFLINE

    return _split_off_shared_label_rows(out, catalog, trajectory_id_floor)


def _detection_backed(df: pd.DataFrame) -> pd.Series:
    """Rows backed by a real detection (not a coasting prediction)."""
    if "DetectionID" in df.columns:
        return df["DetectionID"].notna()
    if "State" in df.columns:
        return df["State"].astype(str).str.lower().eq("active")
    return pd.Series(True, index=df.index)


def _detected_frames_by_traj(
    df: pd.DataFrame, summaries: pd.DataFrame
) -> list[frozenset]:
    """Detection-backed frames of each summarised trajectory, in summary order."""
    real = df[_detection_backed(df)]
    by_traj = {
        tid: frozenset(int(f) for f in g["FrameID"])
        for tid, g in real.groupby("TrajectoryID", sort=False)
    }
    return [by_traj.get(tid, frozenset()) for tid in summaries["TrajectoryID"]]


def _detected_positions_by_traj(
    df: pd.DataFrame, summaries: pd.DataFrame
) -> list[dict] | None:
    """``{frame: (x, y)}`` of each summarised trajectory's detection-backed rows."""
    if "X" not in df.columns or "Y" not in df.columns:
        return None
    real = df[_detected_mask_with_position(df)]
    by_traj = {
        tid: dict(
            zip(
                g["FrameID"].astype(int).tolist(),
                zip(g["X"].astype(float).tolist(), g["Y"].astype(float).tolist()),
            )
        )
        for tid, g in real.groupby("TrajectoryID", sort=False)
    }
    return [by_traj.get(tid, {}) for tid in summaries["TrajectoryID"]]


def _detected_mask_with_position(df: pd.DataFrame) -> pd.Series:
    return _detection_backed(df) & df["X"].notna() & df["Y"].notna()


def _next_trajectory_id(df: pd.DataFrame, floor: int | None) -> int:
    """First free TrajectoryID: above the frame's max and >= ``floor``."""
    local = int(pd.to_numeric(df["TrajectoryID"], errors="coerce").max()) + 1
    return max(local, int(floor)) if floor is not None else local


def _split_off_shared_label_rows(
    out: pd.DataFrame, catalog: IdentityCatalog, trajectory_id_floor: int | None = None
) -> pd.DataFrame:
    """Keep each label on at most one trajectory per frame.

    The solver tolerates brief hand-off overlaps between same-label
    trajectories. Across each overlap window the label passes forward in time
    from one trajectory to the next exactly ONCE (``_handoff_losers``), at the
    switch that drops the fewest detection-backed rows -- ties go to the
    higher fragment score -- so it never flickers between them frame by
    frame. Each run of the other rows in the window is split off into its own
    ``unknown`` trajectory (``OriginalTrajectoryID`` keeps the parent), so
    every trajectory still carries one identity.
    """
    labelled = out[~out[C.FINAL_LABEL].astype(str).str.lower().isin(_UNKNOWN_VALUES)]
    if labelled.empty:
        return out
    dup = labelled[labelled.duplicated(["FrameID", C.FINAL_LABEL], keep=False)]
    if dup.empty:
        return out
    lengths = out.groupby("TrajectoryID")["FrameID"].transform("size")
    ranked = dup.assign(
        _real=_detection_backed(dup).astype(int),
        _score=pd.to_numeric(dup[C.FINAL_FRAGMENT_SCORE], errors="coerce").fillna(0.0),
        _len=lengths.loc[dup.index],
    ).sort_values(
        ["FrameID", C.FINAL_LABEL, "_real", "_score", "_len", "TrajectoryID"],
        ascending=[True, True, False, False, False, True],
        kind="stable",
    )
    losers = _handoff_losers(labelled, ranked, out)
    if "OriginalTrajectoryID" not in out.columns:
        out["OriginalTrajectoryID"] = out["TrajectoryID"]
    next_id = _next_trajectory_id(out, trajectory_id_floor)
    # A losing run with no detection in it is only filled-in positions whose
    # label now sits on a real detection elsewhere: it describes no animal, so
    # it is dropped instead of becoming a trajectory of its own.
    fabricated: list = []
    for _tid, rows in losers.sort_values(["TrajectoryID", "FrameID"]).groupby(
        "TrajectoryID", sort=True
    ):
        frames = rows["FrameID"].to_numpy()
        real = rows["_real"].to_numpy(dtype=bool)
        run_starts = np.r_[0, np.flatnonzero(np.diff(frames) > 1) + 1]
        for k, start in enumerate(run_starts):
            stop = run_starts[k + 1] if k + 1 < len(run_starts) else len(frames)
            idx = rows.index[start:stop]
            if not real[start:stop].any():
                fabricated.extend(idx)
                continue
            out.loc[idx, "TrajectoryID"] = next_id
            next_id += 1
    if fabricated:
        out = out.drop(index=fabricated)
        losers = losers.drop(index=fabricated)
        log.info(
            "Dropped %d filled-in rows whose label belongs to a detection "
            "on another trajectory.",
            len(fabricated),
        )
    idx = losers.index
    out.loc[idx, C.FINAL_LABEL] = "unknown"
    out.loc[idx, C.FINAL_ID] = catalog.unknown_index
    out.loc[idx, C.FINAL_CONFIDENCE] = 0.0
    out.loc[idx, C.FINAL_FRAGMENT_SCORE] = 0.0
    out.loc[idx, C.FINAL_SOURCE] = C.IdentityFinalSource.NONE
    return out


def _uf_find(parent: dict, x):
    """Union-find root of ``x`` (path halving)."""
    while parent.setdefault(x, x) != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _handoff_losers(
    labelled: pd.DataFrame, ranked: pd.DataFrame, out: pd.DataFrame
) -> pd.DataFrame:
    """Rows that lose their label so it passes once per hand-off window.

    ``ranked`` holds the rows on frames where a label sits on several
    trajectories (with ``_real``/``_score``). Trajectories sharing such frames
    form a hand-off group; its window runs from the first to the last shared
    frame. Inside the window the label's owner may only move forward through
    the group (ordered by where each trajectory's label starts), chosen by a
    small dynamic programme that loses the fewest detection-backed rows, then
    the fewest rows, then prefers the higher fragment score. Every other
    labelled row of the group inside the window is a loser.
    """
    losers_idx: list = []
    first_frame = labelled.groupby("TrajectoryID")["FrameID"].min()
    for label, dup in ranked.groupby(C.FINAL_LABEL, sort=True):
        # Union trajectories that share a duplicated frame.
        parent: dict = {}
        find = functools.partial(_uf_find, parent)
        for _f, tids in dup.groupby("FrameID")["TrajectoryID"]:
            t = list(tids)
            for other in t[1:]:
                parent[find(other)] = find(t[0])
            find(t[0])
        groups: dict = {}
        for tid in parent:
            groups.setdefault(find(tid), []).append(tid)
        lab_rows = labelled[labelled[C.FINAL_LABEL] == label]
        for members in groups.values():
            frames = dup[dup["TrajectoryID"].isin(members)]["FrameID"]
            w0, w1 = int(frames.min()), int(frames.max())
            members = sorted(members, key=lambda t: (int(first_frame[t]), t))
            k_of = {t: k for k, t in enumerate(members)}
            win = lab_rows[
                lab_rows["TrajectoryID"].isin(members)
                & lab_rows["FrameID"].between(w0, w1)
            ]
            real = _detection_backed(win).to_numpy()
            score = pd.to_numeric(win[C.FINAL_FRAGMENT_SCORE], errors="coerce").fillna(
                0.0
            )
            m = len(members)
            per_frame: dict[int, list] = {}
            for idx, f, tid, r, sc in zip(
                win.index, win["FrameID"], win["TrajectoryID"], real, score
            ):
                per_frame.setdefault(int(f), []).append((k_of[tid], bool(r), sc, idx))
            order = sorted(per_frame)
            inf = (math.inf, math.inf, math.inf)
            best = [(0.0, 0.0, 0.0)] + [inf] * (m - 1)
            back: list[list[int]] = []
            for f in order:
                cells = per_frame[f]
                tot_real = sum(r for _k, r, _s, _i in cells)
                tot_rows = len(cells)
                own = [(0, 0, 0.0)] * m
                for k, r, sc, _i in cells:
                    pr, pn, ps = own[k]
                    own[k] = (pr + r, pn + 1, max(ps, sc))
                new, arg = [], []
                run_best, run_arg = inf, 0
                for k in range(m):
                    if best[k] < run_best:
                        run_best, run_arg = best[k], k
                    r_k, n_k, s_k = own[k]
                    cost = (
                        run_best[0] + (tot_real - r_k),
                        run_best[1] + (tot_rows - n_k),
                        run_best[2] - s_k * n_k,
                    )
                    new.append(cost)
                    arg.append(run_arg)
                best = new
                back.append(arg)
            k = min(range(m), key=lambda j: best[j])
            owner_at: dict[int, int] = {}
            for step in range(len(order) - 1, -1, -1):
                owner_at[order[step]] = k
                k = back[step][k]
            for f in order:
                for kk, _r, _s, idx in per_frame[f]:
                    if kk != owner_at[f]:
                        losers_idx.append(idx)
    if not losers_idx:
        return ranked.iloc[0:0]
    # Losers keep the columns the caller relies on (``_real`` etc.).
    extra = out.loc[losers_idx].assign(
        _real=_detection_backed(out.loc[losers_idx]).astype(int)
    )
    return extra


def _annotate_smoothed_labels(
    df: pd.DataFrame,
    smoothed_by_traj: dict[Any, list[tuple[int, np.ndarray]]],
    catalog: IdentityCatalog,
    params: dict[str, Any],
) -> pd.DataFrame:
    """Write per-row ``IdentityFinalSmoothedLabel``/``IdentityFinalSmoothedConfidence``
    from the forward-backward-smoothed per-frame posterior (Task 2), joined
    on ``(OriginalTrajectoryID or TrajectoryID, FrameID)``.

    This is a **record** of the cache-evidence forward-backward posterior,
    independent of (and written before) the fragment solver's per-fragment
    committed decision (``IdentityFinalLabel``): every row with cache
    evidence gets the argmax known label and its raw posterior, ungated by
    any display threshold. ``unknown``/0.0 means no cache evidence joined
    this row (e.g. crop-pass rows with no ``DetectionID``) -- never a
    thresholded blank.
    """
    out = df.copy()
    # object dtype -- see the FINAL_LABEL note in solve_global_assignment for
    # why a bare `""`/string column init can still land as float64 in some
    # pandas construction paths and raise LossySetitemError on write.
    out[C.FINAL_SMOOTHED_LABEL] = pd.Series(
        ["unknown"] * len(out), index=out.index, dtype=object
    )
    out[C.FINAL_SMOOTHED_CONFIDENCE] = 0.0

    id_col = (
        "OriginalTrajectoryID"
        if "OriginalTrajectoryID" in out.columns
        else "TrajectoryID"
    )

    for traj_id, sequence in smoothed_by_traj.items():
        if not sequence:
            continue
        mask = out[id_col] == traj_id
        if not mask.any():
            continue
        frame_ids = [f for f, _ in sequence]
        log_probs = [lp for _, lp in sequence]
        labels_confs = smoothed_label_and_conf(
            log_probs, catalog, display_threshold=None
        )
        by_frame = dict(zip(frame_ids, labels_confs))

        sub_frames = out.loc[mask, "FrameID"]
        for row_idx, frame_id in sub_frames.items():
            hit = by_frame.get(int(frame_id))
            if hit is None:
                continue
            label, conf = hit
            out.at[row_idx, C.FINAL_SMOOTHED_LABEL] = label
            out.at[row_idx, C.FINAL_SMOOTHED_CONFIDENCE] = conf

    return out


def merge_same_label_neighbours(
    df: pd.DataFrame, did_split: bool, label_col: str = C.FINAL_LABEL
) -> pd.DataFrame:
    """Undo solver cuts that changed nothing: consecutive fragments of the same
    ``OriginalTrajectoryID`` whose final labels agree (unknown == unknown too)
    are re-joined under the earlier fragment's TrajectoryID. Relink cannot do
    this (it rejects gap == 0), so the solver owns it.

    ``did_split`` must be True only when THIS call's ``run_fragment_solver``
    invocation actually performed a PELT split (Finding M3). The presence of
    an ``OriginalTrajectoryID`` column alone is not sufficient evidence: a
    trajectory can carry that column from a prior pass (or from
    ``split_trajectories_at_changepoints`` passing rows through unchanged
    when no changepoints were found) with no split having happened on this
    call, and merging in that case could join trajectories this call never
    split.
    """
    if (
        not did_split
        or "OriginalTrajectoryID" not in df.columns
        or label_col not in df.columns
    ):
        return df
    out = df.copy()
    spans = (
        out.groupby("TrajectoryID")
        .agg(
            orig=("OriginalTrajectoryID", "first"),
            start=("FrameID", "min"),
            end=("FrameID", "max"),
            label=(label_col, "first"),
        )
        .sort_values(["orig", "start"])
    )
    remap: dict = {}
    prev_tid = prev_orig = prev_label = None
    prev_end = None
    for tid, r in spans.iterrows():
        same = (
            prev_tid is not None
            and r.orig == prev_orig
            and r.start == prev_end + 1
            and str(r.label) == str(prev_label)
        )
        if same:
            remap[tid] = remap.get(prev_tid, prev_tid)
        else:
            prev_tid, prev_orig, prev_label = tid, r.orig, r.label
        prev_end = r.end
    if remap:
        out["TrajectoryID"] = out["TrajectoryID"].map(lambda t: remap.get(t, t))
    return out


EVIDENCE_CONF_LEVEL = 0.5  # a detection "knows" its label at this posterior
EVIDENCE_MIN_CONF_FRAC = 0.10  # <10% confident detections → source is uninformative
EVIDENCE_MIN_DIVERSITY = 0.30  # distinct labels/frame vs achievable → collapsed source


@dataclass(frozen=True)
class EvidenceQuality:
    conf_frac: float
    diversity: float
    n_frames: int
    ok: bool
    # Rows left out because they are confidently "no identity" (unknown).
    n_non_identifying: int = 0

    @property
    def all_non_identifying(self) -> bool:
        """Every evidence row was confidently non-identifying: nothing to act
        on, which is NOT the same as a broken classifier."""
        return self.n_frames == 0 and self.n_non_identifying > 0


def assess_evidence_quality(
    raw_evidence: dict[Any, list[tuple[int, np.ndarray]]], catalog: IdentityCatalog
) -> EvidenceQuality:
    """Cheap, source-level sanity check on RAW (unsmoothed) per-frame evidence.

    Guards against a source whose evidence is simply uninformative -- a
    badly miscalibrated classifier, wrong model loaded, mismatched
    preprocessing, etc. -- driving trajectory restructuring downstream
    (PELT splitting + fragment reassignment). Computed on the raw,
    unsmoothed per-detection posteriors so a broken source can't be masked
    by forward-backward smoothing before the check runs.

    conf_frac: fraction of (frame, detection) rows whose max KNOWN posterior
        (absolute, the ``unknown`` slot excluded) is >= ``EVIDENCE_CONF_LEVEL``.
        Rows whose ``unknown`` posterior is itself >= ``EVIDENCE_CONF_LEVEL``
        (confidently non-identifying) are left out of both counts: they are
        neither evidence of a working nor of a broken identity source. When
        every row is such a row, the breaker trips (nothing to act on).
    diversity: mean over frames of distinct argmax labels / min(#known
        labels, #detections in that frame). Low when the source keeps
        pointing at the same one or two labels regardless of which
        detection it's looking at.
    Both were ~0 / 0.3 on the 2026-08-27 failure (a mis-preprocessed
    classifier) and >0.8 / >0.7 with correct preprocessing.
    """
    per_frame: dict[int, list[int]] = {}
    conf = 0
    total = 0
    skipped = 0
    for sequence in raw_evidence.values():
        for frame_id, lp in sequence:
            p = np.exp(lp - np.logaddexp.reduce(lp))
            if p[0] >= EVIDENCE_CONF_LEVEL:
                # Confidently "no identity here" (a non-identifying class,
                # routed to unknown by phase_remap): says nothing about
                # whether the source can tell identities apart, so it counts
                # neither for nor against it.
                skipped += 1
                continue
            known = p[1:]
            total += 1
            if known.max() >= EVIDENCE_CONF_LEVEL:
                conf += 1
            per_frame.setdefault(int(frame_id), []).append(int(known.argmax()))
    if total == 0:
        return EvidenceQuality(0.0, 0.0, 0, False, skipped)
    n_known = max(1, len(catalog.labels) - 1)
    diversity = float(
        np.mean([len(set(v)) / min(n_known, len(v)) for v in per_frame.values()])
    )
    conf_frac = conf / total
    ok = conf_frac >= EVIDENCE_MIN_CONF_FRAC and diversity >= EVIDENCE_MIN_DIVERSITY
    return EvidenceQuality(conf_frac, diversity, len(per_frame), ok, skipped)


def run_fragment_solver(
    trajectories_df: pd.DataFrame,
    catalog: IdentityCatalog,
    params: dict[str, Any] | None = None,
    cache: Any = None,
    catalog_spec: Any = None,
    evidence_trust: Any = None,
    trajectory_id_floor: int | None = None,
) -> pd.DataFrame:
    """End-to-end fragment solver: cache evidence → forward-backward smoothing
    → (optional PELT split on the smoothed posterior) → iterative assign.

    Identity Phase 5 (the honesty fix) + Phase 7 Task 5 (clean-break
    retirement): when ``cache`` (an open, read-mode ``IdentityEvidenceCache``)
    is given, every trajectory's identity evidence is sourced from it -- via
    ``identity/smoothing.py``'s ``load_trajectory_evidence`` (join on
    ``(FrameID, DetectionID)``) then ``smooth_trajectory_posteriors``
    (forward-backward chaining). This makes the solver self-sufficient: it
    produces real identities even when ``ENABLE_IDENTITY_IN_TRACKING`` was
    off for the whole run, as long as Phase 3's evidence sidecar was written
    (which happens unconditionally -- the live pipeline always supplies
    ``cache``). When ``cache`` is ``None`` (or it has no evidence for any
    trajectory in ``trajectories_df``), this degrades gracefully: PELT
    splitting is skipped (nothing to split on) and
    ``solve_global_assignment`` produces the documented no-sidecar outcome
    (empty evidence per trajectory -- "no evidence, no belief") rather than
    reconstructing from ``CNN_*_Prob``/``DetectedTag*`` wide-CSV columns --
    that reconstruction fallback was dead in production (the live pipeline
    always supplies a cache) and was deleted in Phase 7 Task 5.

    Per-row ``IdentityFinalSmoothedLabel``/``IdentityFinalSmoothedConfidence``
    (the raw per-frame smoothed decode, pre-fragment-solving) are written
    whenever cache evidence was available, via ``_annotate_smoothed_labels``.

    Parameters
    ----------
    trajectories_df : post-augmentation trajectory DataFrame.
    catalog : IdentityCatalog for the run.
    params : optional overrides. Keys:
        ENABLE_PELT_SPLITTING            bool   default False
        CHANGEPOINT_PENALTY              float  default 3.0 — in probability units (raw, un-normalised signal)
        MIN_FRAGMENT_FRAMES              int    default 5
        PELT_MODEL                       str    default "rbf" (l1 / l2 / rbf)
        FRAGMENT_CNN_WEIGHT              float  default 0.40
        FRAGMENT_TAG_WEIGHT              float  default 0.15
        ONLINE_PRIOR_WEIGHT              float  default 0.25
        FRAGMENT_MIN_SUPPORT             float  default 0.5 — a label is a candidate
            for a fragment only if its support ≥ this. For an untiered fragment the
            support is RELATIVE (renormalized over the known labels), so this is a
            relative floor, NOT an absolute posterior floor -- see
            FRAGMENT_MIN_ABSOLUTE_POSTERIOR.
        FRAGMENT_MIN_ABSOLUTE_POSTERIOR  float  default 0.3 (0 = off) — a label gets zero
            support for a fragment whose mean ABSOLUTE posterior on it (unknown /
            non-identifying mass kept in the denominator) is below this. 0 disables.
        FRAGMENT_ABSOLUTE_SEEDING        bool   default True — seed/rescue untiered
            fragments by duration x absolute top posterior instead of duration x
            relative top support.
        IDENTITY_NONCATALOG_TO_UNKNOWN   bool   default True — mass on source
            classes outside the catalog goes to ``unknown`` (see phase_remap).
        IDENTITY_EVIDENCE_TRUST          bool   default True — classifier-
            independent trusted-frame gate + distinct views + tiered seeding (see
            ``evidence_trust``). Needs ``evidence_trust`` (built once per video by
            ``postprocess_df.resolve_identity``); IDENTITY_TRUST_* tune it.
        FRAGMENT_LENGTH_WEIGHT           float  default 0.60
            Multiplicative blend [0,1]: discounts short fragments' evidence relative
            to the longest fragment in the pool.  Prevents a tiny high-confidence
            fragment from overriding a long spatially-consistent track on CNN alone.
            Values outside [0, 1] are clamped, with a warning.
        SPATIAL_NO_NEIGHBOR_SCORE        float  default 0.3
        FRAGMENT_SPATIAL_VETO_THRESHOLD  float  default 0.05
            Minimum acceptable spatial score when neighbors exist; fragments below
            this are marked ineligible for that identity (spatially incompatible).
        ASSIGNMENT_MARGIN_THRESHOLD      float  default 0.10
            Minimum global-objective delta required to accept a fragment relabel
            during iterative refinement (monotone gate epsilon). Floored at 1e-3
            regardless of the configured value, so the termination argument for
            multi-blocker displacement (see ``_iterative_assign``'s docstring)
            always holds even if a caller passes 0.
        FRAGMENT_MAX_BLOCKERS            int    default 4
            Cap on the number of same-label overlapping fragments a single
            displacement move may evict and re-home in one step.
        MAX_VELOCITY_BREAK               float  default 50.0
        MAX_BRIDGE_GAP_FRAMES            int    default 30
            Cap on the temporal gap (in frames) used when computing the implied
            velocity between two same-identity segments.  Without this cap an
            arbitrarily long temporal gap would excuse an arbitrarily large
            spatial jump (``dist / gap`` shrinks with gap), so the same identity
            could be assigned to two trajectories at far-apart positions
            separated by a long pause.  Beyond this window we have no evidence
            of the animal's path; the bridge must remain plausible as if the
            gap were no longer than this many frames.
        FRAGMENT_TOP_K                   int    default 3
            Number of top-evidence candidate labels evaluated per fragment per pass.
        FRAGMENT_MAX_PASSES              int    default 10
            Hard cap on iterative-refinement passes.
        FRAGMENT_UNKNOWN_DOUBT_BONUS     float  default 0.5
            Additive doubt bonus for currently-Unknown fragments so they get
            re-evaluated early in each pass.
        IDENTITY_TRANSITION_EPSILON      float  default 0.02
            Sticky-Markov transition leak used by the forward-backward
            smoother (same knob/semantics as the realtime decoder's).
        IDENTITY_ENABLE_SMOOTHING        bool   default True
            When True (default), cache evidence is forward-backward
            smoothed via ``smooth_trajectory_posteriors`` before being used
            for changepoint detection and assignment. When False, the
            smoothing step is skipped entirely and the raw per-frame cache
            evidence is used directly instead.
    cache : an open (mode="r") IdentityEvidenceCache, or None. Required for
        the self-sufficient/cache-sourced path; when omitted the solver
        produces the no-sidecar degrade (empty evidence, no reconstruction).
    catalog_spec : the ``IdentityCatalogSpec`` ``catalog`` was built from, or
        None. Required to remap each identity model's phase-local evidence
        onto a *cross-product* catalog (two or more identity models): the
        spec carries the per-entry factor structure the phase maps are built
        from. Omitted/None falls back to exact label matching, which is
        correct for a single identity model (its phase basis IS the global
        catalog) but would floor every phase label -- and, after
        renormalization, fabricate certainty on ``unknown`` -- on a
        composite catalog.
    evidence_trust : an ``evidence_trust.EvidenceTrust`` for this video, or
        None. When active, the solver tiers fragments by trusted evidence and
        (with ENABLE_PELT_SPLITTING) splits only at confident label switches
        in the TRUSTED-view sequence instead of running PELT on every frame's
        smoothed posterior. Inactive/None keeps the untiered path unchanged.
    trajectory_id_floor : lowest TrajectoryID any split may allocate. A caller
        solving several frames independently (per arena) passes the running
        global maximum + 1 so new IDs never collide across frames.
    """
    params = params or {}

    if trajectories_df is None or trajectories_df.empty:
        return trajectories_df if trajectories_df is not None else pd.DataFrame()

    known_labels = list(catalog.labels[1:])
    if not known_labels:
        return trajectories_df

    phase_label_maps: dict[str, dict[str, list[int]]] = {}
    if catalog_spec is not None:
        from hydra_suite.core.individual.identity.phase_remap import (
            build_phase_label_maps,
        )

        phase_label_maps = build_phase_label_maps(
            catalog_spec, catalog, params.get("CNN_CLASSIFIERS") or []
        )

    smoothed_by_traj: dict[Any, list[tuple[int, np.ndarray]]] | None = None
    raw_evidence: dict[Any, list[tuple[int, np.ndarray]]] = {}
    if cache is not None:
        try:
            from hydra_suite.core.individual.identity.phase_remap import (
                noncatalog_to_unknown_enabled,
            )

            raw_evidence = load_trajectory_evidence(
                trajectories_df,
                cache,
                catalog,
                phase_label_maps,
                noncatalog_to_unknown=noncatalog_to_unknown_enabled(params),
            )
        except Exception:
            log.exception(
                "fragment_solver: failed to load evidence from the identity "
                "evidence cache; proceeding without cache evidence."
            )
            raw_evidence = {}

        if raw_evidence:
            if bool(params.get("IDENTITY_ENABLE_SMOOTHING", True)):
                transition_epsilon = float(
                    params.get("IDENTITY_TRANSITION_EPSILON", 0.02)
                )
                smoothed_by_traj = {}
                for traj_id, sequence in raw_evidence.items():
                    frame_ids = [f for f, _ in sequence]
                    log_probs_list = [lp for _, lp in sequence]
                    smoothed = smooth_trajectory_posteriors(
                        log_probs_list, transition_epsilon
                    )
                    smoothed_by_traj[traj_id] = list(zip(frame_ids, smoothed))
            else:
                # Smoothing disabled: use the raw (already-normalized,
                # per-frame) cache evidence directly -- no forward-backward
                # chaining -- for changepoint detection and assignment.
                log.info(
                    "fragment_solver: IDENTITY_ENABLE_SMOOTHING is False; "
                    "using unsmoothed per-frame evidence."
                )
                smoothed_by_traj = {
                    traj_id: list(sequence)
                    for traj_id, sequence in raw_evidence.items()
                }
        else:
            log.info(
                "fragment_solver: identity evidence cache provided but no "
                "trajectory evidence matched; solver will no-op for identity "
                "(falls back to any CSV columns present)."
            )

    # Preserve the smoothed posteriors for the raw per-row annotation
    # (``IdentityFinalSmoothedLabel``/``...Confidence``) regardless of what
    # the evidence-quality breaker below decides for splitting/assignment --
    # a human proofreading the run should still see what the (uninformative)
    # source thought, even when the solver refuses to act on it.
    smoothed_for_annotation = smoothed_by_traj

    breaker_tripped = False
    if raw_evidence:
        quality = assess_evidence_quality(raw_evidence, catalog)
        if not quality.ok and quality.all_non_identifying:
            log.warning(
                "fragment_solver: all %d identity-evidence rows are "
                "confidently non-identifying (unknown / declared "
                "non-identifying classes) -- no identity to assign, so no "
                "split or assignment is attempted. This is expected for an "
                "untagged video; it is not a classifier fault.",
                quality.n_non_identifying,
            )
            smoothed_by_traj = None
            breaker_tripped = True
        elif not quality.ok:
            log.error(
                "fragment_solver: identity evidence is uninformative "
                "(confident=%.1f%% of detections, diversity=%.2f over %d "
                "frames) -- refusing to split or assign identities. Check "
                "the classifier's fit_policy / preprocessing.",
                quality.conf_frac * 100,
                quality.diversity,
                quality.n_frames,
            )
            smoothed_by_traj = None
            breaker_tripped = True

    trust_active = bool(
        evidence_trust is not None
        and getattr(evidence_trust, "active", False)
        and raw_evidence
        and not breaker_tripped
    )

    did_split = False
    pelt_requested = bool(params.get("ENABLE_PELT_SPLITTING", False))
    # Contact-gated switch splitting runs with the trust layer whether or not
    # the (PELT / trusted-view) changepoint splitter is enabled: it only cuts
    # where the evidence on both sides of a contact names different animals.
    contact_split = bool(
        trust_active
        and smoothed_by_traj
        and getattr(evidence_trust.settings, "contact_split", False)
    )
    if (pelt_requested and smoothed_by_traj) or contact_split:
        changepoints: dict[Any, list[int]] = {}
        methods = []
        if pelt_requested and smoothed_by_traj:
            if trust_active:
                changepoints = detect_trusted_label_switches(
                    trajectories_df, raw_evidence, evidence_trust
                )
                methods.append("trusted-view label-switch detection")
            else:
                changepoints = detect_identity_changepoints(
                    smoothed_by_traj, catalog, params
                )
                methods.append("PELT")
        if contact_split:
            contact_cuts = detect_contact_label_switches(
                trajectories_df, raw_evidence, evidence_trust
            )
            log.info(
                "fragment_solver: contact-gated switch detection found %d "
                "changepoints in %d trajectories.",
                sum(len(v) for v in contact_cuts.values()),
                len(contact_cuts),
            )
            for tid, cuts in contact_cuts.items():
                changepoints[tid] = sorted(set(changepoints.get(tid, [])) | set(cuts))
            methods.append("contact-gated switch detection")
        split_df = split_trajectories_at_changepoints(
            trajectories_df, changepoints, params, trajectory_id_floor
        )
        split_df = _drop_detectionless_split_pieces(split_df, changepoints)
        n_splits = sum(len(v) for v in changepoints.values())
        did_split = n_splits > 0
        log.info(
            "fragment_solver: %s found %d changepoints; %d → %d trajectories after splitting.",
            " + ".join(methods),
            n_splits,
            trajectories_df["TrajectoryID"].nunique(),
            split_df["TrajectoryID"].nunique(),
        )
    else:
        if params.get("ENABLE_PELT_SPLITTING", False):
            if breaker_tripped:
                # The ERROR log above already states the real reason
                # (evidence rejected as uninformative) -- don't say
                # "no evidence is available", which is misleading: evidence
                # WAS available, it was rejected by the breaker.
                log.info(
                    "fragment_solver: PELT splitting requested but the "
                    "evidence-quality breaker rejected the evidence "
                    "(see the ERROR above); skipping split."
                )
            else:
                log.info(
                    "fragment_solver: PELT splitting requested but no smoothed "
                    "cache evidence is available; skipping split."
                )
        split_df = trajectories_df
        log.info(
            "fragment_solver: iteratively assigning labels to %d existing trajectories.",
            trajectories_df["TrajectoryID"].nunique(),
        )

    if smoothed_for_annotation:
        split_df = _annotate_smoothed_labels(
            split_df, smoothed_for_annotation, catalog, params
        )

    if breaker_tripped:
        # Design spec section 3.4: on a tripped evidence-quality breaker, the
        # solver must not commit any label -- bypass solve_global_assignment
        # entirely so its Unknown-rescue pass (which commits *some* label to
        # every fragment even with zero informative evidence -- correct
        # behavior for the general no-cache/no-evidence path, but not what
        # the breaker is supposed to guarantee) never runs.
        solved = _write_no_evidence_outcome(split_df, catalog)
    else:
        solved = solve_global_assignment(
            split_df,
            catalog,
            params,
            evidence_by_traj=smoothed_by_traj,
            raw_evidence_by_traj=raw_evidence if trust_active else None,
            evidence_trust=evidence_trust if trust_active else None,
            trajectory_id_floor=trajectory_id_floor,
        )
    merged = merge_same_label_neighbours(solved, did_split=did_split)
    log.info(
        "fragment_solver: re-merged %d → %d trajectories after assignment.",
        solved["TrajectoryID"].nunique(),
        merged["TrajectoryID"].nunique(),
    )
    return merged
