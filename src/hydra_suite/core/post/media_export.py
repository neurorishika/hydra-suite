"""Qt-free media export: trajectory persistence, coordinate scaling, and the
annotated-video overlay chain. Extracted from trackerkit/gui/orchestrators/tracking.py
(Slice 3 of the headless-session-service program)."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import NamedTuple

import cv2
import numpy as np
import pandas as pd

from hydra_suite.core.individual.dataset.oriented_video import (
    OrientedTrackVideoExporter,
    TrackPoseOverlay,
)
from hydra_suite.core.individual.identity import columns as C
from hydra_suite.core.individual.properties.export import build_pose_keypoint_labels
from hydra_suite.core.post.video_output_scale import (
    resolve_video_output_scale,
    scaled_output_size,
)
from hydra_suite.utils.pose_visualization import (
    draw_pose_skeleton,
    normalize_pose_render_min_conf,
)
from hydra_suite.utils.profiling import bind_target
from hydra_suite.utils.video_decoder import (
    FrameSource,
    ThreadedFrameReader,
    default_decoder_candidates,
)
from hydra_suite.utils.video_encoder import VideoEncoder

logger = logging.getLogger(__name__)


def should_show_identity_video_overlay(config) -> bool:
    """Whether an annotated video may expose identity-derived labels/colors.

    User-mode exports retain a rich CSV as a short-lived intermediate so pose
    overlays can be rendered.  That file can contain identity columns from an
    earlier pass, but those columns must not override ``TrajectoryID`` labels
    when the run's master identity control was disabled.
    """
    if config is None:
        return True
    enabled = config.get("enable_identity_analysis")
    if enabled is False:
        return False
    method = config.get("identity_method")
    if method is None:
        # Preserve the public renderer's historical behavior for callers that
        # supply only visual configuration.
        return True
    return str(method).strip().lower() not in ("", "none", "none_disabled")


def scale_trajectories_to_original_space(trajectories_df, resize_factor):
    """Scale trajectory coordinates from resized space back to original video space."""
    if trajectories_df is None or trajectories_df.empty:
        return trajectories_df
    if resize_factor == 1.0:
        return trajectories_df
    scale_factor = 1.0 / resize_factor
    logger.info(
        f"Scaling trajectories to original video space (resize_factor={resize_factor:.3f}, scale_factor={scale_factor:.3f})"
    )
    result_df = trajectories_df.copy()
    result_df["X"] = result_df["X"] * scale_factor
    result_df["Y"] = result_df["Y"] * scale_factor
    logger.info(
        f"Scaled {len(result_df)} trajectory points to original video coordinates"
    )
    return result_df


def format_video_track_label(track_id, unique_identity_key=None) -> str:
    """Return the overlay label for one rendered track row."""
    token = str(unique_identity_key).strip() if unique_identity_key is not None else ""
    if token and token.lower() != "nan":
        try:
            from hydra_suite.core.post.identity_postprocess import parse_identity_key

            parsed = parse_identity_key(token)
        except Exception:
            parsed = {}
        if parsed:
            compact_parts = []
            cnn_parts_by_label: dict[str, list[str]] = {}
            for source in sorted(parsed):
                value = str(parsed[source]).strip()
                if not value:
                    continue
                if source == "apriltag":
                    compact_parts.append(f"Tag {value}")
                    continue
                if source.startswith("cnn:"):
                    parts = source.split(":")
                    label = parts[1] if len(parts) >= 2 else source
                    compact_value = value
                    if len(parts) >= 3:
                        compact_value = value
                    elif "+" in value:
                        pieces = []
                        for item in value.split("+"):
                            item = str(item).strip()
                            if not item:
                                continue
                            if ":" in item:
                                item = str(item.split(":", 1)[1]).strip()
                            if item:
                                pieces.append(item)
                        if pieces:
                            compact_value = " / ".join(pieces)
                    if compact_value:
                        cnn_parts_by_label.setdefault(label, []).append(compact_value)
                    continue
                compact_parts.append(f"{source}={value}")
            for label in sorted(cnn_parts_by_label):
                values = [value for value in cnn_parts_by_label[label] if value]
                if not values:
                    continue
                compact_parts.append(
                    values[0] if len(values) == 1 else " / ".join(values)
                )
            if compact_parts:
                return " | ".join(compact_parts)
        return token
    return f"ID{track_id}"


def _is_explicit_unknown_label(value) -> bool:
    """True when *value* is the literal, resolved ``"unknown"`` label token.

    Distinguishes "this identity tier resolved to unknown" from "this
    identity tier has no value at all" (missing/blank/NaN) -- the two must
    be handled differently by the resolved-identity priority chain below
    (I6): a genuinely resolved ``"unknown"`` must stop the fallthrough,
    while a blank/missing value must still let the chain continue to the
    next tier.
    """
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    return str(value).strip().lower() == "unknown"


def normalize_video_identity_color_key(value):
    """Return a stable identity color key token or an empty string."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    token = str(value).strip()
    if not token or token.lower() == "nan":
        return ""
    if token.lower() == "unknown":
        return ""
    try:
        from hydra_suite.core.post.identity_postprocess import parse_identity_key

        parsed = parse_identity_key(token)
    except Exception:
        parsed = {}
    if parsed:
        informative_values = [
            str(v).strip()
            for v in parsed.values()
            if str(v).strip() and str(v).strip().lower() != "unknown"
        ]
        if not informative_values:
            return ""
    return token


def build_video_track_label_array(trajectories_df, *, show_identity: bool = True):
    """Precompute one overlay label per row using stable identity when enabled."""
    if trajectories_df is None or len(trajectories_df) == 0:
        return np.asarray([], dtype=object)
    if not show_identity:
        return np.asarray(
            [
                format_video_track_label(track_id)
                for track_id in trajectories_df["TrajectoryID"]
            ],
            dtype=object,
        )
    track_ids = trajectories_df["TrajectoryID"].tolist()
    labels = [
        format_video_track_label(track_id, chosen_token)
        for track_id, chosen_token in zip(
            track_ids, _resolve_row_identity_tokens(trajectories_df)
        )
    ]
    return np.asarray(labels, dtype=object)


def _resolve_row_identity_tokens(trajectories_df) -> list:
    """Per-row resolved identity token (or None), by the overlay priority chain."""
    # Prioritize resolved final identity over raw per-frame classifier evidence (audit S8).
    identity_columns = [
        C.FINAL_LABEL,
        C.FINAL_SMOOTHED_LABEL,
        C.UNIQUE_IDENTITY_KEY,
    ]
    tokens = []
    for row_index in range(len(trajectories_df)):
        chosen_token = None
        for column in identity_columns:
            if column not in trajectories_df.columns:
                continue
            raw_value = trajectories_df.iloc[row_index][column]
            if column in (
                C.FINAL_LABEL,
                C.FINAL_SMOOTHED_LABEL,
            ) and _is_explicit_unknown_label(raw_value):
                # I6: "unknown" IS the resolved answer for this track (not a
                # missing value) -- stop here rather than falling through to
                # UniqueIdentityKey's raw per-frame classifier evidence.
                break
            token = normalize_video_identity_color_key(raw_value)
            if token:
                chosen_token = token
                break
        tokens.append(chosen_token)
    return tokens


def _filename_token(text) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._-")


def build_identity_track_video_names(trajectories_df) -> dict:
    """``{TrajectoryID: "<identity>_track<n>"}`` for identity-resolved tracks.

    A track's identity is its most frequent resolved token (same priority
    chain as the overlay label); ``n`` counts 1..k per identity in order of
    first appearance. Tracks with no resolved identity are omitted, so they
    keep their ``trajectory_XXXX`` name.
    """
    if trajectories_df is None or len(trajectories_df) == 0:
        return {}
    if "TrajectoryID" not in trajectories_df.columns:
        return {}
    df = pd.DataFrame(
        {
            "TrajectoryID": pd.to_numeric(
                trajectories_df["TrajectoryID"], errors="coerce"
            ),
            "FrameID": pd.to_numeric(
                trajectories_df.get(
                    "FrameID", pd.Series(0, index=trajectories_df.index)
                ),
                errors="coerce",
            ),
            "token": _resolve_row_identity_tokens(trajectories_df),
        }
    ).dropna(subset=["TrajectoryID"])
    first_frame = df.groupby("TrajectoryID")["FrameID"].min()
    labelled = df.dropna(subset=["token"])
    identity_by_track = {}
    for traj_id, tokens in labelled.groupby("TrajectoryID")["token"]:
        counts = tokens.value_counts()
        # Most frequent; ties broken by token text so the result is stable.
        best = sorted(counts[counts == counts.max()].index)[0]
        name = _filename_token(format_video_track_label(int(traj_id), best))
        if name:
            identity_by_track[int(traj_id)] = name
    ordered = sorted(
        identity_by_track,
        key=lambda t: (float(first_frame.get(t, np.inf)), t),
    )
    counters: dict = {}
    names = {}
    for traj_id in ordered:
        ident = identity_by_track[traj_id]
        counters[ident] = counters.get(ident, 0) + 1
        names[traj_id] = f"{ident}_track{counters[ident]}"
    return names


def build_track_pose_overlay(trajectories_df, params, config, *, scale=1.0):
    """Pose overlay for the per-track canonical videos, or None.

    Uses the oriented-video export's own ``final_media_export_pose_*``
    settings (same set as the annotated-video preview, set independently).
    """
    if trajectories_df is None or len(trajectories_df) == 0:
        return None
    if not bool(config.get("final_media_export_show_pose", False)):
        return None
    params = params or {}
    pose_edges, pose_column_triplets, show_pose = get_pose_column_info(
        params, {"video_show_pose": True}, trajectories_df
    )
    if not show_pose:
        return None
    _K = len(pose_column_triplets)
    _N = len(trajectories_df)
    keypoints = np.full((_N, _K, 3), np.nan, dtype=np.float32)
    for k, cols in enumerate(pose_column_triplets):
        for axis, col in enumerate(cols):
            keypoints[:, k, axis] = pd.to_numeric(
                trajectories_df[col], errors="coerce"
            ).to_numpy(dtype=np.float32)
    frame_ids = pd.to_numeric(trajectories_df["FrameID"], errors="coerce").to_numpy()
    track_ids = pd.to_numeric(
        trajectories_df["TrajectoryID"], errors="coerce"
    ).to_numpy()
    row_index = {}
    for row, (fid, tid) in enumerate(zip(frame_ids, track_ids)):
        if np.isfinite(fid) and np.isfinite(tid):
            row_index[(int(fid), int(tid))] = row

    color_mode = str(config.get("final_media_export_pose_color_mode", "track"))
    if color_mode.strip().lower() == "fixed":
        raw = config.get("final_media_export_pose_color", [255, 255, 255])
        try:
            fixed = tuple(int(max(0, min(255, float(v)))) for v in raw)
            if len(fixed) != 3:
                raise ValueError
        except Exception:
            fixed = (255, 255, 255)
        row_colors = [fixed] * _N
    else:
        show_identity = should_show_identity_video_overlay(config)
        row_colors = build_precomputed_color_palette(
            params.get("TRAJECTORY_COLORS", []),
            trajectories_df["TrajectoryID"].to_numpy(),
            build_video_track_color_key_array(
                trajectories_df, show_identity=show_identity
            ),
        )
    scale = float(scale)
    return TrackPoseOverlay(
        keypoints=keypoints,
        row_index=row_index,
        row_colors=[tuple(int(c) for c in color) for color in row_colors],
        edges=list(pose_edges),
        min_conf=normalize_pose_render_min_conf(
            params.get("POSE_MIN_KPT_CONF_VALID", 0.2)
        ),
        point_radius=max(
            1,
            _scaled_size(
                max(1, int(config.get("final_media_export_pose_point_radius", 3))),
                scale,
            ),
        ),
        point_thickness=_scaled_thickness(
            int(config.get("final_media_export_pose_point_thickness", -1)), scale
        ),
        line_thickness=_scaled_thickness(
            max(1, int(config.get("final_media_export_pose_line_thickness", 2))),
            scale,
        ),
    )


def resolve_final_media_video_scale(config) -> float:
    """``final_media_export_video_scale`` (1.0 = source pixel scale)."""
    try:
        value = float(config.get("final_media_export_video_scale", 1.0))
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(value) or value <= 0.0:
        return 1.0
    return float(min(8.0, max(0.1, value)))


def build_video_track_color_key_array(trajectories_df, *, show_identity: bool = True):
    """Precompute one color key per row, preferring identity evidence when enabled."""
    if trajectories_df is None or len(trajectories_df) == 0:
        return np.asarray([], dtype=object)
    if not show_identity:
        return np.asarray(
            [
                f"trajectory:{int(track_id)}"
                for track_id in trajectories_df["TrajectoryID"]
            ],
            dtype=object,
        )
    # Prioritize resolved final identity over raw per-frame classifier evidence (audit S8).
    identity_columns = [
        C.FINAL_LABEL,
        C.FINAL_SMOOTHED_LABEL,
        C.UNIQUE_IDENTITY_KEY,
    ]
    track_ids = trajectories_df["TrajectoryID"].tolist()
    color_keys = []
    for row_index, track_id in enumerate(track_ids):
        chosen_key = ""
        for column in identity_columns:
            if column not in trajectories_df.columns:
                continue
            raw_value = trajectories_df.iloc[row_index][column]
            if column in (
                C.FINAL_LABEL,
                C.FINAL_SMOOTHED_LABEL,
            ) and _is_explicit_unknown_label(raw_value):
                # I6: "unknown" IS the resolved answer for this track (not a
                # missing value) -- stop here rather than falling through to
                # UniqueIdentityKey's raw per-frame classifier evidence.
                break
            token = normalize_video_identity_color_key(raw_value)
            if token:
                chosen_key = f"identity:{token}"
                break
        if not chosen_key:
            chosen_key = f"trajectory:{int(track_id)}"
        color_keys.append(chosen_key)
    return np.asarray(color_keys, dtype=object)


def build_precomputed_color_palette(colors, _track_ids, color_keys):
    """Build per-row colors, reusing one color for rows with the same identity key."""
    _category20_colors = [
        (127, 127, 31),
        (188, 189, 34),
        (140, 86, 75),
        (255, 127, 14),
        (214, 39, 40),
        (255, 152, 150),
        (197, 176, 213),
        (148, 103, 189),
        (196, 156, 148),
        (227, 119, 194),
        (199, 199, 199),
        (140, 140, 140),
        (23, 190, 207),
        (158, 218, 229),
        (57, 59, 121),
        (82, 84, 163),
        (107, 110, 207),
        (156, 158, 222),
        (99, 121, 57),
        (140, 162, 82),
    ]
    _n_cat = len(_category20_colors)

    def _fallback_color(_track_id):
        _tid = int(_track_id)
        return (
            tuple(colors[_tid])
            if colors and _tid < len(colors)
            else _category20_colors[_tid % _n_cat]
        )

    _identity_palette = {}
    _next_identity_color_idx = 0
    _row_colors = []
    for _tid, _key in zip(_track_ids.tolist(), color_keys.tolist()):
        _key_token = str(_key)
        if _key_token.startswith("identity:"):
            if _key_token not in _identity_palette:
                _identity_palette[_key_token] = (
                    tuple(colors[_next_identity_color_idx])
                    if colors and _next_identity_color_idx < len(colors)
                    else _category20_colors[_next_identity_color_idx % _n_cat]
                )
                _next_identity_color_idx += 1
            _row_colors.append(_identity_palette[_key_token])
            continue
        _row_colors.append(_fallback_color(_tid))
    return _row_colors


def _scaled_size(value, scale):
    """A radius/length at output scale (``round``; identity at 1.0)."""
    return int(round(value * scale))


def _scaled_thickness(value, scale):
    """A line thickness at output scale, never below 1.

    Negative values are OpenCV's FILLED sentinel, not a size, and pass through.
    At scale 1.0 every caller's thickness is already >= 1, so this is identity.
    """
    if value < 0:
        return int(value)
    return max(1, int(round(value * scale)))


def build_video_draw_params(params, config, fps, trajectories_df, *, scale=1.0):
    """Return drawing parameters derived from params, config dict, and body size.

    Sizes are computed in source pixels exactly as before and then multiplied
    by ``scale`` (the video output scale), so ``scale=1.0`` is the historical
    result bit for bit.
    """
    scale = float(scale)
    colors = params.get("TRAJECTORY_COLORS", [])
    reference_body_size = params.get("REFERENCE_BODY_SIZE", 30.0)
    show_labels = bool(config.get("video_show_labels", True))
    show_orientation = bool(config.get("video_show_orientation", True))
    show_trails = bool(config.get("video_show_trails", False))
    trail_duration_sec = float(config.get("video_trail_duration", 1.0))
    trail_duration_frames = int(trail_duration_sec * fps)
    marker_size = float(config.get("video_marker_size", 0.3))
    text_scale = float(config.get("video_text_scale", 0.5))
    arrow_length = float(config.get("video_arrow_length", 0.7))
    advanced_config = params.get("ADVANCED_CONFIG", {})
    marker_radius = int(marker_size * reference_body_size)
    arrow_len = int(arrow_length * reference_body_size)
    text_size = 0.5 * text_scale
    marker_thickness = max(2, int(0.15 * reference_body_size))
    pose_point_radius = int(
        max(
            1,
            advanced_config.get("video_pose_point_radius", max(2, marker_radius // 3)),
        )
    )
    pose_point_thickness = int(advanced_config.get("video_pose_point_thickness", -1))
    pose_line_thickness = int(
        max(1, advanced_config.get("video_pose_line_thickness", 2))
    )
    pose_color_mode = (
        str(advanced_config.get("video_pose_color_mode", "track")).strip().lower()
    )
    pose_fixed_color_raw = advanced_config.get("video_pose_color", [255, 255, 255])
    if (
        isinstance(pose_fixed_color_raw, (list, tuple))
        and len(pose_fixed_color_raw) == 3
    ):
        try:
            pose_fixed_color = tuple(
                int(max(0, min(255, float(v)))) for v in pose_fixed_color_raw
            )
        except Exception:
            pose_fixed_color = (255, 255, 255)
    else:
        pose_fixed_color = (255, 255, 255)
    pose_min_conf = normalize_pose_render_min_conf(
        params.get("POSE_MIN_KPT_CONF_VALID", 0.2)
    )
    text_thickness = max(1, int(text_scale * 2))
    return dict(
        colors=colors,
        show_labels=show_labels,
        show_orientation=show_orientation,
        show_trails=show_trails,
        trail_duration_frames=trail_duration_frames,
        scale=scale,
        marker_radius=_scaled_size(marker_radius, scale),
        arrow_len=_scaled_size(arrow_len, scale),
        text_size=text_size * scale,
        text_scale=text_scale,
        text_thickness=_scaled_thickness(text_thickness, scale),
        label_pad=5 * scale,
        marker_thickness=_scaled_thickness(marker_thickness, scale),
        pose_point_radius=max(1, _scaled_size(pose_point_radius, scale)),
        pose_point_thickness=_scaled_thickness(pose_point_thickness, scale),
        pose_line_thickness=_scaled_thickness(pose_line_thickness, scale),
        pose_color_mode=pose_color_mode,
        pose_fixed_color=pose_fixed_color,
        pose_min_conf=pose_min_conf,
        advanced_config=advanced_config,
    )


def get_pose_column_info(params, advanced_config, trajectories_df):
    """Return (pose_edges, pose_column_triplets, show_pose) for video rendering."""
    pose_edges = []
    pose_column_triplets = []
    show_pose = bool(advanced_config.get("video_show_pose", True))
    pose_col_pattern = re.compile(r"^PoseKpt_(.+)_(X|Y|Conf)$")
    pose_labels_available = {}
    for col in trajectories_df.columns:
        m = pose_col_pattern.match(str(col))
        if m is None:
            continue
        label = m.group(1)
        axis = m.group(2)
        pose_labels_available.setdefault(label, set()).add(axis)
    if not pose_labels_available:
        show_pose = False
    if show_pose:
        skeleton_names = []
        skeleton_file = str(params.get("POSE_SKELETON_FILE", "")).strip()
        if skeleton_file and os.path.exists(skeleton_file):
            try:
                with open(skeleton_file, "r", encoding="utf-8") as f:
                    skeleton_data = json.load(f)
                names_raw = skeleton_data.get(
                    "keypoint_names", skeleton_data.get("keypoints", [])
                )
                skeleton_names = [str(n) for n in names_raw]
                raw_edges = skeleton_data.get(
                    "skeleton_edges", skeleton_data.get("edges", [])
                )
                for edge in raw_edges:
                    if isinstance(edge, (list, tuple)) and len(edge) >= 2:
                        try:
                            pose_edges.append((int(edge[0]), int(edge[1])))
                        except Exception:
                            continue
            except Exception:
                pose_edges = []
        ordered_labels = build_pose_keypoint_labels(skeleton_names, len(skeleton_names))
        extras = sorted(
            [lbl for lbl in pose_labels_available.keys() if lbl not in ordered_labels]
        )
        ordered_labels.extend(extras)
        for label in ordered_labels:
            axes = pose_labels_available.get(label, set())
            if {"X", "Y", "Conf"}.issubset(axes):
                pose_column_triplets.append(
                    (
                        f"PoseKpt_{label}_X",
                        f"PoseKpt_{label}_Y",
                        f"PoseKpt_{label}_Conf",
                    )
                )
        if not pose_column_triplets:
            show_pose = False
    return pose_edges, pose_column_triplets, show_pose


def preextract_traj_arrays(
    trajectories_df,
    show_pose,
    pose_column_triplets,
    show_trails,
    *,
    show_identity: bool = True,
):
    """Pre-extract trajectory arrays and index structures for O(1)/O(log N) lookups."""
    _frame_ids = trajectories_df["FrameID"].to_numpy(dtype=np.int32)
    _track_ids = trajectories_df["TrajectoryID"].to_numpy(dtype=np.int32)
    _xs = trajectories_df["X"].to_numpy(dtype=np.float64)
    _ys = trajectories_df["Y"].to_numpy(dtype=np.float64)
    _label_texts = build_video_track_label_array(
        trajectories_df, show_identity=show_identity
    )
    _thetas = (
        trajectories_df["Theta"].to_numpy(dtype=np.float64)
        if "Theta" in trajectories_df.columns
        else np.full(len(trajectories_df), np.nan)
    )
    _pose_kpts = None
    if show_pose and pose_column_triplets:
        _K = len(pose_column_triplets)
        _N = len(trajectories_df)
        _pose_kpts = np.full((_K, _N, 3), np.nan, dtype=np.float32)
        for _k, (_x_col, _y_col, _c_col) in enumerate(pose_column_triplets):
            if _x_col in trajectories_df.columns:
                _pose_kpts[_k, :, 0] = trajectories_df[_x_col].to_numpy(
                    dtype=np.float32
                )
            if _y_col in trajectories_df.columns:
                _pose_kpts[_k, :, 1] = trajectories_df[_y_col].to_numpy(
                    dtype=np.float32
                )
            if _c_col in trajectories_df.columns:
                _pose_kpts[_k, :, 2] = trajectories_df[_c_col].to_numpy(
                    dtype=np.float32
                )
    traj_indices_by_frame: dict = {}
    for _i in range(len(_frame_ids)):
        _fid = int(_frame_ids[_i])
        if _fid not in traj_indices_by_frame:
            traj_indices_by_frame[_fid] = []
        traj_indices_by_frame[_fid].append(_i)
    _track_sorted_row_indices: dict = {}
    _track_sorted_frame_vals: dict = {}
    if show_trails:
        _tmp_track: dict = {}
        for _i in range(len(_track_ids)):
            _tid = int(_track_ids[_i])
            if _tid not in _tmp_track:
                _tmp_track[_tid] = []
            _tmp_track[_tid].append(_i)
        for _tid, _idxs in _tmp_track.items():
            _idx_arr = np.asarray(_idxs, dtype=np.int32)
            _order = np.argsort(_frame_ids[_idx_arr])
            _track_sorted_row_indices[_tid] = _idx_arr[_order]
            _track_sorted_frame_vals[_tid] = _frame_ids[_idx_arr[_order]]
    return (
        _frame_ids,
        _track_ids,
        _xs,
        _ys,
        _label_texts,
        _thetas,
        _pose_kpts,
        traj_indices_by_frame,
        _track_sorted_row_indices,
        _track_sorted_frame_vals,
    )


def draw_trail_for_track(
    frame,
    track_id,
    frame_idx,
    color,
    _xs,
    _ys,
    _track_sorted_frame_vals,
    _track_sorted_row_indices,
    trail_duration_frames,
    marker_thickness,
):
    """Draw the fading trail for a single track on the given frame."""
    if track_id not in _track_sorted_frame_vals:
        return
    _sfv = _track_sorted_frame_vals[track_id]
    _sri = _track_sorted_row_indices[track_id]
    _lo = int(np.searchsorted(_sfv, frame_idx - trail_duration_frames, side="left"))
    _hi = int(np.searchsorted(_sfv, frame_idx, side="left"))
    if _hi - _lo < 2:
        return
    _trail_xs = _xs[_sri[_lo:_hi]]
    _trail_ys = _ys[_sri[_lo:_hi]]
    _trail_fs = _sfv[_lo:_hi]
    _trail_lw = max(1, marker_thickness // 2)
    for _seg in range(_hi - _lo - 1):
        _px1, _py1 = _trail_xs[_seg], _trail_ys[_seg]
        _px2, _py2 = _trail_xs[_seg + 1], _trail_ys[_seg + 1]
        if np.isnan(_px1) or np.isnan(_py1) or np.isnan(_px2) or np.isnan(_py2):
            continue
        # No line across frames the trajectory has no row for (a gap left
        # unfilled by interpolation).
        if int(_trail_fs[_seg + 1]) - int(_trail_fs[_seg]) > 1:
            continue
        _age = frame_idx - int(_trail_fs[_seg])
        _alpha = 1.0 - (_age / trail_duration_frames)
        cv2.line(
            frame,
            (int(_px1), int(_py1)),
            (int(_px2), int(_py2)),
            (int(color[0] * _alpha), int(color[1] * _alpha), int(color[2] * _alpha)),
            _trail_lw,
        )


def draw_single_track_on_frame(
    frame,
    row_i,
    track_id,
    cx,
    cy,
    color,
    draw_p,
    _thetas,
    _pose_kpts,
    _label_texts,
    pose_edges,
):
    """Draw circle, label, orientation arrow, and pose for a single track."""
    marker_radius = draw_p["marker_radius"]
    marker_thickness = draw_p["marker_thickness"]
    cv2.circle(frame, (cx, cy), marker_radius, color, marker_thickness)
    if draw_p["show_labels"]:
        label_offset = int(marker_radius + draw_p["label_pad"])
        cv2.putText(
            frame,
            str(_label_texts[row_i]),
            (cx + label_offset, cy - label_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            draw_p["text_size"],
            color,
            draw_p["text_thickness"],
        )
    if draw_p["show_orientation"]:
        _theta = _thetas[row_i]
        if not np.isnan(_theta):
            cv2.arrowedLine(
                frame,
                (cx, cy),
                (
                    int(cx + draw_p["arrow_len"] * np.cos(_theta)),
                    int(cy + draw_p["arrow_len"] * np.sin(_theta)),
                ),
                color,
                marker_thickness,
                tipLength=0.3,
            )
    if _pose_kpts is not None:
        kpts_arr = _pose_kpts[:, row_i, :]
        if np.any(np.isfinite(kpts_arr[:, 2])):
            pose_color = (
                color
                if draw_p["pose_color_mode"] == "track"
                else draw_p["pose_fixed_color"]
            )
            draw_pose_skeleton(
                frame,
                kpts_arr,
                pose_edges,
                pose_color,
                min_conf=draw_p["pose_min_conf"],
                line_thickness=draw_p["pose_line_thickness"],
                point_radius=draw_p["pose_point_radius"],
                point_thickness=draw_p["pose_point_thickness"],
            )


class AnnotatedDrawState(NamedTuple):
    """Everything the per-frame overlay draw needs, already at output scale."""

    draw_p: dict
    pose_edges: list
    show_pose: bool
    arrays: tuple


def prepare_annotated_draw_state(
    trajectories_df, params, config, fps, *, scale=1.0, scale_xy=None
):
    """Build the draw parameters and trajectory arrays for one render.

    ``scale`` multiplies every size (radii, lengths, thicknesses, text);
    ``scale_xy`` = (output_w / source_w, output_h / source_h) multiplies every
    coordinate -- positions, trails and pose keypoints -- once, up front, so
    the per-frame draw works directly in output pixels. Both default to 1.0,
    which leaves every array and size exactly as the source-resolution draw.
    """
    sx, sy = (float(scale), float(scale)) if scale_xy is None else map(float, scale_xy)
    draw_p = build_video_draw_params(params, config, fps, trajectories_df, scale=scale)
    show_identity = should_show_identity_video_overlay(config)
    pose_edges, pose_column_triplets, show_pose = get_pose_column_info(
        params, draw_p["advanced_config"], trajectories_df
    )
    (
        _frame_ids,
        _track_ids,
        _xs,
        _ys,
        _label_texts,
        _thetas,
        _pose_kpts,
        traj_indices_by_frame,
        _track_sorted_row_indices,
        _track_sorted_frame_vals,
    ) = preextract_traj_arrays(
        trajectories_df,
        show_pose,
        pose_column_triplets,
        draw_p["show_trails"],
        show_identity=show_identity,
    )
    if sx != 1.0:
        _xs = _xs * sx
    if sy != 1.0:
        _ys = _ys * sy
    if _pose_kpts is not None and (sx != 1.0 or sy != 1.0):
        _pose_kpts = _pose_kpts.copy()
        _pose_kpts[:, :, 0] *= np.float32(sx)
        _pose_kpts[:, :, 1] *= np.float32(sy)
    _color_keys = build_video_track_color_key_array(
        trajectories_df, show_identity=show_identity
    )
    _row_colors = build_precomputed_color_palette(
        draw_p["colors"], _track_ids, _color_keys
    )
    arrays = (
        _frame_ids,
        _track_ids,
        _xs,
        _ys,
        _label_texts,
        _thetas,
        _pose_kpts,
        traj_indices_by_frame,
        _track_sorted_row_indices,
        _track_sorted_frame_vals,
        _row_colors,
    )
    return AnnotatedDrawState(draw_p, pose_edges, show_pose, arrays)


def draw_annotations_on_frame(frame, frame_idx, state):
    """Draw every track's overlay for ``frame_idx`` onto ``frame`` in place."""
    draw_p = state.draw_p
    (
        _frame_ids,
        _track_ids,
        _xs,
        _ys,
        _label_texts,
        _thetas,
        _pose_kpts,
        traj_indices_by_frame,
        _track_sorted_row_indices,
        _track_sorted_frame_vals,
        _row_colors,
    ) = state.arrays
    frame_row_indices = traj_indices_by_frame.get(frame_idx, [])

    if draw_p["show_trails"]:
        for row_i in frame_row_indices:
            track_id = int(_track_ids[row_i])
            color = tuple(_row_colors[row_i])
            draw_trail_for_track(
                frame,
                track_id,
                frame_idx,
                color,
                _xs,
                _ys,
                _track_sorted_frame_vals,
                _track_sorted_row_indices,
                draw_p["trail_duration_frames"],
                draw_p["marker_thickness"],
            )

    for row_i in frame_row_indices:
        track_id = int(_track_ids[row_i])
        cx_f, cy_f = _xs[row_i], _ys[row_i]
        if np.isnan(cx_f) or np.isnan(cy_f):
            continue
        cx, cy = int(cx_f), int(cy_f)
        color = tuple(_row_colors[row_i])
        draw_single_track_on_frame(
            frame,
            row_i,
            track_id,
            cx,
            cy,
            color,
            draw_p,
            _thetas,
            _pose_kpts if state.show_pose else None,
            _label_texts,
            state.pose_edges,
        )


def probe_video_for_render(video_path):
    """Return ``(fps, total_frames, width, height)`` via cv2, or None.

    Metadata deliberately still comes from ``cv2.VideoCapture`` -- the frame
    count it reports is what ``compute_video_frame_range`` has always clamped
    START/END against, so the rendered frame range is unchanged.
    """
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return None
        return (
            cap.get(cv2.CAP_PROP_FPS),
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()


class _EncodeStage:
    """``VideoEncoder`` on its own thread behind a small bounded queue.

    An encoder exception is captured and re-raised on the next ``put``/
    ``finish`` so a dead writer can never deadlock or be silently ignored.
    """

    def __init__(self, encoder, maxsize=4):
        import queue as _queue
        import threading as _threading

        self._encoder = encoder
        self._q = _queue.Queue(maxsize=maxsize)
        self.error = None
        self._thread = _threading.Thread(
            target=bind_target(self._run), name="video-encode", daemon=True
        )
        self._thread.start()

    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            if self.error is not None:
                continue  # drain so the producer never blocks
            try:
                self._encoder.write(item)
            except Exception as exc:
                self.error = exc

    def put(self, frame):
        if self.error is not None:
            raise self.error
        self._q.put(frame)

    def finish(self):
        """Flush the queue, stop the thread, release the encoder."""
        self._q.put(None)
        self._thread.join()
        try:
            self._encoder.release()
        except Exception as exc:
            if self.error is None:
                self.error = exc


def _remove_partial_output(output_path):
    try:
        if os.path.exists(output_path):
            os.remove(output_path)
    except OSError:
        logger.warning("Could not delete partial video: %s", output_path)


def compute_video_frame_range(params, total_video_frames):
    """Return (start_frame, end_frame, total_frames) clamped to video bounds."""
    start_frame = int(params.get("START_FRAME", 0) or 0)
    end_frame = params.get("END_FRAME", None)
    if end_frame is None:
        end_frame = total_video_frames - 1 if total_video_frames > 0 else 0
    end_frame = int(end_frame)
    if total_video_frames > 0:
        start_frame = max(0, min(start_frame, total_video_frames - 1))
        end_frame = max(start_frame, min(end_frame, total_video_frames - 1))
    total_frames = max(0, end_frame - start_frame + 1)
    logger.info(
        f"Exporting tracked frame range: {start_frame}-{end_frame} ({total_frames} frames)"
    )
    return start_frame, end_frame, total_frames


def load_video_trajectories(final_csv_path):
    """Load best available trajectories for video generation (prefers rich export CSV)."""
    from hydra_suite.core.post.rich_export import rich_export_path

    if not final_csv_path:
        return None, None
    candidates = [
        rich_export_path(final_csv_path),
        rich_export_path(final_csv_path, legacy=True),
        final_csv_path,
    ]
    candidate = next((path for path in candidates if os.path.exists(path)), None)
    if not candidate:
        return None, None
    try:
        return pd.read_csv(candidate), candidate
    except Exception:
        logger.exception("Failed to load video trajectories from: %s", candidate)
        return None, None


def render_annotated_video(
    *,
    trajectories_df,
    video_path,
    output_path,
    params,
    config,
    progress=None,
    should_stop=None,
    decoder_candidates=None,
):
    """Generate an annotated overlay video from post-processed trajectories.

    Three stages, each on its own thread: decode (hardware where available,
    already at the output size -- ``video_output_scale``, default 0.5), draw
    (this thread, in output pixels) and encode (``VideoEncoder``).

    Returns the output path on success, or None on failure/cancellation
    (partial output file is deleted on cancellation so no half-written video
    survives). A decode/encode error is re-raised after the partial output is
    removed. ``decoder_candidates`` overrides the decoder ladder (tests,
    benchmarks).
    """
    logger.info("=" * 80)
    logger.info("Generating video from post-processed trajectories...")
    logger.info("=" * 80)

    if trajectories_df is None or trajectories_df.empty:
        return None
    if not video_path or not output_path:
        logger.error("Video input or output path not specified")
        return None
    scale = resolve_video_output_scale(config)

    meta = probe_video_for_render(video_path)
    if meta is None:
        return None
    fps, total_video_frames, src_w, src_h = meta
    out_w, out_h = scaled_output_size(src_w, src_h, scale)

    start_frame, end_frame, total_frames = compute_video_frame_range(
        params, total_video_frames
    )
    if total_frames <= 0:
        logger.error("Invalid frame range for video generation.")
        return None

    state = prepare_annotated_draw_state(
        trajectories_df,
        params,
        config,
        fps,
        scale=scale,
        scale_xy=(out_w / src_w, out_h / src_h),
    )
    candidates = (
        list(decoder_candidates)
        if decoder_candidates is not None
        else default_decoder_candidates(
            video_path, out_w, out_h, start_frame=start_frame
        )
    )

    try:
        encoder = VideoEncoder(output_path, fps=fps, width=out_w, height=out_h)
    except Exception:
        logger.error(f"Failed to create output video: {output_path}")
        return None
    logger.info(
        f"Writing video: {out_w}x{out_h} @ {fps} FPS "
        f"(source {src_w}x{src_h}, scale {scale:g})"
    )

    decoder = ThreadedFrameReader(
        lambda: FrameSource(
            candidates, start_frame=start_frame, out_size=(out_w, out_h)
        ),
        max_frames=total_frames,
        thread_wrapper=bind_target,
    ).start()
    writer = _EncodeStage(encoder)
    cancelled = False
    try:
        for rel_idx in range(total_frames):
            if should_stop is not None and should_stop():
                cancelled = True
                break
            frame = decoder.get()
            if frame is None:
                break
            draw_annotations_on_frame(frame, start_frame + rel_idx, state)
            writer.put(frame)
            if progress is not None and rel_idx % 30 == 0:
                pct = int(((rel_idx + 1) / total_frames) * 100)
                progress(pct, "Generating video...")
    except BaseException:
        decoder.close()
        writer.finish()
        _remove_partial_output(output_path)
        raise
    decoder.close()
    writer.finish()
    if writer.error is not None:
        _remove_partial_output(output_path)
        raise writer.error

    if cancelled:
        logger.info("Annotated video generation cancelled; removing partial output.")
        _remove_partial_output(output_path)
        return None

    logger.info(f"✓ Video saved to: {output_path}")
    logger.info("=" * 80)
    return output_path


def export_final_media(
    *,
    final_csv_path,
    config,
    video_path,
    detection_cache_path,
    interpolated_roi_npz_path,
    fps,
    image_root,
    video_root,
    export_images,
    export_videos,
    background_color,
    geometry=None,
    params=None,
    progress=None,
    should_stop=None,
):
    """Export final canonical stills and/or orientation-fixed per-track videos.

    ``geometry`` is the session's project-wide Layer 1
    :class:`~hydra_suite.core.canonicalization.geometry.CanonicalGeometry`.
    It MUST be threaded through: without it the exporter falls back to its own
    DEFAULT geometry, which silently diverges from the canvas every other
    crop-consuming stage in the same session used.

    Returns the exporter result dict, or None if nothing is requested or the
    final CSV / detection cache is missing."""
    if not export_images and not export_videos:
        return None
    if not final_csv_path or not os.path.exists(final_csv_path):
        return None
    if not detection_cache_path or not os.path.exists(detection_cache_path):
        logger.warning(
            "Skipping final canonical media export: no compatible detection cache is available."
        )
        return None
    if export_images and image_root is None:
        logger.warning(
            "Skipping final canonical image export: no image output directory found."
        )
        export_images = False
    if export_videos and video_root is None:
        logger.warning(
            "Skipping final media video export: no video output directory found."
        )
        export_videos = False
    if not export_images and not export_videos:
        return None

    from pathlib import Path

    export_root = video_root or image_root
    image_output_dir = (
        str((Path(image_root) / "images").expanduser()) if image_root else None
    )

    suppress_dataset = bool(
        config.get("suppress_foreign_obb_individual_dataset", False)
    )
    suppress_videos = bool(config.get("suppress_foreign_obb_oriented_videos", False))
    suppress_foreign_obb = suppress_videos if export_videos else suppress_dataset

    render_scale = resolve_final_media_video_scale(config)
    track_video_names = {}
    pose_overlay = None
    if export_videos:
        # Pose keypoints and resolved identity live in the rich CSV (relink
        # rewrites the final CSV with the same TrajectoryIDs, so rows join on
        # (FrameID, TrajectoryID)).
        media_df, _ = load_video_trajectories(final_csv_path)
        if media_df is not None and not media_df.empty:
            if should_show_identity_video_overlay(config):
                track_video_names = build_identity_track_video_names(media_df)
            pose_overlay = build_track_pose_overlay(
                media_df, params, config, scale=render_scale
            )

    exporter = OrientedTrackVideoExporter(
        str(export_root),
        final_csv_path,
        video_path=video_path,
        detection_cache_path=detection_cache_path,
        interpolated_roi_npz_path=interpolated_roi_npz_path,
        fps=fps,
        background_color=tuple(int(c) for c in background_color),
        suppress_foreign_obb=suppress_foreign_obb,
        suppress_foreign_obb_images=suppress_dataset,
        suppress_foreign_obb_videos=suppress_videos,
        export_images=export_images,
        image_output_dir=image_output_dir,
        image_interval=int(config.get("individual_save_interval", 1)),
        image_format=str(config.get("individual_output_format", "png")),
        export_videos=export_videos,
        fix_direction_flips=bool(
            config.get("final_media_export_fix_direction_flips", False)
        ),
        heading_flip_max_burst=int(
            config.get("final_media_export_heading_flip_burst", 5)
        ),
        enable_affine_stabilization=bool(
            config.get("final_media_export_enable_affine_stabilization", False)
        ),
        stabilization_window=int(
            config.get("final_media_export_stabilization_window", 5)
        ),
        output_subdir="",
        geometry=geometry,
        render_scale=render_scale,
        track_video_names=track_video_names,
        pose_overlay=pose_overlay,
    )
    result = exporter.export(progress_callback=progress, should_stop=should_stop)
    if track_video_names and exporter.output_dir is not None:
        _write_track_video_index(exporter.output_dir, track_video_names)
    return result.to_dict()


def _write_track_video_index(output_dir, track_video_names) -> None:
    """``track_index.csv``: which TrajectoryID each identity-named video holds."""
    from pathlib import Path

    rows = [
        {"video": f"{name}.mp4", "TrajectoryID": int(traj_id)}
        for traj_id, name in sorted(track_video_names.items())
        if (Path(output_dir) / f"{name}.mp4").exists()
    ]
    if not rows:
        return
    try:
        pd.DataFrame(rows).to_csv(Path(output_dir) / "track_index.csv", index=False)
    except Exception:
        logger.warning(
            "Failed to write track_index.csv in %s", output_dir, exc_info=True
        )
