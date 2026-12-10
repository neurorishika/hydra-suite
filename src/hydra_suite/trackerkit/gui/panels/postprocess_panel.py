"""PostProcessPanel — trajectory cleaning, relinking, and interpolation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from hydra_suite.core.post.video_output_scale import (
    DEFAULT_VIDEO_OUTPUT_SCALE,
    MAX_VIDEO_OUTPUT_SCALE,
    MIN_VIDEO_OUTPUT_SCALE,
)
from hydra_suite.trackerkit.config.schemas import TrackerConfig
from hydra_suite.trackerkit.gui.widgets.collapsible import CollapsibleGroupBox

if TYPE_CHECKING:
    from hydra_suite.trackerkit.gui.main_window import MainWindow


class PostProcessPanel(QWidget):
    """Trajectory post-processing: cleaning, velocity breaks, and interpolation."""

    config_changed: Signal = Signal(object)

    def __init__(
        self,
        main_window: "MainWindow",
        config: TrackerConfig,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._main_window = main_window
        self._config = config
        self._layout = QVBoxLayout(self)
        self._build_ui()

    def _build_ui(self) -> None:
        """Populate the panel layout."""
        layout = self._layout
        layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        content = QWidget()
        vbox = QVBoxLayout(content)
        vbox.setContentsMargins(6, 6, 6, 6)
        vbox.setSpacing(8)
        self._main_window._set_compact_scroll_layout(vbox)

        # Post-Processing
        g_pp = QGroupBox("How should tracks be cleaned after tracking?")
        self._main_window._set_compact_section_widget(g_pp)
        vl_pp = QVBoxLayout(g_pp)
        vl_pp.addWidget(
            self._main_window._create_help_label(
                "Clean trajectories after tracking by removing outliers and splitting at identity swaps. "
                "Velocity/distance breaks detect unrealistic jumps that indicate ID switching."
            )
        )
        self.enable_postprocessing = QCheckBox("Auto-clean trajectories")
        self.enable_postprocessing.setChecked(True)
        self.enable_postprocessing.setToolTip(
            "Automatically clean trajectories by removing outliers and fragments.\n"
            "Uses velocity and distance thresholds to detect anomalies.\n"
            "Recommended: Enable for cleaner data output."
        )
        self.enable_postprocessing.stateChanged.connect(self._on_cleaning_toggled)
        vl_pp.addWidget(self.enable_postprocessing)

        self.cleaning_sections_widget = QWidget()
        cleaning_sections_layout = QVBoxLayout(self.cleaning_sections_widget)
        cleaning_sections_layout.setContentsMargins(0, 0, 0, 0)
        cleaning_sections_layout.setSpacing(8)

        self.g_cleaning_filters, f_cleaning_filters = self._create_subsection_form(
            "Trajectory Filters",
            "Core cleanup thresholds that remove very short fragments and split long occlusions.",
        )

        self.g_motion_breaks, f_motion_breaks = self._create_subsection_form(
            "Motion Breaks",
            "Detect abrupt jumps that usually indicate identity swaps or implausible motion.",
        )

        self.g_relinking, f_relinking = self._create_subsection_form(
            "Fragment Relinking",
            "Reconnect fragments conservatively after the interpolated post-pass, when "
            "motion (and pose, when available) remain consistent.\n\n"
            "Only runs as part of that post-pass, which requires YOLO-OBB detection, "
            "occlusion interpolation, and at least one of: canonical crop export, pose "
            "extraction, or final media video export. Without those this section is "
            "hidden, because the setting would have no effect.",
        )

        self.g_pose_quality, f_pose_quality = self._create_subsection_form(
            "Pose Quality",
            "Only used when pose extraction is enabled. These gates suppress weak pose rows and temporal outliers.",
        )

        self.g_gap_filling, f_gap_filling = self._create_subsection_form(
            "Gap Filling",
            "How short gaps in a trajectory are filled once cleaning has run.",
        )

        self.g_interpolation_merge, f_interpolation_merge = (
            self._create_subsection_form(
                "Merge And Stitching",
                "Control how forward/backward trajectories are merged into final clean tracks, "
                "and how consecutive fragments are stitched back together.\n\n"
                "Stitching reconnects fragments using motion prediction (end-velocity x gap), "
                "heading consistency, and a density-aware spatial gate. To stay conservative, "
                "a stitch is accepted only when it is unambiguously better than the runner-up "
                "and both endpoints agree on each other as the best partner.",
            )
        )

        self.spin_min_trajectory_length = QDoubleSpinBox()
        self.spin_min_trajectory_length.setRange(0.01, 60.0)
        self.spin_min_trajectory_length.setSingleStep(0.1)
        self.spin_min_trajectory_length.setDecimals(2)
        self.spin_min_trajectory_length.setValue(0.33)
        self.spin_min_trajectory_length.setToolTip(
            "Remove trajectories shorter than this (seconds).\n"
            "Converted to frames using the acquisition frame rate.\n"
            "Filters out brief false detections and transient tracks.\n"
            "Recommended: 0.15-1.0 s depending on video length."
        )
        self.lbl_min_trajectory_length = QLabel("Minimum trajectory length (seconds)")
        self.spin_max_occlusion_gap = QDoubleSpinBox()
        self.spin_max_occlusion_gap.setRange(0.0, 10.0)
        self.spin_max_occlusion_gap.setSingleStep(0.1)
        self.spin_max_occlusion_gap.setDecimals(2)
        self.spin_max_occlusion_gap.setValue(1.0)
        self.spin_max_occlusion_gap.setToolTip(
            "Maximum occlusion duration before splitting trajectory (seconds).\n"
            "Converted to frames using the acquisition frame rate.\n"
            "Prevents unreliable interpolation across long gaps.\n"
            "Set to 0 to disable occlusion-based splitting.\n"
            "Recommended: 0.5-2.0 s for typical tracking scenarios."
        )
        self.lbl_max_occlusion_gap = QLabel("Maximum occlusion gap (seconds)")
        self.cleaning_duration_row_widget = self._build_field_grid(
            [
                (self.lbl_min_trajectory_length, self.spin_min_trajectory_length),
                (self.lbl_max_occlusion_gap, self.spin_max_occlusion_gap),
            ],
            columns=2,
        )
        f_cleaning_filters.addRow(self.cleaning_duration_row_widget)

        self.spin_max_velocity_break = QDoubleSpinBox()
        self.spin_max_velocity_break.setRange(1.0, 500.0)
        self.spin_max_velocity_break.setSingleStep(5.0)
        self.spin_max_velocity_break.setDecimals(1)
        self.spin_max_velocity_break.setValue(50.0)
        self.spin_max_velocity_break.setToolTip(
            "Maximum velocity (body-sizes/second) before breaking trajectory.\n"
            "Splits tracks at unrealistic speed jumps (likely identity swaps).\n"
            "Independent of frame rate - automatically scaled by FPS.\n"
            "Recommended: 30-100 body-sizes/s for typical animal motion."
        )
        self.lbl_max_velocity_break = QLabel(
            "Break trajectory above speed (body lengths/sec)"
        )

        # Not "after pose interpolation": the pass this hooks into is the
        # interpolated post-pass, which pose is only one trigger for.
        self.chk_enable_tracklet_relinking = QCheckBox(
            "Relink fragments after interpolation"
        )
        self.chk_enable_tracklet_relinking.setChecked(False)
        self.chk_enable_tracklet_relinking.setToolTip(
            "\u26a0 USE WITH CAUTION \u2014 disabled by default.\n"
            "\n"
            "Reconnect short trajectory fragments once the interpolated post-pass\n"
            "completes. In dense multi-animal scenes this can cause identity swaps by\n"
            "incorrectly joining fragments that belong to different animals.\n"
            "\n"
            "Scoring is motion-based (predicted position, jump limit, heading gate).\n"
            "Pose similarity adds a further constraint when pose data is present; it\n"
            "is not required.\n"
            "\n"
            "Bidirectional tracking (forward + backward pass) already handles most\n"
            "occlusion recovery. Enable relinking only if you see fragmented trajectories\n"
            "that bidirectional tracking could not repair, and verify results carefully."
        )
        f_relinking.addRow(self.chk_enable_tracklet_relinking)

        self.spin_relink_pose_max_distance = QDoubleSpinBox()
        self.spin_relink_pose_max_distance.setRange(0.05, 5.0)
        self.spin_relink_pose_max_distance.setSingleStep(0.05)
        self.spin_relink_pose_max_distance.setDecimals(2)
        self.spin_relink_pose_max_distance.setValue(0.45)
        self.spin_relink_pose_max_distance.setToolTip(
            "Maximum normalized same-keypoint pose distance allowed when relinking fragments.\n"
            "Lower values are stricter and reduce risky merges."
        )
        self.lbl_relink_pose_max_distance = QLabel("Max normalized pose distance")

        self.spin_pose_export_min_valid_fraction = QDoubleSpinBox()
        self.spin_pose_export_min_valid_fraction.setRange(0.0, 1.0)
        self.spin_pose_export_min_valid_fraction.setSingleStep(0.05)
        self.spin_pose_export_min_valid_fraction.setDecimals(2)
        self.spin_pose_export_min_valid_fraction.setValue(0.5)
        self.spin_pose_export_min_valid_fraction.setToolTip(
            "Minimum fraction of valid keypoints required for a pose row to be accepted.\n"
            "Rows below this threshold have all confidence values zeroed but are kept\n"
            "in the output with quality flags. Only active when pose extraction is enabled.\n"
            "Range: 0.0\u20131.0. Recommended: 0.3\u20130.6."
        )
        self.lbl_pose_export_min_valid_fraction = QLabel("Min valid keypoint fraction")

        self.spin_pose_export_min_valid_keypoints = QSpinBox()
        self.spin_pose_export_min_valid_keypoints.setRange(1, 50)
        self.spin_pose_export_min_valid_keypoints.setValue(3)
        self.spin_pose_export_min_valid_keypoints.setToolTip(
            "Minimum absolute count of valid keypoints required for a pose row to be accepted.\n"
            "Both this threshold and the fraction threshold must be satisfied."
        )
        self.lbl_pose_export_min_valid_keypoints = QLabel("Min valid keypoints (count)")
        self.pose_validity_row_widget = self._build_field_grid(
            [
                (
                    self.lbl_pose_export_min_valid_fraction,
                    self.spin_pose_export_min_valid_fraction,
                ),
                (
                    self.lbl_pose_export_min_valid_keypoints,
                    self.spin_pose_export_min_valid_keypoints,
                ),
            ],
            columns=2,
        )
        f_pose_quality.addRow(self.pose_validity_row_widget)

        self.spin_relink_min_pose_quality = QDoubleSpinBox()
        self.spin_relink_min_pose_quality.setRange(0.0, 1.0)
        self.spin_relink_min_pose_quality.setSingleStep(0.05)
        self.spin_relink_min_pose_quality.setDecimals(2)
        self.spin_relink_min_pose_quality.setValue(0.6)
        self.spin_relink_min_pose_quality.setToolTip(
            "Minimum pose quality score required at both endpoints of a candidate\n"
            "fragment pair before pose distance contributes to relinking score.\n"
            "Below this threshold, relinking uses motion-only scoring.\n"
            "Higher values (0.6+) are strongly recommended \u2014 motion-only relinking\n"
            "in dense scenes is likely to merge fragments from different animals."
        )
        self.lbl_relink_min_pose_quality = QLabel("Min pose quality for relinking")
        self.relink_quality_row_widget = self._build_field_grid(
            [
                (
                    self.lbl_relink_pose_max_distance,
                    self.spin_relink_pose_max_distance,
                ),
                (
                    self.lbl_relink_min_pose_quality,
                    self.spin_relink_min_pose_quality,
                ),
            ],
            columns=2,
        )
        f_relinking.addRow(self.relink_quality_row_widget)

        self.spin_pose_postproc_max_gap = QSpinBox()
        self.spin_pose_postproc_max_gap.setRange(0, 50)
        self.spin_pose_postproc_max_gap.setValue(5)
        self.spin_pose_postproc_max_gap.setToolTip(
            "Maximum consecutive missing frames to gap-fill via linear interpolation\n"
            "during pose temporal post-processing. Set to 0 to disable gap-filling."
        )
        self.lbl_pose_postproc_max_gap = QLabel("Pose postproc max gap (frames)")

        self.spin_pose_temporal_outlier_zscore = QDoubleSpinBox()
        self.spin_pose_temporal_outlier_zscore.setRange(0.0, 20.0)
        self.spin_pose_temporal_outlier_zscore.setSingleStep(0.5)
        self.spin_pose_temporal_outlier_zscore.setDecimals(1)
        self.spin_pose_temporal_outlier_zscore.setValue(3.0)
        self.spin_pose_temporal_outlier_zscore.setToolTip(
            "Rolling z-score threshold for temporal keypoint outlier suppression.\n"
            "Keypoint positions deviating beyond this threshold from their local\n"
            "rolling mean are zeroed. Set to 0.0 to disable. Recommended: 2.5\u20135.0."
        )
        self.lbl_pose_temporal_outlier_zscore = QLabel("Pose temporal outlier z-score")
        self.pose_temporal_row_widget = self._build_field_grid(
            [
                (
                    self.lbl_pose_postproc_max_gap,
                    self.spin_pose_postproc_max_gap,
                ),
                (
                    self.lbl_pose_temporal_outlier_zscore,
                    self.spin_pose_temporal_outlier_zscore,
                ),
            ],
            columns=2,
        )
        f_pose_quality.addRow(self.pose_temporal_row_widget)

        # Z-score based velocity breaking
        self.spin_max_velocity_zscore = QDoubleSpinBox()
        self.spin_max_velocity_zscore.setRange(0.0, 10.0)
        self.spin_max_velocity_zscore.setSingleStep(0.5)
        self.spin_max_velocity_zscore.setDecimals(1)
        self.spin_max_velocity_zscore.setValue(0.0)  # 0 = disabled
        self.spin_max_velocity_zscore.setToolTip(
            "Z-score threshold for velocity-based trajectory breaking (0 = disabled).\n"
            "Detects sudden, statistically anomalous velocity changes that often\n"
            "indicate identity swaps or tracking errors.\n\n"
            "Safeguards prevent false breaks when animals transition from rest to movement:\n"
            "\u2022 Only triggers on substantial velocities (>2 px/frame)\n"
            "\u2022 Uses regularized statistics to handle low-variability periods\n"
            "\u2022 Filters out stationary noise from baseline calculations\n\n"
            "Recommended: 3.0-5.0 for sensitive detection, 0 to disable."
        )
        self.lbl_max_velocity_zscore = QLabel("Velocity z-score threshold")

        self.spin_velocity_zscore_window = QDoubleSpinBox()
        self.spin_velocity_zscore_window.setRange(0.1, 5.0)
        self.spin_velocity_zscore_window.setSingleStep(0.1)
        self.spin_velocity_zscore_window.setDecimals(2)
        self.spin_velocity_zscore_window.setValue(0.33)
        self.spin_velocity_zscore_window.setToolTip(
            "Time window for z-score velocity calculation (seconds).\n"
            "Converted to frames using the acquisition frame rate.\n"
            "Larger windows = more stable statistics but less responsive.\n"
            "Smaller windows = more sensitive but may be noisy.\n"
            "Recommended: 0.3-0.7 s."
        )
        self.lbl_velocity_zscore_window = QLabel("Z-score window (seconds)")

        self.spin_velocity_zscore_min_vel = QDoubleSpinBox()
        self.spin_velocity_zscore_min_vel.setRange(0.1, 50.0)
        self.spin_velocity_zscore_min_vel.setSingleStep(0.5)
        self.spin_velocity_zscore_min_vel.setDecimals(1)
        self.spin_velocity_zscore_min_vel.setValue(2.0)
        self.spin_velocity_zscore_min_vel.setToolTip(
            "Minimum velocity for z-score breaking (body-sizes/second).\n"
            "Prevents false breaks when animal starts moving from stationary state.\n"
            "Z-score analysis only triggers when velocity exceeds this threshold.\n"
            "Automatically scaled by body size and frame rate.\n"
            "Recommended: 1.0-3.0 body-sizes/s depending on animal locomotion speed."
        )
        self.lbl_velocity_zscore_min_vel = QLabel(
            "Minimum speed for z-score check (body lengths/sec)"
        )
        self.motion_break_threshold_row_widget = self._build_field_grid(
            [
                (self.lbl_max_velocity_break, self.spin_max_velocity_break),
                (self.lbl_max_velocity_zscore, self.spin_max_velocity_zscore),
            ],
            columns=2,
        )
        f_motion_breaks.addRow(self.motion_break_threshold_row_widget)
        self.motion_break_support_row_widget = self._build_field_grid(
            [
                (self.lbl_velocity_zscore_window, self.spin_velocity_zscore_window),
                (
                    self.lbl_velocity_zscore_min_vel,
                    self.spin_velocity_zscore_min_vel,
                ),
            ],
            columns=2,
        )
        f_motion_breaks.addRow(self.motion_break_support_row_widget)

        # Interpolation settings
        self.combo_interpolation_method = QComboBox()
        self.combo_interpolation_method.addItems(["None", "Linear", "Cubic", "Spline"])
        self.combo_interpolation_method.setCurrentText("None")
        self.combo_interpolation_method.setToolTip(
            "Interpolation method for filling gaps in trajectories:\n"
            "\u2022 None: No interpolation (keep NaN values)\n"
            "\u2022 Linear: Simple linear interpolation\n"
            "\u2022 Cubic: Smooth cubic spline interpolation\n"
            "\u2022 Spline: Smoothing spline with automatic smoothing\n"
            "Applied to X, Y positions and heading (circular interpolation)."
        )
        self.lbl_interpolation_method = QLabel(
            "Which interpolation method should be used?"
        )

        self.spin_interpolation_max_gap = QDoubleSpinBox()
        self.spin_interpolation_max_gap.setRange(0.01, 10.0)
        self.spin_interpolation_max_gap.setSingleStep(0.1)
        self.spin_interpolation_max_gap.setDecimals(2)
        self.spin_interpolation_max_gap.setValue(0.33)
        self.spin_interpolation_max_gap.setToolTip(
            "Maximum gap duration to interpolate (seconds).\n"
            "Converted to frames using the acquisition frame rate.\n"
            "Gaps larger than this will remain as NaN.\n"
            "Prevents interpolation across large occlusions.\n"
            "Recommended: 0.15-0.50 s."
        )
        self.lbl_interpolation_max_gap = QLabel("Maximum interpolation gap (seconds)")
        self.interpolation_row_widget = self._build_field_grid(
            [
                (self.lbl_interpolation_method, self.combo_interpolation_method),
                (self.lbl_interpolation_max_gap, self.spin_interpolation_max_gap),
            ],
            columns=2,
        )
        f_gap_filling.addRow(self.interpolation_row_widget)

        self.spin_heading_flip_max_burst = QSpinBox()
        self.spin_heading_flip_max_burst.setRange(1, 50)
        self.spin_heading_flip_max_burst.setValue(5)
        self.spin_heading_flip_max_burst.setToolTip(
            "Maximum length (frames) of an isolated heading-flip burst that\n"
            "post-processing will correct. Contiguous runs of ~180\u00b0 flips\n"
            "shorter than this are assumed to be classifier errors and are\n"
            "reverted. Longer runs are kept as genuine orientation changes.\n"
            "Increase if brief real flips are being suppressed; decrease if\n"
            "extended flip artefacts survive. Recommended: 3\u201310."
        )
        self.lbl_heading_flip_max_burst = QLabel(
            "Max heading-flip burst to correct (frames)"
        )
        # Trajectory Merging Settings (Conservative Strategy)
        self.spin_merge_overlap_multiplier = QDoubleSpinBox()
        self.spin_merge_overlap_multiplier.setRange(0.1, 10.0)
        self.spin_merge_overlap_multiplier.setSingleStep(0.1)
        self.spin_merge_overlap_multiplier.setDecimals(2)
        self.spin_merge_overlap_multiplier.setValue(0.5)
        self.spin_merge_overlap_multiplier.setToolTip(
            "Agreement distance for merging forward/backward trajectories (\u00d7body size).\n"
            "Frames where both trajectories are within this distance are considered 'agreeing'.\n"
            "Disagreeing frames cause trajectory splits for conservative identity handling.\n"
            "Recommended: 0.3-0.7\u00d7 body size."
        )
        self.lbl_merge_overlap_multiplier = QLabel(
            "Merge agreement distance (body lengths)"
        )
        # Heading-flip burst row — hidden when post-hoc global consistency is active.
        self.heading_flip_burst_row_widget = self._build_field_grid(
            [(self.lbl_heading_flip_max_burst, self.spin_heading_flip_max_burst)],
            columns=1,
        )
        f_interpolation_merge.addRow(self.heading_flip_burst_row_widget)
        # Post-hoc note shown in place of the burst row.
        # Swapped in where the burst row was, so it has to read as a sentence:
        # a bare "?" in that slot looks like a control, not an explanation.
        self.lbl_heading_flip_posthoc_note = QLabel(
            "Global heading consistency (minimum-flips DP) is applied per track — "
            "the burst-flip threshold is not used."
        )
        self.lbl_heading_flip_posthoc_note.setWordWrap(True)
        self.lbl_heading_flip_posthoc_note.setStyleSheet(
            "color: #b8b8b8; font-size: 11px;"
        )
        self.lbl_heading_flip_posthoc_note.setVisible(False)
        f_interpolation_merge.addRow(self.lbl_heading_flip_posthoc_note)
        self.spin_min_overlap_frames = QSpinBox()
        self.spin_min_overlap_frames.setRange(1, 100)
        self.spin_min_overlap_frames.setValue(5)
        self.spin_min_overlap_frames.setToolTip(
            "Minimum agreeing frames required to consider trajectories as merge candidates.\n"
            "Forward/backward trajectory pairs need at least this many frames within\n"
            "the agreement distance to be merged. Higher = more conservative.\n"
            "Recommended: 5-15 frames."
        )
        self.lbl_min_overlap_frames = QLabel("Minimum overlap frames")
        self.merge_threshold_row_widget = self._build_field_grid(
            [
                (
                    self.lbl_merge_overlap_multiplier,
                    self.spin_merge_overlap_multiplier,
                ),
                (self.lbl_min_overlap_frames, self.spin_min_overlap_frames),
            ],
            columns=2,
        )
        f_interpolation_merge.addRow(self.merge_threshold_row_widget)

        # ── Fragment stitching (motion-aware, single-option matcher) ──────────
        # The explanation that used to sit here as a bare "?" now lives in the
        # group's title help, which is the one help affordance for this group.
        self.lbl_stitch_header = QLabel("Fragment stitching")
        self.lbl_stitch_header.setStyleSheet("font-weight: bold; margin-top: 6px;")
        f_interpolation_merge.addRow(self.lbl_stitch_header)

        self.spin_stitch_max_gap_seconds = QDoubleSpinBox()
        self.spin_stitch_max_gap_seconds.setRange(0.0, 2.0)
        self.spin_stitch_max_gap_seconds.setSingleStep(0.05)
        self.spin_stitch_max_gap_seconds.setDecimals(3)
        self.spin_stitch_max_gap_seconds.setValue(0.1)
        self.spin_stitch_max_gap_seconds.setToolTip(
            "Maximum gap between fragment end and successor start (seconds).\n"
            "Converted to frames using the acquisition frame rate so the same\n"
            "value works at different fps. Larger gaps allow longer occlusions\n"
            "to be bridged but increase the chance of mis-stitching across\n"
            "real identity swaps. Recommended: 0.05–0.20 s (≈ 1–6 frames at\n"
            "30 fps). Set to 0 to disable stitching."
        )
        self.lbl_stitch_max_gap_seconds = QLabel("Max stitch gap (seconds)")

        self.spin_stitch_density_tighten_factor = QDoubleSpinBox()
        self.spin_stitch_density_tighten_factor.setRange(0.05, 1.0)
        self.spin_stitch_density_tighten_factor.setSingleStep(0.05)
        self.spin_stitch_density_tighten_factor.setDecimals(2)
        self.spin_stitch_density_tighten_factor.setValue(0.5)
        self.spin_stitch_density_tighten_factor.setToolTip(
            "Density tightening factor.\n"
            "When two or more other fragments are present near the gap\n"
            "midpoint, the spatial gate is multiplied by this factor before\n"
            "deciding the stitch. Lower = stricter in clusters (where false\n"
            "merges are most likely); 1.0 disables the density check.\n"
            "Recommended: 0.4–0.6 in dense scenes; up to 0.8 if your tracker\n"
            "rarely produces nearby fragments."
        )
        self.lbl_stitch_density_tighten_factor = QLabel(
            "Density tightening factor (clusters)"
        )

        self.spin_stitch_single_option_margin = QDoubleSpinBox()
        self.spin_stitch_single_option_margin.setRange(0.05, 1.0)
        self.spin_stitch_single_option_margin.setSingleStep(0.05)
        self.spin_stitch_single_option_margin.setDecimals(2)
        self.spin_stitch_single_option_margin.setValue(0.5)
        self.spin_stitch_single_option_margin.setToolTip(
            "Single-option margin for fragment stitching.\n"
            "A stitch is accepted only if the best candidate's score is at most\n"
            "(margin × runner-up score). Lower = stricter (more conservative);\n"
            "1.0 effectively disables the margin test.\n"
            '0.5 means "the best must be at least 2× better than the next best."\n'
            "Recommended: 0.4–0.6 for crowded scenes; 0.6–0.8 for sparse.\n"
            "False merges are far costlier than missed merges, so err strict."
        )
        self.lbl_stitch_single_option_margin = QLabel(
            "Single-option margin (best vs. runner-up)"
        )

        self.spin_stitch_heading_gate_deg = QDoubleSpinBox()
        self.spin_stitch_heading_gate_deg.setRange(0.0, 180.0)
        self.spin_stitch_heading_gate_deg.setSingleStep(5.0)
        self.spin_stitch_heading_gate_deg.setDecimals(1)
        self.spin_stitch_heading_gate_deg.setValue(60.0)
        self.spin_stitch_heading_gate_deg.setToolTip(
            "Maximum heading mismatch (degrees) allowed when stitching two\n"
            "fragments. Only enforced when both endpoints are moving above the\n"
            "minimum motion speed (still animals skip the gate). Tune to the\n"
            "species' turning behaviour: 45–60° for ants, 75–90° for\n"
            "fast-pivoting animals. Set to 180° to disable the heading gate."
        )
        self.lbl_stitch_heading_gate_deg = QLabel("Heading gate (deg)")

        self.stitch_params_row_widget = self._build_field_grid(
            [
                (self.lbl_stitch_max_gap_seconds, self.spin_stitch_max_gap_seconds),
                (
                    self.lbl_stitch_density_tighten_factor,
                    self.spin_stitch_density_tighten_factor,
                ),
                (
                    self.lbl_stitch_single_option_margin,
                    self.spin_stitch_single_option_margin,
                ),
                (self.lbl_stitch_heading_gate_deg, self.spin_stitch_heading_gate_deg),
            ],
            columns=2,
        )
        f_interpolation_merge.addRow(self.stitch_params_row_widget)

        # --- Identity Post-Processing ---
        self.g_identity_postprocess = QGroupBox("Identity Post-Processing")
        self._main_window._set_compact_section_widget(self.g_identity_postprocess)
        vl_identity_postprocess = QVBoxLayout(self.g_identity_postprocess)
        vl_identity_postprocess.addWidget(
            self._main_window._create_help_label(
                "All identity-driven decisions that run after tracking, independent "
                "of the realtime tracking-time identity setting. Two independent "
                "stages: (1) trajectory-structure edits during forward/backward "
                "merge — splits and stitch vetos triggered by committed-label "
                "conflicts, and (2) final label refinement — reading the "
                "inference-time identity evidence cache directly, with optional "
                "forward-backward smoothing, optional PELT changepoint splitting, "
                "and iterative greedy relabeling. This entire section runs "
                "regardless of whether 'Use identity to influence tracking' "
                "(Tracking panel) is on or off."
            )
        )

        # ── Stage 1: identity-driven trajectory structure ───────────────────
        _hdr_struct = QLabel("Trajectory structure (during forward/backward merge)")
        _hdr_struct.setStyleSheet("font-weight: bold; margin-top: 4px;")
        vl_identity_postprocess.addWidget(_hdr_struct)

        self.chk_identity_gates_trajectory_structure = QCheckBox(
            "Let identity drive splits and block stitches"
        )
        self.chk_identity_gates_trajectory_structure.setChecked(True)
        self.chk_identity_gates_trajectory_structure.setToolTip(
            "Master switch for whether committed identity labels may change\n"
            "trajectory structure during post-processing.  When checked:\n"
            "• forward/backward passes that commit conflicting labels for\n"
            "  the same physical animal split the trajectory (governed by\n"
            "  Identity split min run);\n"
            "• two consecutive fragments at the same spatial location are\n"
            "  blocked from stitching when their committed labels differ.\n"
            "Uncheck to make post-processing decide structure on geometry\n"
            "alone — labels still flow through to the output, they just\n"
            "no longer cause splits or veto stitches.  Useful when running\n"
            "with low/zero tracking-time identity weight."
        )
        vl_identity_postprocess.addWidget(self.chk_identity_gates_trajectory_structure)

        self.spin_identity_disagree_min_run = QSpinBox()
        self.spin_identity_disagree_min_run.setRange(0, 100)
        self.spin_identity_disagree_min_run.setValue(5)
        self.spin_identity_disagree_min_run.setToolTip(
            "Minimum consecutive frames of committed identity disagreement required\n"
            "to split a spatially-agreeing forward/backward trajectory pair.\n"
            "Forward and backward must both have committed (stable) identity labels\n"
            "that conflict for at least this many consecutive frames before a split\n"
            "is triggered. Set to 0 to split on every single disagreeing frame\n"
            "(more aggressive). Higher values suppress noise from brief identity\n"
            "uncertainty at segment boundaries. Recommended: 3-10 frames."
        )
        self.lbl_identity_disagree_min_run = QLabel("Identity split min run (frames)")
        self.identity_disagree_row_widget = self._build_field_grid(
            [(self.lbl_identity_disagree_min_run, self.spin_identity_disagree_min_run)],
            columns=1,
        )
        vl_identity_postprocess.addWidget(self.identity_disagree_row_widget)
        self.chk_identity_gates_trajectory_structure.toggled.connect(
            self.identity_disagree_row_widget.setEnabled
        )
        self.identity_disagree_row_widget.setEnabled(
            self.chk_identity_gates_trajectory_structure.isChecked()
        )

        # ── Stage 2: label refinement ───────────────────────────────────────
        _hdr_refine = QLabel("Label refinement (after merge)")
        _hdr_refine.setStyleSheet("font-weight: bold; margin-top: 12px;")
        vl_identity_postprocess.addWidget(_hdr_refine)

        self.cmb_identity_postprocess_mode = QComboBox()
        self.cmb_identity_postprocess_mode.addItems(["None", "Fragment Solver"])
        self.cmb_identity_postprocess_mode.setCurrentText("Fragment Solver")
        self.cmb_identity_postprocess_mode.setToolTip(
            "None: skip identity post-processing entirely.\n"
            "Fragment Solver: reads the inference-time identity evidence cache and\n"
            "the final trajectories directly and assigns identities from them —\n"
            "optional forward-backward smoothing, optional PELT changepoint\n"
            "splitting, and iterative label refinement. Runs independently of the\n"
            "Tracking panel's 'Use identity to influence tracking' setting; it\n"
            "still produces identity labels when that setting is off."
        )
        self.cmb_identity_postprocess_mode.currentTextChanged.connect(
            self._on_identity_postprocess_mode_changed
        )
        vl_identity_postprocess.addWidget(self.cmb_identity_postprocess_mode)

        self.fragment_solver_content = QWidget()
        fs_layout = QFormLayout(self.fragment_solver_content)
        fs_layout.setContentsMargins(0, 4, 0, 0)
        fs_layout.setSpacing(4)

        # ── Forward-backward smoothing ───────────────────────────────────────
        self.chk_enable_identity_smoothing = QCheckBox(
            "Smooth identity evidence (forward-backward)"
        )
        self.chk_enable_identity_smoothing.setChecked(True)
        self.chk_enable_identity_smoothing.setToolTip(
            "When checked (default), the cached per-frame identity evidence is\n"
            "forward-backward smoothed before changepoint detection and label\n"
            "assignment — a confident late burst of evidence corrects ambiguous\n"
            "early frames, and vice versa. When unchecked, the raw per-frame\n"
            "evidence is used directly, with no smoothing pass."
        )
        fs_layout.addRow(self.chk_enable_identity_smoothing)

        # ── PELT changepoint splitting (subgroup) ───────────────────────────
        self.chk_enable_pelt_splitting = QCheckBox(
            "Split trajectories at identity changepoints (PELT)"
        )
        self.chk_enable_pelt_splitting.setChecked(False)
        self.chk_enable_pelt_splitting.setToolTip(
            "When checked, PELT changepoint detection physically splits each trajectory\n"
            "at detected identity-swap points, assigning new TrajectoryIDs to each segment.\n"
            "Disable this (default) when you have not observed identity swaps — enabling it\n"
            "on clean data may cause over-fragmentation."
        )
        fs_layout.addRow(self.chk_enable_pelt_splitting)

        self.pelt_controls_widget = QWidget()
        pelt_controls_layout = QFormLayout(self.pelt_controls_widget)
        pelt_controls_layout.setContentsMargins(16, 0, 0, 0)
        pelt_controls_layout.setSpacing(4)

        self.spin_changepoint_penalty = QDoubleSpinBox()
        self.spin_changepoint_penalty.setRange(0.5, 50.0)
        self.spin_changepoint_penalty.setSingleStep(0.5)
        self.spin_changepoint_penalty.setDecimals(1)
        self.spin_changepoint_penalty.setValue(3.0)
        self.spin_changepoint_penalty.setToolTip(
            "PELT penalty — controls how aggressively trajectories are fragmented.\n"
            "Higher → fewer, longer fragments. Lower → more, shorter fragments.\n"
            "Recommended: 2.0–5.0."
        )
        self.lbl_changepoint_penalty = QLabel("Changepoint penalty")

        self.spin_min_fragment_frames = QSpinBox()
        self.spin_min_fragment_frames.setRange(1, 200)
        self.spin_min_fragment_frames.setValue(5)
        self.spin_min_fragment_frames.setToolTip(
            "Minimum number of frames required on each side of a changepoint.\n"
            "Prevents over-fragmentation of short noisy segments.\n"
            "Recommended: 3–10."
        )
        self.lbl_min_fragment_frames = QLabel("Min fragment frames")

        self.cmb_pelt_model = QComboBox()
        self.cmb_pelt_model.addItems(["rbf", "l1", "l2"])
        self.cmb_pelt_model.setCurrentText("rbf")
        self.cmb_pelt_model.setToolTip(
            "PELT signal model for changepoint detection:\n"
            "• rbf — nonparametric kernel; robust to non-Gaussian evidence (default).\n"
            "• l1 — median-based; outlier-resistant, no z-scoring applied.\n"
            "• l2 — mean-based; fastest, assumes Gaussian evidence."
        )
        self.lbl_pelt_model = QLabel("PELT model")

        self.pelt_param_grid = self._build_field_grid(
            [
                (self.lbl_changepoint_penalty, self.spin_changepoint_penalty),
                (self.lbl_min_fragment_frames, self.spin_min_fragment_frames),
                (self.lbl_pelt_model, self.cmb_pelt_model),
            ],
            columns=3,
        )
        pelt_controls_layout.addRow(self.pelt_param_grid)

        self.pelt_controls_widget.setEnabled(False)
        fs_layout.addRow(self.pelt_controls_widget)
        self.chk_enable_pelt_splitting.toggled.connect(
            self.pelt_controls_widget.setEnabled
        )

        # ── Iterative label refinement (subgroup) ───────────────────────────
        self.chk_enable_fragment_scoring = QCheckBox("Apply iterative label refinement")
        self.chk_enable_fragment_scoring.setChecked(True)
        self.chk_enable_fragment_scoring.setToolTip(
            "When checked, the iterative solver re-evaluates each fragment's\n"
            "label against the schedule formed by the others, committing a\n"
            "relabel only when it strictly improves the global evidence × spatial\n"
            "× length objective. Uncheck to run PELT changepoint detection only\n"
            "(log changepoints without modifying any labels)."
        )
        # The evidence-weight explanation used to sit below as its own help
        # icon, orphaned in the middle of a form. It belongs to the toggle
        # that gates these controls.
        self.chk_enable_fragment_scoring.setToolTip(
            (self.chk_enable_fragment_scoring.toolTip() or "").rstrip()
            + "\n\nEvidence weights — CNN, AprilTag, and the online prior set the\n"
            "fragment unary evidence used by the iterative solver. Spatial\n"
            "continuity is applied separately as a velocity-based gate."
        )
        fs_layout.addRow(self.chk_enable_fragment_scoring)

        self.refinement_controls_widget = QWidget()
        refinement_layout = QFormLayout(self.refinement_controls_widget)
        refinement_layout.setContentsMargins(16, 0, 0, 0)
        refinement_layout.setSpacing(4)

        self.spin_fragment_cnn_weight = QDoubleSpinBox()
        self.spin_fragment_cnn_weight.setRange(0.0, 2.0)
        self.spin_fragment_cnn_weight.setSingleStep(0.05)
        self.spin_fragment_cnn_weight.setDecimals(2)
        self.spin_fragment_cnn_weight.setValue(0.40)
        self.spin_fragment_cnn_weight.setToolTip(
            "Relative weight for CNN classifier log-evidence.\n"
            "Combined with AprilTag evidence and the online prior before scoring.\n"
            "Set to 0 to ignore CNN probabilities entirely."
        )
        self.lbl_fragment_cnn_weight = QLabel("CNN classifier")

        self.spin_fragment_tag_weight = QDoubleSpinBox()
        self.spin_fragment_tag_weight.setRange(0.0, 2.0)
        self.spin_fragment_tag_weight.setSingleStep(0.05)
        self.spin_fragment_tag_weight.setDecimals(2)
        self.spin_fragment_tag_weight.setValue(0.15)
        self.spin_fragment_tag_weight.setToolTip(
            "Relative weight for AprilTag-derived label evidence across the fragment.\n"
            "Combined with CNN evidence and the online prior before scoring.\n"
            "Leave at 0 if AprilTag detection is not enabled."
        )
        self.lbl_fragment_tag_weight = QLabel("AprilTag evidence")

        self.spin_online_prior_weight = QDoubleSpinBox()
        self.spin_online_prior_weight.setRange(0.0, 2.0)
        self.spin_online_prior_weight.setSingleStep(0.05)
        self.spin_online_prior_weight.setDecimals(2)
        self.spin_online_prior_weight.setValue(0.25)
        self.spin_online_prior_weight.setToolTip(
            "Relative weight for the online decoder's label as a soft prior.\n"
            "Scaled by each fragment's IdentityFinalConfidence and combined with\n"
            "CNN and AprilTag evidence before scoring. This runs even when realtime\n"
            "identity influence on tracking is off, since the prior is read from the\n"
            "identity evidence cache and final trajectories, not from live assignment.\n"
            "Higher → harder to override confident evidence-derived assignments."
        )
        self.lbl_online_prior_weight = QLabel("Online label prior")

        self.spin_fragment_length_weight = QDoubleSpinBox()
        self.spin_fragment_length_weight.setRange(0.0, 2.0)
        self.spin_fragment_length_weight.setSingleStep(0.05)
        self.spin_fragment_length_weight.setDecimals(2)
        self.spin_fragment_length_weight.setValue(0.60)
        self.spin_fragment_length_weight.setToolTip(
            "Multiplicative length discount [0–1]: discounts short fragments'\n"
            "total evidence relative to the longest fragment in the pool.\n"
            "Longer fragments win out over short ones when competing for the same\n"
            "identity. Set to 0 to treat all durations equally.\n"
            "Recommended: 0.50–0.80."
        )
        self.lbl_fragment_length_weight = QLabel("Fragment length bonus")

        self.evidence_weight_grid = self._build_field_grid(
            [
                (self.lbl_fragment_cnn_weight, self.spin_fragment_cnn_weight),
                (self.lbl_fragment_tag_weight, self.spin_fragment_tag_weight),
                (self.lbl_online_prior_weight, self.spin_online_prior_weight),
                (self.lbl_fragment_length_weight, self.spin_fragment_length_weight),
            ],
            columns=2,
        )
        refinement_layout.addRow(self.evidence_weight_grid)

        self.spin_assignment_margin_threshold = QDoubleSpinBox()
        self.spin_assignment_margin_threshold.setRange(0.0, 1.0)
        self.spin_assignment_margin_threshold.setSingleStep(0.05)
        self.spin_assignment_margin_threshold.setDecimals(2)
        self.spin_assignment_margin_threshold.setValue(0.10)
        self.spin_assignment_margin_threshold.setToolTip(
            "Monotone gate epsilon: minimum global-objective improvement required\n"
            "to commit a fragment relabel during iterative refinement. Higher →\n"
            "fewer flips, more conservative; lower → more flips, more aggressive.\n"
            "Recommended: 0.05–0.20."
        )
        self.lbl_assignment_margin_threshold = QLabel("Relabel acceptance threshold")

        self.spin_max_bridge_gap_frames = QSpinBox()
        self.spin_max_bridge_gap_frames.setRange(1, 100000)
        self.spin_max_bridge_gap_frames.setValue(30)
        self.spin_max_bridge_gap_frames.setToolTip(
            "Cap on the temporal gap (in frames) used when checking the implied\n"
            "velocity between two same-identity fragments.  Without a cap, an\n"
            "arbitrarily long pause excuses an arbitrarily large spatial jump\n"
            "(dist / gap shrinks with gap), so the same identity could be\n"
            "assigned to two trajectories at far-apart positions.  Beyond this\n"
            "window we have no evidence of the animal's path; the bridge must\n"
            "remain plausible as if the gap were no longer than this many\n"
            "frames.  Lower → tighter spatial gating; higher → more permissive.\n"
            "Recommended: 30–120 (≈1–4 seconds at 30 fps)."
        )
        self.lbl_max_bridge_gap_frames = QLabel("Max bridge gap (frames)")

        self.spin_fragment_spatial_veto_threshold = QDoubleSpinBox()
        self.spin_fragment_spatial_veto_threshold.setRange(0.0, 1.0)
        self.spin_fragment_spatial_veto_threshold.setSingleStep(0.01)
        self.spin_fragment_spatial_veto_threshold.setDecimals(3)
        self.spin_fragment_spatial_veto_threshold.setValue(0.05)
        self.spin_fragment_spatial_veto_threshold.setToolTip(
            "Minimum spatial-continuity score required when same-identity\n"
            "neighbors exist: fragments scoring below this are marked\n"
            "ineligible for that identity.  Higher → stricter geometry\n"
            "filtering, more fragments fall through to other labels or\n"
            "Unknown; lower → more permissive.\n"
            "Recommended: 0.02–0.10."
        )
        self.lbl_fragment_spatial_veto_threshold = QLabel("Spatial veto threshold")

        self.spin_fragment_min_support = QDoubleSpinBox()
        self.spin_fragment_min_support.setRange(0.0, 1.0)
        self.spin_fragment_min_support.setSingleStep(0.05)
        self.spin_fragment_min_support.setDecimals(2)
        self.spin_fragment_min_support.setValue(0.5)
        self.spin_fragment_min_support.setToolTip(
            "Relative support floor: a label is a candidate for a fragment\n"
            "only if its normalised support (the convex blend of CNN,\n"
            "AprilTag, and online-prior evidence, renormalised over the\n"
            "known labels -- NOT an absolute posterior; see\n"
            "fragment_min_absolute_posterior) is at least this. Higher →\n"
            "stricter, more fragments fall through to Unknown; lower → more\n"
            "permissive.\n"
            "Recommended: 0.3–0.7."
        )
        self.lbl_fragment_min_support = QLabel("Minimum support")

        self.refinement_gate_grid = self._build_field_grid(
            [
                (
                    self.lbl_assignment_margin_threshold,
                    self.spin_assignment_margin_threshold,
                ),
                (self.lbl_max_bridge_gap_frames, self.spin_max_bridge_gap_frames),
                (
                    self.lbl_fragment_spatial_veto_threshold,
                    self.spin_fragment_spatial_veto_threshold,
                ),
                (
                    self.lbl_fragment_min_support,
                    self.spin_fragment_min_support,
                ),
            ],
            columns=3,
        )
        refinement_layout.addRow(self.refinement_gate_grid)

        fs_layout.addRow(self.refinement_controls_widget)
        self.chk_enable_fragment_scoring.toggled.connect(
            self.refinement_controls_widget.setEnabled
        )
        self.refinement_controls_widget.setEnabled(
            self.chk_enable_fragment_scoring.isChecked()
        )

        self._build_evidence_trust_controls(fs_layout)
        self._build_identity_motion_controls(fs_layout)

        self.fragment_solver_content.setVisible(True)
        vl_identity_postprocess.addWidget(self.fragment_solver_content)

        cleaning_sections_layout.addWidget(self.g_cleaning_filters)
        cleaning_sections_layout.addWidget(self.g_gap_filling)

        # Everything below is a tuning knob, not a decision most users make.
        # One collapsible for the lot; the nested groups keep their own help
        # text, which attaches to their titles.
        self.clean_advanced = CollapsibleGroupBox("Advanced options")
        self.clean_advanced.setHelpToolTip(
            "Defaults suit most videos. These control how tracks are split at "
            "implausible motion, how fragments are reconnected, how "
            "forward/backward passes are merged, and -- when identity "
            "classification is on -- how identity refines the result."
        )
        self.clean_advanced.addWidget(self.g_motion_breaks)
        self.clean_advanced.addWidget(self.g_relinking)
        self.clean_advanced.addWidget(self.g_pose_quality)
        self.clean_advanced.addWidget(self.g_interpolation_merge)
        self.clean_advanced.addWidget(self.g_identity_postprocess)
        cleaning_sections_layout.addWidget(self.clean_advanced)
        vl_pp.addWidget(self.cleaning_sections_widget)
        vbox.addWidget(g_pp)

        # Video Export (from post-processed trajectories)
        g_video = QGroupBox("What export video should be created?")
        self._main_window._set_compact_section_widget(g_video)
        vl_video = QVBoxLayout(g_video)
        vl_video.addWidget(
            self._main_window._create_help_label(
                "Generate annotated video from final post-processed trajectories. "
                "Video is created AFTER merging and interpolation, showing clean tracks with stable IDs. "
                "This is recommended over real-time video output during tracking.\n\n"
                "Pose overlay options appear here only when Pose Extraction is enabled "
                "in Analyze Individuals."
            )
        )

        self.check_video_output = QCheckBox("Export trajectory video")
        self.check_video_output.setChecked(False)
        self.check_video_output.toggled.connect(self._on_video_output_toggled)
        self.check_video_output.setToolTip(
            "Generate annotated video showing post-processed trajectories.\n"
            "Video is created from merged/interpolated tracks, not raw tracking.\n"
            "Shows clean, stable trajectories with final IDs.\n"
            "Recommended for publication and visualization."
        )
        vl_video.addWidget(self.check_video_output)

        self.video_export_content = QWidget()
        video_export_content_layout = QVBoxLayout(self.video_export_content)
        video_export_content_layout.setContentsMargins(0, 0, 0, 0)
        video_export_content_layout.setSpacing(8)

        self.g_video_destination, f_video_destination = self._create_subsection_form(
            "Output Destination",
            "Choose where the post-processed annotated video should be written.",
        )

        self.g_video_track_overlay, f_video_track_overlay = (
            self._create_subsection_form(
                "Track Overlay",
                "Control the visual style of track labels, markers, arrows, and trails in the exported video.",
            )
        )

        self.g_video_pose_overlay, f_video_pose_overlay = self._create_subsection_form(
            "Pose Overlay",
            "Optional pose overlay controls for keypoints and skeleton rendering in the exported video.",
        )

        self.btn_video_out = QPushButton("Select Video Output...")
        self.btn_video_out.clicked.connect(self.select_video_output)
        self.btn_video_out.setEnabled(False)
        self.video_out_line = QLineEdit()
        self.video_out_line.setPlaceholderText("Path for annotated video output")
        self.video_out_line.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.video_out_line.setEnabled(False)
        self.lbl_video_path = QLabel("Annotated video file")
        self.video_destination_row_widget = QWidget()
        video_destination_row_layout = QHBoxLayout(self.video_destination_row_widget)
        video_destination_row_layout.setContentsMargins(0, 0, 0, 0)
        video_destination_row_layout.setSpacing(6)
        video_destination_row_layout.addWidget(self.video_out_line, 1)
        video_destination_row_layout.addWidget(self.btn_video_out, 0)
        f_video_destination.addRow(
            self.lbl_video_path, self.video_destination_row_widget
        )
        self.spin_video_output_scale = QDoubleSpinBox()
        self.spin_video_output_scale.setRange(
            MIN_VIDEO_OUTPUT_SCALE, MAX_VIDEO_OUTPUT_SCALE
        )
        self.spin_video_output_scale.setSingleStep(0.05)
        self.spin_video_output_scale.setDecimals(2)
        self.spin_video_output_scale.setValue(DEFAULT_VIDEO_OUTPUT_SCALE)
        self.spin_video_output_scale.setToolTip(
            "Resolution of the annotated video relative to the source video.\n"
            "0.5 = half width and height (a quarter of the pixels): much faster\n"
            "to render. 1.0 = full source resolution.\n"
            "Markers, arrows, text and trails scale with it."
        )
        f_video_destination.addRow("Output scale", self.spin_video_output_scale)

        self.check_show_labels = QCheckBox("Show Track IDs")
        self.check_show_labels.setChecked(True)
        self.check_show_labels.setToolTip(
            "Display trajectory ID labels next to each tracked animal."
        )

        self.check_show_orientation = QCheckBox("Show Orientation Arrows")
        self.check_show_orientation.setChecked(True)
        self.check_show_orientation.setToolTip(
            "Display arrows indicating heading direction."
        )

        self.check_show_trails = QCheckBox("Show Trajectory Trails")
        self.check_show_trails.setChecked(False)
        self.check_show_trails.setToolTip(
            "Display past trajectory path as a fading trail."
        )
        self.video_track_toggles_widget = self._build_checkbox_grid(
            [
                self.check_show_labels,
                self.check_show_orientation,
                self.check_show_trails,
            ],
            columns=2,
        )
        f_video_track_overlay.addRow(self.video_track_toggles_widget)

        self.spin_trail_duration = QDoubleSpinBox()
        self.spin_trail_duration.setRange(-1, 86400)
        self.spin_trail_duration.setSingleStep(1)
        self.spin_trail_duration.setDecimals(1)
        self.spin_trail_duration.setValue(1.0)
        self.spin_trail_duration.setToolTip(
            "Duration of trail history in seconds (0.1-10.0).\n"
            "Longer trails show more movement history.\n"
            "Automatically converted to frames using video FPS."
        )
        self.lbl_trail_duration = QLabel("Trail duration (seconds)")

        self.spin_marker_size = QDoubleSpinBox()
        self.spin_marker_size.setRange(0.1, 300.0)
        self.spin_marker_size.setSingleStep(0.1)
        self.spin_marker_size.setDecimals(1)
        self.spin_marker_size.setValue(0.3)
        self.spin_marker_size.setToolTip(
            "Size of position marker (0.1-5.0 \u00d7 body size).\n"
            "Scaled by reference body size for consistency."
        )
        self.lbl_marker_size = QLabel("Marker size (body lengths)")
        self.video_track_scale_row_widget = self._build_field_grid(
            [
                (self.lbl_trail_duration, self.spin_trail_duration),
                (self.lbl_marker_size, self.spin_marker_size),
            ],
            columns=2,
        )
        f_video_track_overlay.addRow(self.video_track_scale_row_widget)

        self.spin_text_scale = QDoubleSpinBox()
        self.spin_text_scale.setRange(0.3, 3.0)
        self.spin_text_scale.setSingleStep(0.1)
        self.spin_text_scale.setDecimals(1)
        self.spin_text_scale.setValue(0.5)
        self.spin_text_scale.setToolTip(
            "Scale factor for ID labels (0.3-3.0).\n" "Larger values = bigger text."
        )
        self.lbl_text_scale = QLabel("Text scale")

        self.spin_arrow_length = QDoubleSpinBox()
        self.spin_arrow_length.setRange(0.5, 10.0)
        self.spin_arrow_length.setSingleStep(0.5)
        self.spin_arrow_length.setDecimals(1)
        self.spin_arrow_length.setValue(0.7)
        self.spin_arrow_length.setToolTip(
            "Length of orientation arrow (0.5-10.0 \u00d7 body size).\n"
            "Scaled by reference body size."
        )
        self.lbl_arrow_length = QLabel("Arrow length (body lengths)")
        self.video_track_label_row_widget = self._build_field_grid(
            [
                (self.lbl_text_scale, self.spin_text_scale),
                (self.lbl_arrow_length, self.spin_arrow_length),
            ],
            columns=2,
        )
        f_video_track_overlay.addRow(self.video_track_label_row_widget)

        self.check_video_show_pose = QCheckBox("Show Pose Keypoints/Skeleton")
        self.check_video_show_pose.setChecked(
            bool(self._main_window.advanced_config.get("video_show_pose", True))
        )
        self.check_video_show_pose.setToolTip(
            "Overlay pose keypoints/skeleton in exported video.\n"
            "Requires pose inference to be enabled in Analyze Individuals."
        )
        self.check_video_show_pose.toggled.connect(
            self._main_window._sync_video_pose_overlay_controls
        )
        f_video_pose_overlay.addRow("", self.check_video_show_pose)

        self.combo_video_pose_color_mode = QComboBox()
        self.combo_video_pose_color_mode.addItems(["Track Color", "Fixed Color"])
        color_mode = str(
            self._main_window.advanced_config.get("video_pose_color_mode", "track")
        ).strip()
        self.combo_video_pose_color_mode.setCurrentIndex(
            0 if color_mode == "track" else 1
        )
        self.combo_video_pose_color_mode.setToolTip(
            "Pose color source for video overlay."
        )
        self.combo_video_pose_color_mode.currentIndexChanged.connect(
            self._main_window._sync_video_pose_overlay_controls
        )
        self.lbl_video_pose_color_mode = QLabel("Pose color mode")
        f_video_pose_overlay.addRow(
            self.lbl_video_pose_color_mode, self.combo_video_pose_color_mode
        )

        pose_color_row = QHBoxLayout()
        self.btn_video_pose_color = QPushButton()
        self.btn_video_pose_color.setMaximumWidth(60)
        self.btn_video_pose_color.setMinimumHeight(28)
        self.btn_video_pose_color.clicked.connect(self._select_video_pose_color)
        self.lbl_video_pose_color = QLabel("")
        pose_color_row.addWidget(self.btn_video_pose_color)
        pose_color_row.addWidget(self.lbl_video_pose_color)
        pose_color_cfg = self._main_window.advanced_config.get(
            "video_pose_color", [255, 255, 255]
        )
        if isinstance(pose_color_cfg, (list, tuple)) and len(pose_color_cfg) == 3:
            self._video_pose_color = tuple(
                int(max(0, min(255, float(v)))) for v in pose_color_cfg
            )
        else:
            self._video_pose_color = (255, 255, 255)
        # Update button appearance inline (panel not yet assigned on main_window at this point)
        b, g, r = self._video_pose_color
        self.btn_video_pose_color.setStyleSheet(
            f"background-color: rgb({r}, {g}, {b}); "
            f"border: 1px solid #333; border-radius: 2px;"
        )
        self.lbl_video_pose_color.setText(f"{self._video_pose_color}")
        self.lbl_video_pose_color_label = QLabel("Fixed pose color (BGR)")
        f_video_pose_overlay.addRow(self.lbl_video_pose_color_label, pose_color_row)

        self.spin_video_pose_point_radius = QSpinBox()
        self.spin_video_pose_point_radius.setRange(1, 20)
        self.spin_video_pose_point_radius.setValue(
            int(self._main_window.advanced_config.get("video_pose_point_radius", 3))
        )
        self.spin_video_pose_point_radius.setToolTip(
            "Radius of rendered pose keypoints in pixels."
        )
        self.lbl_video_pose_point_radius = QLabel("Pose keypoint radius (px)")
        f_video_pose_overlay.addRow(
            self.lbl_video_pose_point_radius, self.spin_video_pose_point_radius
        )

        self.spin_video_pose_point_thickness = QSpinBox()
        self.spin_video_pose_point_thickness.setRange(-1, 10)
        self.spin_video_pose_point_thickness.setValue(
            int(self._main_window.advanced_config.get("video_pose_point_thickness", -1))
        )
        self.spin_video_pose_point_thickness.setToolTip(
            "Keypoint circle thickness (-1 fills circles)."
        )
        self.lbl_video_pose_point_thickness = QLabel("Pose keypoint thickness")
        f_video_pose_overlay.addRow(
            self.lbl_video_pose_point_thickness, self.spin_video_pose_point_thickness
        )

        self.spin_video_pose_line_thickness = QSpinBox()
        self.spin_video_pose_line_thickness.setRange(1, 12)
        self.spin_video_pose_line_thickness.setValue(
            int(self._main_window.advanced_config.get("video_pose_line_thickness", 2))
        )
        self.spin_video_pose_line_thickness.setToolTip(
            "Skeleton edge line thickness in pixels."
        )
        self.lbl_video_pose_line_thickness = QLabel("Pose skeleton thickness (px)")
        f_video_pose_overlay.addRow(
            self.lbl_video_pose_line_thickness, self.spin_video_pose_line_thickness
        )

        self.lbl_video_pose_disabled_hint = QLabel(
            "Enable Pose Extraction in Analyze Individuals to edit pose overlay settings."
        )
        self.lbl_video_pose_disabled_hint.setWordWrap(True)
        self.lbl_video_pose_disabled_hint.setStyleSheet(
            "color: #a9b7c6; font-size: 11px;"
        )
        f_video_pose_overlay.addRow("", self.lbl_video_pose_disabled_hint)

        video_export_content_layout.addWidget(self.g_video_destination)
        video_export_content_layout.addWidget(self.g_video_track_overlay)
        video_export_content_layout.addWidget(self.g_video_pose_overlay)
        vl_video.addWidget(self.video_export_content)
        vbox.addWidget(g_video)

        self.video_export_content.setVisible(False)
        self.lbl_video_pose_color_mode.setVisible(False)
        self.combo_video_pose_color_mode.setVisible(False)
        self.lbl_video_pose_color_label.setVisible(False)
        self.btn_video_pose_color.setVisible(False)
        self.lbl_video_pose_color.setVisible(False)
        self.lbl_video_pose_point_radius.setVisible(False)
        self.spin_video_pose_point_radius.setVisible(False)
        self.lbl_video_pose_point_thickness.setVisible(False)
        self.spin_video_pose_point_thickness.setVisible(False)
        self.lbl_video_pose_line_thickness.setVisible(False)
        self.spin_video_pose_line_thickness.setVisible(False)
        self.lbl_video_pose_disabled_hint.setVisible(False)

        # RefineKit completion prompt
        self.g_refinekit = QGroupBox("Interactive Proofreading")
        self._main_window._set_compact_section_widget(self.g_refinekit)
        vl_refinekit = QVBoxLayout(self.g_refinekit)
        vl_refinekit.addWidget(
            self._main_window._create_help_label(
                "Prompt to open completed tracking results in RefineKit for "
                "interactive identity proofreading and swap correction. "
                "This is available only for single-video tracking runs."
            )
        )
        self.chk_prompt_open_refinekit = QCheckBox(
            "Prompt to open RefineKit when tracking completes"
        )
        self.chk_prompt_open_refinekit.setChecked(False)
        self.chk_prompt_open_refinekit.setToolTip(
            "Ask whether to open the current results in RefineKit after a "
            "single-video tracking run finishes."
        )
        vl_refinekit.addWidget(self.chk_prompt_open_refinekit)
        vbox.addWidget(self.g_refinekit)

        self._set_cleaning_section_state(self.enable_postprocessing.isChecked())
        self._set_video_output_section_state(self.check_video_output.isChecked())

        scroll.setWidget(content)
        layout.addWidget(scroll)

    def apply_config(self, config: TrackerConfig) -> None:
        """Update panel widgets to reflect a new config object."""
        self._config = config

    def set_batch_mode_active(self, active: bool) -> None:
        """Hide RefineKit prompting during batch runs and clear any pending prompt."""
        if active:
            self.chk_prompt_open_refinekit.setChecked(False)
        self.g_refinekit.setVisible(not active)
        self.g_refinekit.setEnabled(not active)

    def _build_evidence_trust_controls(self, fs_layout: QFormLayout) -> None:
        """Evidence-trust + contact-split controls (the sensitive subset of the
        IDENTITY_TRUST_* knobs; the rest stay config-only)."""

        def _spin(lo, hi, step, decimals, value, tip):
            w = QDoubleSpinBox()
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setDecimals(decimals)
            w.setValue(value)
            w.setToolTip(tip)
            return w

        self.chk_identity_evidence_trust = QCheckBox(
            "Trust identity evidence only from clear single-animal views"
        )
        self.chk_identity_evidence_trust.setChecked(True)
        self.chk_identity_evidence_trust.setToolTip(
            "When checked (default), a fragment's label is decided from frames\n"
            "where the animal is isolated and looks like one animal (shape and,\n"
            "with pose, keypoint checks). Frames in contact or merged blobs no\n"
            "longer outvote clear views. Needs the detection cache; without it\n"
            "the solver falls back to using every frame."
        )
        fs_layout.addRow(self.chk_identity_evidence_trust)

        self.evidence_trust_controls_widget = QWidget()
        trust_layout = QFormLayout(self.evidence_trust_controls_widget)
        trust_layout.setContentsMargins(16, 0, 0, 0)
        trust_layout.setSpacing(4)

        self.spin_identity_trust_isolation_bl = _spin(
            0.25,
            5.0,
            0.25,
            2,
            1.0,
            "A frame counts as a clear view only when the nearest other animal\n"
            "is farther than this many body lengths (body length is measured\n"
            "per video). Higher → fewer but cleaner views; lower → more views\n"
            "in crowded videos.\nRecommended: 0.75–1.5.",
        )
        self.lbl_identity_trust_isolation_bl = QLabel("Clear-view distance (BL)")
        self.spin_fragment_min_absolute_posterior = _spin(
            0.0,
            1.0,
            0.05,
            2,
            0.3,
            "Absolute confidence floor: a fragment keeps a label only when its\n"
            "evidence gives that label at least this probability. Below it the\n"
            "fragment stays Unknown instead of taking a weak guess.\n"
            "Higher → fewer but more reliable labels.\nRecommended: 0.2–0.5.",
        )
        self.lbl_fragment_min_absolute_posterior = QLabel("Minimum label confidence")
        # Applies with or without the trust layer, so it sits outside it.
        fs_layout.insertRow(
            fs_layout.rowCount() - 1,
            self._build_field_grid(
                [
                    (
                        self.lbl_fragment_min_absolute_posterior,
                        self.spin_fragment_min_absolute_posterior,
                    )
                ],
                columns=2,
            ),
        )

        self.chk_identity_trust_contact_split = QCheckBox(
            "Split at contacts where the identity evidence switches"
        )
        self.chk_identity_trust_contact_split.setChecked(True)
        self.chk_identity_trust_contact_split.setToolTip(
            "Identity swaps happen while animals touch. When checked (default),\n"
            "a trajectory is cut at a contact only if the clean evidence just\n"
            "before and just after it names two different animals. Contacts\n"
            "with too little clean evidence are left alone, so this rarely\n"
            "fragments a track. Cuts that end up with the same label on both\n"
            "sides are rejoined automatically."
        )
        self.spin_identity_trust_contact_bl = _spin(
            0.1,
            2.0,
            0.05,
            2,
            0.5,
            "Two animals are in contact when their centres are closer than\n"
            "this many body lengths. Higher → more contacts are checked (and\n"
            "fewer clean frames remain between them).\nRecommended: 0.4–0.75.",
        )
        self.lbl_identity_trust_contact_bl = QLabel("Contact distance (BL)")
        self.spin_identity_trust_split_min_log_odds = _spin(
            1.0,
            50.0,
            1.0,
            1,
            8.0,
            "How much stronger (in nats of log-evidence) 'two animals' must\n"
            "explain the evidence than 'one animal' before a trajectory is\n"
            "split. Higher → fewer, surer splits.\nRecommended: 6–12.",
        )
        self.lbl_identity_trust_split_min_log_odds = QLabel("Split evidence margin")

        trust_layout.addRow(
            self._build_field_grid(
                [
                    (
                        self.lbl_identity_trust_isolation_bl,
                        self.spin_identity_trust_isolation_bl,
                    ),
                ],
                columns=2,
            )
        )
        self.chk_identity_trust_label_crowd_fragments = QCheckBox(
            "Label fragments only ever seen in a crowd"
        )
        self.chk_identity_trust_label_crowd_fragments.setChecked(True)
        self.chk_identity_trust_label_crowd_fragments.setToolTip(
            "A fragment that never had a clear view (another animal always\n"
            "within the clear-view distance) is labelled from crowded frames\n"
            "only. In dense piles these are often partial or extra detections\n"
            "whose label is wrong and hops between animals. Uncheck to leave\n"
            "them Unknown: fewer labels inside clumps, but no wrong ones from\n"
            "this source. Animals that leave the clump keep their labels."
        )
        trust_layout.addRow(self.chk_identity_trust_label_crowd_fragments)
        trust_layout.addRow(self.chk_identity_trust_contact_split)
        self.contact_split_controls_widget = self._build_field_grid(
            [
                (
                    self.lbl_identity_trust_contact_bl,
                    self.spin_identity_trust_contact_bl,
                ),
                (
                    self.lbl_identity_trust_split_min_log_odds,
                    self.spin_identity_trust_split_min_log_odds,
                ),
            ],
            columns=2,
        )
        trust_layout.addRow(self.contact_split_controls_widget)
        fs_layout.addRow(self.evidence_trust_controls_widget)

        self.chk_identity_evidence_trust.toggled.connect(
            self.evidence_trust_controls_widget.setEnabled
        )
        self.chk_identity_trust_contact_split.toggled.connect(
            self.contact_split_controls_widget.setEnabled
        )

    def _build_identity_motion_controls(self, fs_layout: QFormLayout) -> None:
        """How far one animal can move between two fragments that share a
        label (the solver's jump rule, core/individual/identity/offline.py)."""
        self.spin_identity_max_speed = QDoubleSpinBox()
        self.spin_identity_max_speed.setRange(0.5, 200.0)
        self.spin_identity_max_speed.setSingleStep(1.0)
        self.spin_identity_max_speed.setDecimals(1)
        self.spin_identity_max_speed.setValue(10.0)
        self.spin_identity_max_speed.setToolTip(
            "Fastest an animal can travel (body lengths per second) between\n"
            "two fragments that carry the same label. A label is never passed\n"
            "to a fragment it could not have reached in the gap. Separate from\n"
            "'Max velocity break', which only splits tracks.\nRecommended:\n"
            "a little above the fastest sustained run in your videos."
        )
        self.lbl_identity_max_speed = QLabel("Identity max speed (BL/s)")
        self.spin_identity_veto_slack_body = QDoubleSpinBox()
        self.spin_identity_veto_slack_body.setRange(0.0, 20.0)
        self.spin_identity_veto_slack_body.setSingleStep(0.5)
        self.spin_identity_veto_slack_body.setDecimals(1)
        self.spin_identity_veto_slack_body.setValue(3.0)
        self.spin_identity_veto_slack_body.setToolTip(
            "Extra distance (body lengths) allowed on top of speed x gap, for\n"
            "detection-centre noise. Lower -> stricter label hand-offs.\n"
            "Recommended: 1-3."
        )
        self.lbl_identity_veto_slack_body = QLabel("Jump slack (BL)")
        self.chk_identity_motion_envelope = QCheckBox(
            "Cap label jumps by how far animals really move in this video"
        )
        self.chk_identity_motion_envelope.setChecked(True)
        self.chk_identity_motion_envelope.setToolTip(
            "Measures the largest displacement any unbroken track makes over\n"
            "each time gap in this run, and never lets a label jump farther\n"
            "than that. Tightens the speed limit for long gaps."
        )
        self.spin_identity_envelope_min_tracks = QSpinBox()
        self.spin_identity_envelope_min_tracks.setRange(1, 10000)
        self.spin_identity_envelope_min_tracks.setValue(30)
        self.spin_identity_envelope_min_tracks.setToolTip(
            "A time gap is only capped when at least this many tracks span it;\n"
            "longer gaps fall back to the speed limit."
        )
        self.lbl_identity_envelope_min_tracks = QLabel("Envelope min tracks")
        self.spin_identity_handoff_max_distance_body = QDoubleSpinBox()
        self.spin_identity_handoff_max_distance_body.setRange(0.1, 20.0)
        self.spin_identity_handoff_max_distance_body.setSingleStep(0.5)
        self.spin_identity_handoff_max_distance_body.setDecimals(1)
        self.spin_identity_handoff_max_distance_body.setValue(2.0)
        self.spin_identity_handoff_max_distance_body.setToolTip(
            "Two fragments with the same label may overlap for a few frames\n"
            "when one track hands the animal to the next. On those frames their\n"
            "detections must be within this many body lengths, else they are\n"
            "two animals and cannot share the label. Recommended: 1.5-2."
        )
        self.lbl_identity_handoff_max_distance_body = QLabel("Hand-off distance (BL)")
        self.spin_identity_handoff_edge_distance_body = QDoubleSpinBox()
        self.spin_identity_handoff_edge_distance_body.setRange(0.1, 20.0)
        self.spin_identity_handoff_edge_distance_body.setSingleStep(0.5)
        self.spin_identity_handoff_edge_distance_body.setDecimals(1)
        self.spin_identity_handoff_edge_distance_body.setValue(3.0)
        self.spin_identity_handoff_edge_distance_body.setToolTip(
            "Same check when the overlap is only the end of one fragment and\n"
            "the start of the next: an ending track often slides onto a\n"
            "neighbour for its last frames, so its detections can sit a little\n"
            "farther away. Never tighter than the hand-off distance. Too low\n"
            "leaves long, well-read tracks unlabelled. Recommended: 2-3 (keep\n"
            "at or below the jump slack)."
        )
        self.lbl_identity_handoff_edge_distance_body = QLabel(
            "Edge hand-off distance (BL)"
        )
        fs_layout.addRow(
            self._build_field_grid(
                [
                    (self.lbl_identity_max_speed, self.spin_identity_max_speed),
                    (
                        self.lbl_identity_veto_slack_body,
                        self.spin_identity_veto_slack_body,
                    ),
                    (
                        self.lbl_identity_handoff_max_distance_body,
                        self.spin_identity_handoff_max_distance_body,
                    ),
                    (
                        self.lbl_identity_handoff_edge_distance_body,
                        self.spin_identity_handoff_edge_distance_body,
                    ),
                ],
                columns=2,
            )
        )
        fs_layout.addRow(self.chk_identity_motion_envelope)
        self.motion_envelope_controls_widget = self._build_field_grid(
            [
                (
                    self.lbl_identity_envelope_min_tracks,
                    self.spin_identity_envelope_min_tracks,
                )
            ],
            columns=2,
        )
        fs_layout.addRow(self.motion_envelope_controls_widget)
        self.chk_identity_motion_envelope.toggled.connect(
            self.motion_envelope_controls_widget.setEnabled
        )

    def _create_subsection_form(
        self,
        title: str,
        help_text: str | None = None,
    ) -> tuple[QGroupBox, QFormLayout]:
        """Create a compact subsection with an optional help label and a form layout."""
        group = QGroupBox(title)
        self._main_window._set_compact_section_widget(group)
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        if help_text:
            layout.addWidget(
                self._main_window._create_help_label(
                    help_text,
                    attach_to_title=True,
                )
            )
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        layout.addLayout(form)
        return group, form

    @staticmethod
    def _build_field_grid(
        fields: list[tuple[QLabel, QWidget]],
        columns: int = 2,
    ) -> QWidget:
        """Arrange labeled fields as compact vertical cells in a grid."""
        widget = QWidget()
        grid = QGridLayout(widget)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        for index, (label, field_widget) in enumerate(fields):
            row = index // columns
            column = index % columns
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(4)
            label.setStyleSheet("color: #cccccc;")
            label.setWordWrap(True)
            cell_layout.addWidget(label)
            cell_layout.addWidget(field_widget)
            grid.addWidget(cell, row, column)
        for column in range(columns):
            grid.setColumnStretch(column, 1)
        return widget

    @staticmethod
    def _build_checkbox_grid(checkboxes: list[QCheckBox], columns: int = 2) -> QWidget:
        """Arrange related checkboxes in a compact multi-column grid."""
        widget = QWidget()
        grid = QGridLayout(widget)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        for index, checkbox in enumerate(checkboxes):
            row = index // columns
            column = index % columns
            grid.addWidget(checkbox, row, column)
        for column in range(columns):
            grid.setColumnStretch(column, 1)
        return widget

    def set_identity_section_visible(self, visible: bool) -> None:
        """Show or hide the whole identity post-processing section.

        Mirrors ``TrackingPanel.set_identity_section_visible``. Clean Results
        was never wired into the same sync, so this section stayed on screen
        with identity classification off -- a block of controls that could not
        affect the run.
        """
        self._identity_active = bool(visible)
        self._set_cleaning_section_state(self.enable_postprocessing.isChecked())

    def _set_cleaning_section_state(self, enabled: bool) -> None:
        """Show or hide post-processing subsections based on the cleaning toggle."""
        flags = self._main_window._postprocess_ui_flags()
        pose_enabled = bool(enabled and flags["pose_export"])
        identity_enabled = bool(enabled and getattr(self, "_identity_active", False))
        self.cleaning_sections_widget.setVisible(enabled)
        self.cleaning_sections_widget.setEnabled(enabled)
        self.g_cleaning_filters.setVisible(enabled)
        self.g_cleaning_filters.setEnabled(enabled)
        self.g_gap_filling.setVisible(enabled)
        self.g_gap_filling.setEnabled(enabled)
        self.clean_advanced.setVisible(enabled)
        self.clean_advanced.setEnabled(enabled)
        self.g_motion_breaks.setVisible(enabled)
        self.g_motion_breaks.setEnabled(enabled)
        # Relinking has exactly one call site, inside the interpolated
        # post-pass. Outside it the toggle is inert regardless of pose, so the
        # section is gated on the pass actually running -- not on pose.
        relink_enabled = bool(enabled and flags["interpolated_postpass"])
        self.g_relinking.setVisible(relink_enabled)
        self.g_relinking.setEnabled(relink_enabled)
        # Within that, the two knobs only score pose similarity: without pose
        # neither value is ever read, but relinking still runs motion-only.
        self.relink_quality_row_widget.setVisible(pose_enabled)
        self.g_interpolation_merge.setVisible(enabled)
        self.g_interpolation_merge.setEnabled(enabled)
        self.g_pose_quality.setVisible(pose_enabled)
        self.g_pose_quality.setEnabled(pose_enabled)
        self.g_identity_postprocess.setVisible(identity_enabled)
        self.g_identity_postprocess.setEnabled(identity_enabled)
        if not enabled:
            self.fragment_solver_content.setVisible(False)

    def _set_video_output_section_state(self, checked: bool) -> None:
        """Show or hide the grouped video-export controls."""
        self.video_export_content.setVisible(checked)
        self.video_export_content.setEnabled(checked)
        self.g_video_destination.setVisible(checked)
        self.g_video_track_overlay.setVisible(checked)
        self.g_video_pose_overlay.setVisible(checked)
        self.btn_video_out.setEnabled(checked)
        self.video_out_line.setEnabled(checked)

    # =========================================================================
    # HANDLER METHODS (moved from MainWindow)
    # =========================================================================

    def _on_cleaning_toggled(self, state):
        """Enable/disable trajectory cleaning controls based on checkbox."""
        enabled = self.enable_postprocessing.isChecked()
        self._set_cleaning_section_state(enabled)

    def _on_identity_postprocess_mode_changed(self, _=None):
        """Show or hide fragment solver controls."""
        mode = self.cmb_identity_postprocess_mode.currentText()
        self.fragment_solver_content.setVisible(mode == "Fragment Solver")

    def sync_heading_flip_posthoc_ui(self, posthoc_active: bool) -> None:
        """Toggle the heading-flip burst control vs. the post-hoc note.

        Args:
            posthoc_active: True when head-tail or pose model is configured so
                global DP consistency is applied instead of burst correction.
        """
        self.heading_flip_burst_row_widget.setVisible(not posthoc_active)
        self.heading_flip_burst_row_widget.setEnabled(not posthoc_active)
        self.lbl_heading_flip_posthoc_note.setVisible(posthoc_active)

    def _on_video_output_toggled(self, checked):
        """Enable/disable video output controls."""
        self._set_video_output_section_state(checked)
        self._main_window._sync_video_pose_overlay_controls()

    def select_video_output(self) -> None:
        """select_video_output method documentation."""
        fp, _ = QFileDialog.getSaveFileName(
            self, "Select Video Output", "", "Video Files (*.mp4 *.avi)"
        )
        if fp:
            self.video_out_line.setText(fp)

    def _select_video_pose_color(self):
        """Open color picker for fixed pose overlay color (BGR)."""
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QColorDialog

        b, g, r = self._video_pose_color
        initial_color = QColor(r, g, b)
        color = QColorDialog.getColor(initial_color, self, "Choose Pose Overlay Color")
        if color.isValid():
            self._video_pose_color = (
                color.blue(),
                color.green(),
                color.red(),
            )
            self._update_video_pose_color_button()

    def _update_video_pose_color_button(self):
        """Update fixed pose-color preview button and text label."""
        b, g, r = self._video_pose_color
        self.btn_video_pose_color.setStyleSheet(
            f"background-color: rgb({r}, {g}, {b}); "
            f"border: 1px solid #333; border-radius: 2px;"
        )
        self.lbl_video_pose_color.setText(f"{self._video_pose_color}")
