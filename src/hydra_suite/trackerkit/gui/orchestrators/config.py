"""ConfigOrchestrator — config load/save, presets, ROI, video setup."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
)

from hydra_suite.core.inference.autotune.models import (
    DEFAULT_CALIBRATION_BUDGET_SECONDS,
    MAXIMUM_CALIBRATION_BUDGET_SECONDS,
    MINIMUM_CALIBRATION_BUDGET_SECONDS,
)
from hydra_suite.core.inference.config import migrate_runtime_to_tier
from hydra_suite.core.inference.model_paths import (
    _normalize_usage_role,
    _sanitize_model_token,
    copy_model_metadata_sidecars,
    get_pose_models_directory,
    get_yolo_model_metadata,
    get_yolo_model_repository_directory,
    make_model_path_relative,
    make_pose_model_path_relative,
    register_yolo_model,
    remove_model_from_repository,
)
from hydra_suite.core.inference.slice_meta import profile_summary, read_slice_meta
from hydra_suite.core.post.video_output_scale import (
    DEFAULT_VIDEO_OUTPUT_SCALE,
    validate_video_output_scale,
)
from hydra_suite.trackerkit.cli_config import legacy_detection_runtime_fields
from hydra_suite.trackerkit.config.identity_schema import (
    CONFIG_ONLY_KEYS as _IDENTITY_CONFIG_ONLY_KEYS,
)
from hydra_suite.trackerkit.engine_params import (
    RuntimeContext,
    build_engine_params,
    build_roi_mask,
    n_arenas_from_shapes,
)
from hydra_suite.trackerkit.gui.autotune_contract import (
    AutotuneCandidateApplicationError,
    apply_tracking_autotune_candidate,
)
from hydra_suite.trackerkit.gui.panels.tracking_panel import (
    DENSITY_BINARIZE_THRESHOLD_CONST,
    DENSITY_DOWNSAMPLE_FACTOR_CONST,
    DENSITY_GAUSSIAN_SIGMA_SCALE_CONST,
    KALMAN_ANISOTROPY_RATIO_CONST,
    POSE_REJECTION_MIN_VISIBILITY_CONST,
    POSE_REJECTION_THRESHOLD_CONST,
    SOLVER_AUTOPICK_GREEDY_THRESHOLD,
)
from hydra_suite.utils.hidden_files import is_hidden_file

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "tracking_config.json"


def _autopick_greedy(n_targets: int) -> bool:
    """Auto-pick greedy + spatial solver above the configured animal count."""
    return int(n_targets) >= SOLVER_AUTOPICK_GREEDY_THRESHOLD


def _resolve_solver_flags(tracking_panel, n_targets: int) -> tuple[bool, bool]:
    """Resolve (greedy, spatial) flags: saved override wins over auto-pick."""
    auto = _autopick_greedy(n_targets)
    greedy = (
        tracking_panel._enable_greedy_override
        if tracking_panel._enable_greedy_override is not None
        else auto
    )
    spatial = (
        tracking_panel._enable_spatial_override
        if tracking_panel._enable_spatial_override is not None
        else auto
    )
    return bool(greedy), bool(spatial)


def _get_video_config_path(video_path: str):
    """Get the config file path for a given video file."""
    if not video_path:
        return None
    video_dir = os.path.dirname(video_path)
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(video_dir, f"{video_name}_config.json")


def resolve_tensorrt_max_batch_size(
    *, detection_batch_size: int, fixed_runtime: bool
) -> int:
    """Return the TensorRT engine's max batch size.

    On a fixed runtime (TensorRT, or gpu_fast-on-CoreML) this must match the
    detection batch the engine will actually be fed, so it tracks
    detection_batch_size -- the single detection-batching value in the UI.

    On any other runtime TensorRT is off (enable_tensorrt is derived from the
    runtime; see cli_config.legacy_detection_runtime_fields) and this value is
    inert, so it is pinned to 1 rather than carrying a stale widget value into
    the engine-cache key.

    Previously the fixed-runtime branch read the legacy 'Frame batch' spin from
    the 'Legacy Detector Batching' box -- a control whose own help text claimed
    it did not affect live tracking.
    """
    if not fixed_runtime:
        return 1
    return max(1, int(detection_batch_size or 1))


def detection_cache_dir_covers_range(
    path: str,
    video_path: str,
    params: dict,
    start_frame: int,
    end_frame: int,
) -> bool:
    """Return True iff *path* names a complete modern replay cache set.

    ``path`` may be the cache directory or its ``detection.npz`` member.  In
    addition to detection key/range compatibility, every configured
    downstream evidence member must have a matching key, generation, and
    coverage.  Otherwise the optimizer must prepare fresh full evidence
    instead of falsely skipping that preparation and immediately failing its
    read-only production validation.

    Only the modern ``InferenceRunner`` cache-directory layout (built by
    ``DetectionCacheBuildWorker``) is recognized -- there is no legacy
    single-file fallback. A non-existent path, or one whose containing
    directory doesn't exist, returns False rather than raising.
    """
    from hydra_suite.core.tracking.optimization.production_replay import (
        inspect_replay_cache_admission,
    )

    return inspect_replay_cache_admission(
        path, video_path, params, start_frame, end_frame
    ).ready


# Persisted config keys with no GUI widget. ``build_config_dict`` only knows
# the keys its widgets write, so without this a GUI run would silently use the
# dataclass defaults for these and GUI Save would erase hand-edited values.
# Their values are carried from the last loaded file instead (a full config
# load replaces the carried set; a preset load only overlays its own keys).
# Register any future widgetless key here (or in its schema's own tuple).
CONFIG_ONLY_KEYS: tuple[str, ...] = tuple(_IDENTITY_CONFIG_ONLY_KEYS)


class ConfigOrchestrator:
    """Manages configuration load/save, presets, ROI, and video file setup."""

    def __init__(self, main_window, config, panels) -> None:
        self._mw = main_window
        self._config = config
        self._panels = panels
        # Values of CONFIG_ONLY_KEYS from the loaded file(s).
        self._config_only_values: dict = {}

    # =========================================================================
    # CONFIG LOAD / SAVE
    # =========================================================================

    def load_config(self: object) -> object:
        """Manually load config from file dialog."""
        config_path, _ = QFileDialog.getOpenFileName(
            self._mw, "Load Configuration", "", "JSON Files (*.json)"
        )
        if config_path:
            self._load_config_from_file(config_path)
            self._mw._show_workspace()
            self._panels.setup.config_status_label.setText(
                f"✓ Loaded: {os.path.basename(config_path)}"
            )
            self._panels.setup.config_status_label.setStyleSheet(
                "color: #4fc1ff; font-style: italic; font-size: 10px;"
            )
            logger.info(f"Configuration loaded from {config_path}")

    @staticmethod
    def _cfg_get(cfg, new_key, *legacy_keys, default=None):
        """Get config value with fallback to legacy keys."""
        if new_key in cfg:
            return cfg[new_key]
        for key in legacy_keys:
            if key in cfg:
                return cfg[key]
        return default

    @staticmethod
    def _cfg_get_time(cfg, seconds_key, *frame_keys, default_seconds):
        """Load a time parameter, converting legacy frame-based values to seconds."""
        val = ConfigOrchestrator._cfg_get(cfg, seconds_key, default=None)
        if val is not None:
            return float(val)
        config_fps = float(ConfigOrchestrator._cfg_get(cfg, "fps", default=30.0))
        for fk in frame_keys:
            if fk in cfg:
                return float(cfg[fk]) / config_fps
        return default_seconds

    def _load_config_from_file(self, config_path, preset_mode=False):
        """Internal method to load config from a specific file path.

        This method supports both new standardized key names and legacy key names
        for backward compatibility with older config files.

        Args:
            config_path: Path to the config/preset file
            preset_mode: If True, skip loading video paths and ROI data (for organism presets)
        """
        if not os.path.isfile(config_path):
            return
        # Programmatic restore: model-selection signals must not be mistaken
        # for user intent (selecting a sequential model normally flips the OBB
        # mode to Sequential — during a restore the saved mode is authoritative).
        self._mw._restoring_config = True
        try:
            with open(config_path, "r") as f:
                cfg = json.load(f)

            carried = {k: cfg[k] for k in CONFIG_ONLY_KEYS if k in cfg}
            if preset_mode:
                self._config_only_values = {
                    **getattr(self, "_config_only_values", {}),
                    **carried,
                }
            else:
                self._config_only_values = carried

            def get_cfg(*a, **kw):
                """Look up a config key in the current file's dict, with fallback default."""
                return self._cfg_get(cfg, *a, **kw)

            def get_cfg_time(*a, **kw):
                """Look up a time-valued config key, converting legacy frame-based values to seconds."""
                return self._cfg_get_time(cfg, *a, **kw)

            self._load_config_file_paths(cfg, get_cfg, preset_mode)
            self._load_config_reference_params(cfg, get_cfg, preset_mode)
            self._load_config_system_performance(get_cfg)
            self._load_config_detection(get_cfg, get_cfg_time)
            self._load_config_yolo(cfg, get_cfg, preset_mode)
            self._load_config_core_tracking(get_cfg, get_cfg_time)
            self._load_config_orientation_and_lifecycle(get_cfg, get_cfg_time)
            self._load_config_postprocessing(get_cfg, get_cfg_time)
            self._load_config_visualization(get_cfg)
            self._load_config_dataset(get_cfg)
            self._load_config_individual_analysis(cfg, get_cfg)
        except Exception as e:
            logger.warning(f"Failed to load configuration: {e}")
        finally:
            self._mw._restoring_config = False

        # Derived UI refresh, after every panel has been populated and under
        # its own guard: a failure here must not cost the caller any config
        # loading, and config loading must not be able to leave it unrun.
        try:
            self._panels.dataset.refresh_export_levels()
        except Exception as e:
            logger.warning(f"Failed to refresh dataset export levels: {e}")

    def _load_config_file_paths(self, cfg, get_cfg, preset_mode):
        if preset_mode:
            return
        if not self._panels.setup.file_line.text().strip():
            video_path = get_cfg("file_path", default="")
            if video_path:
                self._setup_video_file(video_path, skip_config_load=True)
        if not self._panels.setup.csv_line.text().strip():
            self._panels.setup.csv_line.setText(get_cfg("csv_path", default=""))
        self._panels.postprocess.check_video_output.setChecked(
            get_cfg("video_output_enabled", default=False)
        )
        saved_video_path = get_cfg("video_output_path", default="")
        if (
            saved_video_path
            and not self._panels.postprocess.video_out_line.text().strip()
        ):
            self._panels.postprocess.video_out_line.setText(saved_video_path)

    def _load_config_reference_params(self, cfg, get_cfg, preset_mode):
        if preset_mode:
            return
        saved_fps = get_cfg("fps", default=None)
        if saved_fps is not None:
            self._panels.setup.spin_fps.setValue(saved_fps)
        saved_body_size = get_cfg("reference_body_size", default=None)
        if saved_body_size is not None:
            self._panels.detection.spin_reference_body_size.setValue(saved_body_size)
        saved_start_frame = get_cfg("start_frame", default=None)
        if (
            saved_start_frame is not None
            and self._panels.setup.spin_start_frame.isEnabled()
        ):
            self._panels.setup.spin_start_frame.setValue(saved_start_frame)
        saved_end_frame = get_cfg("end_frame", default=None)
        if (
            saved_end_frame is not None
            and self._panels.setup.spin_end_frame.isEnabled()
        ):
            self._panels.setup.spin_end_frame.setValue(saved_end_frame)

    def _load_config_system_performance(self, get_cfg):
        self._panels.setup.spin_resize.setValue(get_cfg("resize_factor", default=1.0))
        self._panels.setup.chk_use_cached_detections.setChecked(
            get_cfg("use_cached_detections", default=True)
        )
        self._panels.setup.set_visualization_free(
            get_cfg("visualization_free_mode", default=False)
        )
        legacy_autotune_mode = (
            str(get_cfg("inference_autotune_mode", default="off")).strip().lower()
        )
        apply_tuned_inference = bool(
            get_cfg(
                "apply_tuned_inference",
                default=legacy_autotune_mode in {"automatic", "record"},
            )
        )
        raw_manual_fields = get_cfg("inference_autotune_manual_fields", default=[])
        if isinstance(raw_manual_fields, str):
            raw_manual_fields = [
                value.strip() for value in raw_manual_fields.split(",") if value.strip()
            ]
        if not isinstance(raw_manual_fields, (list, tuple, set)):
            raw_manual_fields = []
        self._mw.config.apply_tuned_inference = apply_tuned_inference
        self._mw.config.inference_autotune_manual_fields = sorted(
            {str(value).strip() for value in raw_manual_fields if str(value).strip()}
        )
        try:
            budget_seconds = float(
                get_cfg(
                    "inference_autotune_budget_seconds",
                    default=DEFAULT_CALIBRATION_BUDGET_SECONDS,
                )
            )
        except (TypeError, ValueError):
            budget_seconds = DEFAULT_CALIBRATION_BUDGET_SECONDS
        self._mw.config.inference_autotune_budget_seconds = max(
            MINIMUM_CALIBRATION_BUDGET_SECONDS,
            min(MAXIMUM_CALIBRATION_BUDGET_SECONDS, budget_seconds),
        )
        panel = self._panels.setup
        panel.chk_apply_tuned_inference.blockSignals(True)
        panel.chk_apply_tuned_inference.setChecked(apply_tuned_inference)
        panel.chk_apply_tuned_inference.blockSignals(False)
        panel.set_inference_autotune_status_for_checkbox(apply_tuned_inference)

    def _load_config_detection(self, get_cfg, get_cfg_time):
        det_method = get_cfg("detection_method", default="background_subtraction")
        self._panels.detection.combo_detection_method.setCurrentIndex(
            0 if det_method == "background_subtraction" else 1
        )
        # setCurrentIndex only emits when the index actually changes, so a config
        # loaded onto an already-matching method would leave Scale out of sync.
        self._panels.setup.sync_scale_control_for_detection_method(
            det_method == "background_subtraction"
        )
        self._panels.detection.chk_size_filtering.setChecked(
            get_cfg("enable_size_filtering", default=False)
        )
        self._panels.detection.spin_min_object_size.setValue(
            get_cfg("min_object_size_multiplier", default=0.3)
        )
        self._panels.detection.spin_max_object_size.setValue(
            get_cfg("max_object_size_multiplier", default=3.0)
        )
        self._panels.detection.slider_brightness.setValue(
            int(get_cfg("brightness", default=0.0))
        )
        self._panels.detection.slider_contrast.setValue(
            int(get_cfg("contrast", default=1.0) * 100)
        )
        self._panels.detection.slider_gamma.setValue(
            int(get_cfg("gamma", default=1.0) * 100)
        )
        self._panels.detection.chk_dark_on_light.setChecked(
            get_cfg("dark_on_light_background", default=True)
        )
        self._panels.detection.spin_bg_prime.setValue(
            get_cfg_time(
                "background_prime_seconds",
                "background_prime_frames",
                "bg_prime_frames",
                default_seconds=0.33,
            )
        )
        self._panels.detection.chk_adaptive_bg.setChecked(
            get_cfg("enable_adaptive_background", "adaptive_background", default=True)
        )
        self._panels.detection.spin_bg_learning.setValue(
            get_cfg("background_learning_rate", default=0.001)
        )
        self._panels.detection.spin_threshold.setValue(
            get_cfg("subtraction_threshold", "threshold_value", default=50)
        )
        self._panels.detection.chk_lighting_stab.setChecked(
            get_cfg(
                "enable_lighting_stabilization",
                "lighting_stabilization",
                default=True,
            )
        )
        self._panels.detection.spin_lighting_smooth.setValue(
            get_cfg("lighting_smooth_factor", default=0.95)
        )
        self._panels.detection.spin_lighting_median.setValue(
            get_cfg("lighting_median_window", default=5)
        )
        self._panels.detection.spin_morph_size.setValue(
            get_cfg("morph_kernel_size", default=5)
        )
        self._panels.detection.spin_min_contour.setValue(
            get_cfg("min_contour_area", default=50)
        )
        self._panels.detection.spin_max_contour_multiplier.setValue(
            get_cfg("max_contour_multiplier", default=20)
        )
        self._panels.detection.chk_conservative_split.setChecked(
            get_cfg("enable_conservative_split", default=True)
        )
        self._panels.detection.spin_conservative_kernel.setValue(
            get_cfg("conservative_kernel_size", default=3)
        )
        self._panels.detection.spin_conservative_erode.setValue(
            get_cfg(
                "conservative_erode_iterations",
                "conservative_erode_iter",
                default=1,
            )
        )
        self._panels.detection.chk_additional_dilation.setChecked(
            get_cfg("enable_additional_dilation", default=False)
        )
        self._panels.detection.spin_dilation_kernel_size.setValue(
            get_cfg("dilation_kernel_size", default=3)
        )
        self._panels.detection.spin_dilation_iterations.setValue(
            get_cfg("dilation_iterations", default=2)
        )

    def _slice_profile_settings_snapshot(self) -> dict:
        """Capture the effective SAHI settings currently applied to the panel.

        Saved alongside ``slice_profile_id`` so a session can still reproduce
        its exact SAHI configuration even if the named profile is later
        deleted from the model's sidecar (restore rung 3).
        """
        panel = self._panels.detection
        advanced = self._mw.advanced_config
        return {
            "enabled": bool(panel.chk_slice_enabled.isChecked()),
            "geometry_mode": panel.combo_slice_geometry.currentData(),
            "overlap": panel.spin_slice_overlap.value(),
            "object_tile_fraction": panel.spin_slice_object_fraction.value(),
            "trained_body_px": advanced.get("slice_trained_body_px", 0.0),
            "slice_width": panel.spin_slice_tile_w.value(),
            "slice_height": panel.spin_slice_tile_h.value(),
            "tile_batch_size": panel.spin_slice_tile_batch.value(),
            "memory_budget_mib": panel.spin_slice_memory_budget.value(),
            "confidence_threshold": panel.spin_yolo_confidence.value(),
            "merge_policy": advanced.get("slice_merge_policy"),
            "merge_metric": advanced.get("slice_merge_metric"),
            "merge_threshold": advanced.get("slice_merge_threshold"),
            "merge_backend": advanced.get("slice_merge_backend"),
            # What a mid-edit "Custom" state was based on, so restoring it can
            # say "Custom (based on Balanced)" without claiming the profile.
            "base_profile_name": str(
                getattr(panel, "_slice_profile_applied_name", "") or ""
            ),
        }

    def _load_config_yolo(self, cfg, get_cfg, preset_mode):
        yolo_mode = str(get_cfg("yolo_obb_mode", default="direct")).strip().lower()
        if yolo_mode not in {"direct", "sequential"}:
            yolo_mode = "direct"
        self._panels.detection.combo_yolo_obb_mode.setCurrentIndex(
            1 if yolo_mode == "sequential" else 0
        )

        yolo_direct_task = (
            str(get_cfg("yolo_obb_direct_task", default="obb")).strip().lower()
        )
        if yolo_direct_task not in {"obb", "detect", "segment"}:
            yolo_direct_task = "obb"
        self._panels.detection.combo_yolo_direct_task.setCurrentIndex(
            ["obb", "detect", "segment"].index(yolo_direct_task)
        )
        self._panels.detection.spin_yolo_fixed_angle.setValue(
            float(get_cfg("yolo_fixed_angle_deg", default=0.0))
        )
        self._panels.detection._on_yolo_direct_task_changed(
            self._panels.detection.combo_yolo_direct_task.currentIndex()
        )

        self._panels.detection.chk_slice_enabled.setChecked(
            bool(get_cfg("slice_enabled", default=False))
        )
        slice_geo = str(get_cfg("slice_geometry_mode", default="auto_model")).strip()
        if slice_geo not in {"auto_model", "auto_object", "custom"}:
            slice_geo = "auto_model"
        geometry_combo = self._panels.detection.combo_slice_geometry
        geometry_combo.setCurrentIndex(geometry_combo.findData(slice_geo))
        self._mw.advanced_config["slice_profile_id"] = str(
            get_cfg("slice_profile_id", default="") or ""
        )
        # Third restore rung: a saved effective-settings snapshot, consulted
        # only if the saved profile id above is no longer in this model's
        # sidecar (see apply_slice_meta_for_model / _apply_slice_meta_values).
        saved_slice_settings = get_cfg("slice_profile_settings", default=None)
        if isinstance(saved_slice_settings, dict) and saved_slice_settings:
            saved_slice_settings = dict(saved_slice_settings)
            # Retired knob: the process-local SAHI tile-batch tuner is gone,
            # and there is nothing to migrate it to (its replacement is the
            # Calibrate action, not a setting). Drop it silently so an old
            # session falls back to its explicit "Tiles / call" value.
            saved_slice_settings.pop("tile_batch_autotune", None)
            self._mw.advanced_config["_slice_profile_saved_settings"] = dict(
                saved_slice_settings
            )
            # Tile execution settings are not calibration-profile geometry,
            # but a saved session must reproduce its requested admission
            # limits even when its global advanced config differs.
            for key, snapshot_key, default, maximum in (
                ("slice_tile_batch_size", "tile_batch_size", 16, 128),
                ("slice_memory_budget_mib", "memory_budget_mib", 256, 256),
            ):
                try:
                    value = int(saved_slice_settings.get(snapshot_key, default))
                except (TypeError, ValueError):
                    value = default
                self._mw.advanced_config[key] = max(1, min(maximum, value))
            for spin, key in (
                (
                    self._panels.detection.spin_slice_tile_batch,
                    "slice_tile_batch_size",
                ),
                (
                    self._panels.detection.spin_slice_memory_budget,
                    "slice_memory_budget_mib",
                ),
            ):
                spin.blockSignals(True)
                spin.setValue(self._mw.advanced_config[key])
                spin.blockSignals(False)
            self._panels.detection._update_slice_batch_admission_label()
        else:
            self._mw.advanced_config.pop("_slice_profile_saved_settings", None)

        yolo_direct_model = get_cfg(
            "yolo_obb_direct_model_path",
            "yolo_model_path",
            default="",
        )
        yolo_detect_model = get_cfg("yolo_detect_model_path", default="")
        yolo_crop_obb_model = get_cfg(
            "yolo_crop_obb_model_path",
            default=yolo_direct_model,
        )
        yolo_headtail_model = get_cfg("yolo_headtail_model_path", default="")

        from hydra_suite.core.inference.model_paths import resolve_model_path

        resolved_yolo_direct = resolve_model_path(yolo_direct_model)
        resolved_yolo_detect = resolve_model_path(yolo_detect_model)
        resolved_yolo_crop_obb = resolve_model_path(yolo_crop_obb_model)
        resolved_yolo_headtail = resolve_model_path(yolo_headtail_model)

        if preset_mode:
            for model_key, model_cfg, model_resolved in (
                ("Direct OBB model", yolo_direct_model, resolved_yolo_direct),
                (
                    "Sequential detect model",
                    yolo_detect_model,
                    resolved_yolo_detect,
                ),
                (
                    "Sequential crop OBB model",
                    yolo_crop_obb_model,
                    resolved_yolo_crop_obb,
                ),
                ("Head-tail model", yolo_headtail_model, resolved_yolo_headtail),
            ):
                if not model_cfg:
                    continue
                if os.path.isabs(str(model_cfg)):
                    continue
                if os.path.exists(model_resolved):
                    continue
                logger.warning(
                    "Preset references non-existent %s: %s (expected: %s)",
                    model_key,
                    model_cfg,
                    model_resolved,
                )

        self._panels.detection._refresh_yolo_model_combo(
            preferred_model_path=yolo_direct_model
        )
        self._mw._set_yolo_model_selection(resolved_yolo_direct)
        self._panels.detection._refresh_yolo_detect_model_combo(
            preferred_model_path=yolo_detect_model
        )
        self._mw._set_yolo_detect_model_selection(resolved_yolo_detect)
        self._panels.detection._refresh_yolo_crop_obb_model_combo(
            preferred_model_path=yolo_crop_obb_model
        )
        self._mw._set_yolo_crop_obb_model_selection(resolved_yolo_crop_obb)
        self._panels.identity._refresh_yolo_headtail_model_combo(
            preferred_model_path=yolo_headtail_model
        )
        self._mw._set_yolo_headtail_model_selection(resolved_yolo_headtail)
        self._panels.identity.g_headtail.setChecked(
            bool(
                get_cfg(
                    "enable_headtail_orientation",
                    default=bool(str(yolo_headtail_model).strip()),
                )
            )
        )
        self._panels.identity.chk_pose_overrides_headtail.setChecked(
            bool(get_cfg("pose_overrides_headtail", default=True))
        )
        self._panels.detection.spin_yolo_seq_crop_pad.setValue(
            float(get_cfg("yolo_seq_crop_pad_ratio", default=0.15))
        )
        self._panels.detection.spin_yolo_seq_min_crop_px.setValue(
            int(get_cfg("yolo_seq_min_crop_size_px", default=64))
        )
        self._panels.detection.chk_yolo_seq_square_crop.setChecked(
            bool(get_cfg("yolo_seq_enforce_square_crop", default=True))
        )
        self._panels.detection.spin_yolo_seq_stage2_imgsz.setValue(
            int(get_cfg("yolo_seq_stage2_imgsz", default=160))
        )
        self._panels.detection.spin_yolo_seq_individual_batch_size.setValue(
            int(get_cfg("yolo_seq_individual_batch_size", default=16))
        )
        self._panels.detection.chk_yolo_seq_stage2_pow2_pad.setChecked(
            bool(get_cfg("yolo_seq_stage2_pow2_pad", default=False))
        )
        self._panels.detection.spin_yolo_seq_detect_conf.setValue(
            float(get_cfg("yolo_seq_detect_conf_threshold", default=0.25))
        )
        self._panels.identity.spin_yolo_headtail_conf.setValue(
            float(get_cfg("yolo_headtail_conf_threshold", default=0.50))
        )
        self._panels.identity.spin_yolo_headtail_detect_conf.setValue(
            float(get_cfg("yolo_headtail_detect_conf_threshold", default=0.25))
        )
        self._panels.identity.spin_headtail_batch.setValue(
            int(
                get_cfg(
                    "headtail_batch_size",
                    default=int(
                        self._mw.advanced_config.get("headtail_batch_size", 64)
                    ),
                )
            )
        )
        self._panels.detection.spin_reference_aspect_ratio.setValue(
            float(get_cfg("reference_aspect_ratio", default=2.0))
        )
        self._panels.detection.spin_canonical_margin.setValue(
            float(get_cfg("canonical_margin", default=1.3))
        )
        self._panels.detection.chk_enable_aspect_ratio_filtering.setChecked(
            bool(get_cfg("enable_aspect_ratio_filtering", default=False))
        )
        self._panels.detection.spin_min_ar_multiplier.setValue(
            float(get_cfg("min_aspect_ratio_multiplier", default=0.5))
        )
        self._panels.detection.spin_max_ar_multiplier.setValue(
            float(get_cfg("max_aspect_ratio_multiplier", default=2.0))
        )
        self._panels.detection._on_yolo_mode_changed(
            self._panels.detection.combo_yolo_obb_mode.currentIndex()
        )

        self._panels.detection.spin_yolo_confidence.setValue(
            get_cfg("yolo_confidence_threshold", default=0.25)
        )
        self._panels.detection.spin_yolo_iou.setValue(
            get_cfg("yolo_iou_threshold", default=0.7)
        )
        self._panels.detection.chk_use_custom_obb_iou.setChecked(True)
        yolo_cls = get_cfg("yolo_target_classes", default=None)
        if yolo_cls:
            self._panels.detection.line_yolo_classes.setText(
                ",".join(map(str, yolo_cls))
            )
        else:
            self._panels.detection.line_yolo_classes.clear()

        # Load runtime_tier: prefer the new key; if absent, migrate an explicit
        # legacy compute_runtime string, else default to the pipeline tier "gpu".
        # (Legacy runtime inference is retired; old configs are migrated by FT6.)
        raw_tier = get_cfg("runtime_tier", default=None)
        if raw_tier is None:
            legacy_runtime = str(get_cfg("compute_runtime", default="")).strip().lower()
            if legacy_runtime:
                raw_tier = migrate_runtime_to_tier({legacy_runtime})
            else:
                raw_tier = "gpu"
        tier = str(raw_tier).strip()
        if hasattr(self._panels.setup, "combo_runtime_tier"):
            combo = self._panels.setup.combo_runtime_tier
            idx = combo.findData(tier)
            if idx >= 0:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)
        if hasattr(self._mw, "config"):
            self._mw.config.runtime_tier = tier
        self._mw._on_runtime_context_changed()

        # Detection frame batching (drives InferenceConfig.detection_batch_size)
        self._panels.detection.spin_detection_batch_size.setValue(
            get_cfg("detection_batch_size", default=1)
        )
        # Re-apply runtime-derived constraints (e.g., TensorRT => manual batch mode).
        self._mw._on_runtime_context_changed()

    def _load_config_core_tracking(self, get_cfg, get_cfg_time):
        from hydra_suite.trackerkit.gui.limit_guard import loaded_target_count_or_report

        # setValue would silently clamp an N above the per-frame limit to it.
        n_targets = loaded_target_count_or_report(
            self._mw, get_cfg("max_targets", default=4)
        )
        if n_targets is not None:
            self._panels.setup.spin_max_targets.setValue(n_targets)
        self._panels.tracking.spin_max_dist.setValue(
            get_cfg(
                "max_assignment_distance_multiplier",
                "max_dist_multiplier",
                default=1.5,
            )
        )
        self._panels.tracking.chk_enable_backward.setChecked(
            get_cfg("enable_backward_tracking", default=True)
        )
        self._panels.tracking.spin_kalman_noise.setValue(
            get_cfg("kalman_process_noise", "kalman_noise", default=0.03)
        )
        self._panels.tracking.spin_kalman_meas.setValue(
            get_cfg("kalman_measurement_noise", "kalman_meas_noise", default=0.1)
        )
        self._panels.tracking.spin_kalman_damping.setValue(
            get_cfg("kalman_velocity_damping", "kalman_damping", default=0.95)
        )
        self._panels.tracking.spin_kalman_maturity_age.setValue(
            get_cfg_time(
                "kalman_maturity_age_seconds",
                "kalman_maturity_age",
                default_seconds=0.17,
            )
        )
        self._panels.tracking.spin_kalman_initial_velocity_retention.setValue(
            get_cfg("kalman_initial_velocity_retention", default=0.2)
        )
        self._panels.tracking.spin_kalman_max_velocity.setValue(
            get_cfg("kalman_max_velocity_multiplier", default=2.0)
        )
        self._panels.tracking.spin_kalman_longitudinal_noise.setValue(
            get_cfg("kalman_longitudinal_noise_multiplier", default=5.0)
        )
        # Hidden expert knob: stored on the panel without a UI widget so old
        # presets continue to override the default lateral noise.
        self._panels.tracking._kalman_lateral_noise_multiplier = float(
            get_cfg(
                "kalman_lateral_noise_multiplier",
                "KALMAN_LATERAL_NOISE_MULTIPLIER",
                default=self._panels.tracking.spin_kalman_longitudinal_noise.value()
                / KALMAN_ANISOTROPY_RATIO_CONST,
            )
        )
        self._panels.tracking.spin_Wp.setValue(
            get_cfg("weight_position", "W_POSITION", default=1.0)
        )
        self._panels.tracking.spin_Wo.setValue(
            get_cfg("weight_orientation", "W_ORIENTATION", default=1.0)
        )
        self._panels.tracking.spin_Wa.setValue(
            get_cfg("weight_area", "W_AREA", default=0.001)
        )
        self._panels.tracking.spin_Wasp.setValue(
            get_cfg("weight_aspect_ratio", "W_ASPECT", default=0.1)
        )
        self._panels.tracking.chk_use_mahal.setChecked(
            get_cfg("use_mahalanobis_distance", "USE_MAHALANOBIS", default=True)
        )
        # Solver flags: hidden from UI but respect saved values when present;
        # otherwise auto-pick at runtime from the configured animal count.
        _saved_greedy = get_cfg("enable_greedy_assignment", default=None)
        _saved_spatial = get_cfg("enable_spatial_optimization", default=None)
        self._panels.tracking._enable_greedy_override = (
            None if _saved_greedy is None else bool(_saved_greedy)
        )
        self._panels.tracking._enable_spatial_override = (
            None if _saved_spatial is None else bool(_saved_spatial)
        )
        self._panels.tracking.spin_assoc_gate_multiplier.setValue(
            get_cfg(
                "association_stage1_motion_gate_multiplier",
                "ASSOCIATION_STAGE1_MOTION_GATE_MULTIPLIER",
                default=1.4,
            )
        )
        self._panels.tracking.spin_assoc_max_area_ratio.setValue(
            get_cfg(
                "association_stage1_max_area_ratio",
                "ASSOCIATION_STAGE1_MAX_AREA_RATIO",
                default=2.5,
            )
        )
        self._panels.tracking.spin_assoc_max_aspect_diff.setValue(
            get_cfg(
                "association_stage1_max_aspect_diff",
                "ASSOCIATION_STAGE1_MAX_ASPECT_DIFF",
                default=0.8,
            )
        )
        self._panels.tracking.chk_enable_pose_rejection.setChecked(
            get_cfg(
                "enable_pose_rejection",
                "ENABLE_POSE_REJECTION",
                default=True,
            )
        )
        # Hidden expert knobs: stored on the panel without a UI widget so old
        # presets keep their tuned pose-rejection thresholds.
        self._panels.tracking._pose_rejection_threshold = float(
            get_cfg(
                "pose_rejection_threshold",
                "POSE_REJECTION_THRESHOLD",
                default=POSE_REJECTION_THRESHOLD_CONST,
            )
        )
        self._panels.tracking._pose_rejection_min_visibility = float(
            get_cfg(
                "pose_rejection_min_visibility",
                "POSE_REJECTION_MIN_VISIBILITY",
                default=POSE_REJECTION_MIN_VISIBILITY_CONST,
            )
        )
        self._panels.tracking.spin_track_feature_ema_alpha.setValue(
            get_cfg(
                "track_feature_ema_alpha",
                "TRACK_FEATURE_EMA_ALPHA",
                default=0.85,
            )
        )
        self._panels.tracking.spin_assoc_high_conf_threshold.setValue(
            get_cfg(
                "association_high_confidence_threshold",
                "ASSOCIATION_HIGH_CONFIDENCE_THRESHOLD",
                default=0.7,
            )
        )

    def _load_config_orientation_and_lifecycle(self, get_cfg, get_cfg_time):
        self._panels.tracking.spin_velocity.setValue(
            get_cfg("velocity_threshold", default=5.0)
        )
        self._panels.tracking.chk_instant_flip.setChecked(
            get_cfg("enable_instant_flip", "instant_flip", default=True)
        )
        self._panels.tracking.spin_max_orient.setValue(
            get_cfg(
                "max_orientation_delta_stopped",
                "max_orient_delta_stopped",
                default=30.0,
            )
        )
        self._panels.tracking.spin_lost_thresh.setValue(
            get_cfg_time(
                "lost_threshold_seconds",
                "lost_frames_threshold",
                "lost_threshold_frames",
                default_seconds=0.33,
            )
        )
        self._panels.tracking.spin_min_respawn_distance.setValue(
            get_cfg("min_respawn_distance_multiplier", default=2.5)
        )
        # Hidden expert knob: stored on the panel without a UI widget so old
        # presets keep their tuned init-counter threshold.
        self._panels.tracking._min_detections_to_start_seconds = float(
            get_cfg_time(
                "min_detections_to_start_seconds",
                "min_detections_to_start",
                default_seconds=0.03,
            )
        )
        self._panels.tracking.spin_min_detect.setValue(
            get_cfg_time(
                "min_detect_seconds",
                "min_detect_frames",
                "min_detect_counts",
                default_seconds=0.33,
            )
        )

    def _load_config_postprocessing(self, get_cfg, get_cfg_time):
        self._panels.postprocess.enable_postprocessing.setChecked(
            get_cfg("enable_postprocessing", default=True)
        )
        _saved_mode = get_cfg("identity_postprocess_mode", default=None)
        if _saved_mode is None:
            _saved_mode = "Fragment Solver"
        self._panels.postprocess.cmb_identity_postprocess_mode.setCurrentText(
            str(_saved_mode)
        )
        self._panels.postprocess.chk_prompt_open_refinekit.setChecked(
            bool(get_cfg("prompt_open_refinekit_on_tracking_complete", default=False))
        )
        self._panels.postprocess.set_batch_mode_active(
            self._panels.setup.g_batch.isChecked()
        )
        self._panels.postprocess.spin_min_trajectory_length.setValue(
            get_cfg_time(
                "min_trajectory_length_seconds",
                "min_trajectory_length",
                default_seconds=0.33,
            )
        )
        self._panels.postprocess.spin_max_velocity_break.setValue(
            get_cfg("max_velocity_break", default=50.0)
        )
        self._panels.postprocess.spin_max_occlusion_gap.setValue(
            get_cfg_time(
                "max_occlusion_gap_seconds",
                "max_occlusion_gap",
                default_seconds=1.0,
            )
        )
        self._panels.postprocess.chk_enable_tracklet_relinking.setChecked(
            get_cfg("enable_tracklet_relinking", default=False)
        )
        self._panels.postprocess.spin_relink_pose_max_distance.setValue(
            get_cfg("relink_pose_max_distance", default=0.45)
        )
        self._panels.postprocess.spin_pose_export_min_valid_fraction.setValue(
            get_cfg("pose_export_min_valid_fraction", default=0.5)
        )
        self._panels.postprocess.spin_pose_export_min_valid_keypoints.setValue(
            get_cfg("pose_export_min_valid_keypoints", default=3)
        )
        self._panels.postprocess.spin_relink_min_pose_quality.setValue(
            get_cfg("relink_min_pose_quality", default=0.6)
        )
        self._panels.postprocess.spin_pose_postproc_max_gap.setValue(
            get_cfg("pose_postproc_max_gap", default=5)
        )
        self._panels.postprocess.spin_pose_temporal_outlier_zscore.setValue(
            get_cfg("pose_temporal_outlier_zscore", default=3.0)
        )
        self._panels.tracking.chk_enable_confidence_density_map.setChecked(
            get_cfg("enable_confidence_density_map", default=True)
        )
        # Hidden expert knobs: stored on the panel without a UI widget so old
        # presets keep their tuned density-map low-level settings.
        self._panels.tracking._density_gaussian_sigma_scale = float(
            get_cfg(
                "density_gaussian_sigma_scale",
                default=DENSITY_GAUSSIAN_SIGMA_SCALE_CONST,
            )
        )
        self._panels.tracking._density_binarize_threshold = float(
            get_cfg(
                "density_binarize_threshold", default=DENSITY_BINARIZE_THRESHOLD_CONST
            )
        )
        self._panels.tracking._density_downsample_factor = int(
            get_cfg(
                "density_downsample_factor", default=DENSITY_DOWNSAMPLE_FACTOR_CONST
            )
        )
        self._panels.tracking.spin_density_temporal_sigma.setValue(
            get_cfg("density_temporal_sigma", default=2.0)
        )
        self._panels.tracking.spin_density_conservative_factor.setValue(
            get_cfg("density_conservative_factor", default=0.7)
        )
        self._panels.tracking.spin_density_min_duration.setValue(
            int(get_cfg("density_min_frame_duration", default=3))
        )
        self._panels.tracking.spin_density_min_area_bodies.setValue(
            float(get_cfg("density_min_area_bodies", default=0.25))
        )
        self._mw._on_confidence_density_map_toggled(
            self._panels.tracking.chk_enable_confidence_density_map.checkState()
        )
        self._panels.postprocess.spin_max_velocity_zscore.setValue(
            get_cfg("max_velocity_zscore", default=0.0)
        )
        self._panels.postprocess.spin_velocity_zscore_window.setValue(
            get_cfg_time(
                "velocity_zscore_window_seconds",
                "velocity_zscore_window",
                default_seconds=0.33,
            )
        )
        self._panels.postprocess.spin_velocity_zscore_min_vel.setValue(
            get_cfg("velocity_zscore_min_velocity", default=2.0)
        )
        interp_method = get_cfg("interpolation_method", default="None")
        idx = self._panels.postprocess.combo_interpolation_method.findText(
            interp_method, Qt.MatchFixedString
        )
        if idx >= 0:
            self._panels.postprocess.combo_interpolation_method.setCurrentIndex(idx)
        self._panels.postprocess.spin_interpolation_max_gap.setValue(
            get_cfg_time(
                "interpolation_max_gap_seconds",
                "interpolation_max_gap",
                default_seconds=0.33,
            )
        )
        self._panels.postprocess.spin_changepoint_penalty.setValue(
            float(get_cfg("changepoint_penalty", default=3.0))
        )
        self._panels.postprocess.spin_fragment_cnn_weight.setValue(
            float(get_cfg("fragment_cnn_weight", default=0.40))
        )
        self._panels.postprocess.spin_fragment_tag_weight.setValue(
            float(get_cfg("fragment_tag_weight", default=0.15))
        )
        self._panels.postprocess.spin_online_prior_weight.setValue(
            float(get_cfg("online_prior_weight", default=0.25))
        )
        self._panels.postprocess.spin_fragment_length_weight.setValue(
            float(get_cfg("fragment_length_weight", default=0.60))
        )
        self._panels.postprocess.spin_assignment_margin_threshold.setValue(
            float(get_cfg("assignment_margin_threshold", default=0.10))
        )
        self._panels.postprocess.spin_min_fragment_frames.setValue(
            int(get_cfg("min_fragment_frames", default=5))
        )
        self._panels.postprocess.cmb_pelt_model.setCurrentText(
            str(get_cfg("pelt_model", default="rbf"))
        )
        self._panels.postprocess.chk_enable_fragment_scoring.setChecked(
            bool(get_cfg("enable_fragment_scoring", default=True))
        )
        self._panels.postprocess.chk_enable_pelt_splitting.setChecked(
            bool(get_cfg("enable_pelt_splitting", default=False))
        )
        self._panels.postprocess.chk_enable_identity_smoothing.setChecked(
            bool(get_cfg("enable_identity_smoothing", default=True))
        )
        pp = self._panels.postprocess
        pp.chk_identity_evidence_trust.setChecked(
            bool(get_cfg("identity_evidence_trust", default=True))
        )
        pp.spin_identity_trust_isolation_bl.setValue(
            float(get_cfg("identity_trust_isolation_bl", default=1.0))
        )
        pp.spin_fragment_min_absolute_posterior.setValue(
            float(get_cfg("fragment_min_absolute_posterior", default=0.3))
        )
        pp.chk_identity_trust_contact_split.setChecked(
            bool(get_cfg("identity_trust_contact_split", default=True))
        )
        pp.spin_identity_trust_contact_bl.setValue(
            float(get_cfg("identity_trust_contact_bl", default=0.5))
        )
        pp.spin_identity_trust_split_min_log_odds.setValue(
            float(get_cfg("identity_trust_split_min_log_odds", default=8.0))
        )
        pp.chk_identity_trust_label_crowd_fragments.setChecked(
            bool(get_cfg("identity_trust_label_crowd_fragments", default=True))
        )
        pp.spin_identity_max_speed.setValue(
            float(get_cfg("identity_max_speed", default=10.0))
        )
        pp.spin_identity_veto_slack_body.setValue(
            float(get_cfg("identity_veto_slack_body", default=3.0))
        )
        pp.chk_identity_motion_envelope.setChecked(
            bool(get_cfg("identity_motion_envelope", default=True))
        )
        pp.spin_identity_handoff_max_distance_body.setValue(
            float(get_cfg("identity_handoff_max_distance_body", default=2.0))
        )
        pp.spin_identity_handoff_edge_distance_body.setValue(
            float(get_cfg("identity_handoff_edge_distance_body", default=3.0))
        )
        pp.spin_identity_envelope_min_tracks.setValue(
            int(get_cfg("identity_envelope_min_tracks", default=30))
        )
        self._panels.postprocess.spin_heading_flip_max_burst.setValue(
            int(get_cfg("heading_flip_max_burst", default=5))
        )
        self._panels.postprocess.spin_merge_overlap_multiplier.setValue(
            get_cfg("merge_agreement_distance_multiplier", default=0.5)
        )
        self._panels.postprocess.spin_min_overlap_frames.setValue(
            get_cfg("min_overlap_frames", default=5)
        )
        self._panels.postprocess.spin_stitch_max_gap_seconds.setValue(
            float(get_cfg("stitch_max_gap_seconds", default=0.1))
        )
        self._panels.postprocess.spin_stitch_density_tighten_factor.setValue(
            float(get_cfg("stitch_density_tighten_factor", default=0.5))
        )
        self._panels.postprocess.spin_stitch_single_option_margin.setValue(
            float(get_cfg("stitch_single_option_margin", default=0.5))
        )
        self._panels.postprocess.spin_stitch_heading_gate_deg.setValue(
            float(get_cfg("stitch_heading_gate_deg", default=60.0))
        )
        self._panels.postprocess.spin_identity_disagree_min_run.setValue(
            get_cfg("identity_disagree_min_run", default=5)
        )
        self._panels.postprocess.chk_identity_gates_trajectory_structure.setChecked(
            get_cfg("identity_gates_trajectory_structure", default=True)
        )
        self._panels.postprocess.spin_max_bridge_gap_frames.setValue(
            int(get_cfg("max_bridge_gap_frames", default=30))
        )
        self._panels.postprocess.spin_fragment_spatial_veto_threshold.setValue(
            float(get_cfg("fragment_spatial_veto_threshold", default=0.05))
        )
        self._panels.postprocess.spin_fragment_min_support.setValue(
            float(get_cfg("fragment_min_support", default=0.5))
        )

    def _load_config_visualization(self, get_cfg):
        self._panels.postprocess.check_show_labels.setChecked(
            get_cfg("video_show_labels", default=True)
        )
        self._panels.postprocess.check_show_orientation.setChecked(
            get_cfg("video_show_orientation", default=True)
        )
        self._panels.postprocess.check_show_trails.setChecked(
            get_cfg("video_show_trails", default=False)
        )
        self._panels.postprocess.spin_trail_duration.setValue(
            get_cfg("video_trail_duration", default=1.0)
        )
        self._panels.postprocess.spin_marker_size.setValue(
            get_cfg("video_marker_size", default=0.3)
        )
        self._panels.postprocess.spin_text_scale.setValue(
            get_cfg("video_text_scale", default=0.5)
        )
        self._panels.postprocess.spin_arrow_length.setValue(
            get_cfg("video_arrow_length", default=0.7)
        )
        raw_scale = get_cfg("video_output_scale", default=DEFAULT_VIDEO_OUTPUT_SCALE)
        try:
            scale = validate_video_output_scale(raw_scale)
        except ValueError as exc:
            # Never let the spinbox clamp it quietly; keep the default and say so.
            logger.error("%s -- keeping %.2f", exc, DEFAULT_VIDEO_OUTPUT_SCALE)
            scale = DEFAULT_VIDEO_OUTPUT_SCALE
        self._panels.postprocess.spin_video_output_scale.setValue(scale)
        self._panels.postprocess.check_video_show_pose.setChecked(
            get_cfg(
                "video_show_pose",
                default=bool(self._mw.advanced_config.get("video_show_pose", True)),
            )
        )
        pose_color_mode = str(
            get_cfg(
                "video_pose_color_mode",
                default=self._mw.advanced_config.get("video_pose_color_mode", "track"),
            )
        ).strip()
        self._panels.postprocess.combo_video_pose_color_mode.setCurrentIndex(
            0 if pose_color_mode == "track" else 1
        )
        self._panels.postprocess.spin_video_pose_point_radius.setValue(
            int(
                get_cfg(
                    "video_pose_point_radius",
                    default=self._mw.advanced_config.get("video_pose_point_radius", 3),
                )
            )
        )
        self._panels.postprocess.spin_video_pose_point_thickness.setValue(
            int(
                get_cfg(
                    "video_pose_point_thickness",
                    default=self._mw.advanced_config.get(
                        "video_pose_point_thickness", -1
                    ),
                )
            )
        )
        self._panels.postprocess.spin_video_pose_line_thickness.setValue(
            int(
                get_cfg(
                    "video_pose_line_thickness",
                    default=self._mw.advanced_config.get(
                        "video_pose_line_thickness", 2
                    ),
                )
            )
        )
        pose_color = get_cfg(
            "video_pose_color",
            default=self._mw.advanced_config.get("video_pose_color", [255, 255, 255]),
        )
        if isinstance(pose_color, (list, tuple)) and len(pose_color) == 3:
            self._panels.postprocess._video_pose_color = tuple(
                int(max(0, min(255, float(v)))) for v in pose_color
            )
            self._panels.postprocess._update_video_pose_color_button()
        self._mw._sync_video_pose_overlay_controls()
        self._panels.setup.chk_show_circles.setChecked(
            get_cfg("show_track_markers", "show_circles", default=True)
        )
        self._panels.setup.chk_show_orientation.setChecked(
            get_cfg("show_orientation_lines", "show_orientation", default=True)
        )
        self._panels.setup.chk_show_trajectories.setChecked(
            get_cfg("show_trajectory_trails", "show_trajectories", default=True)
        )
        self._panels.setup.chk_show_labels.setChecked(
            get_cfg("show_id_labels", "show_labels", default=True)
        )
        self._panels.setup.chk_show_state.setChecked(
            get_cfg("show_state_text", "show_state", default=True)
        )
        self._panels.setup.spin_traj_hist.setValue(
            get_cfg("trajectory_history_seconds", "traj_history", default=5)
        )
        _debug_mode = bool(get_cfg("debug_mode", default=False))
        self._mw.btn_debug_mode.setChecked(_debug_mode)
        self._mw.config.debug_mode = _debug_mode
        self._mw.slider_zoom.setValue(int(get_cfg("zoom_factor", default=1.0) * 100))

    def _load_config_dataset(self, get_cfg):
        self._panels.dataset.chk_enable_dataset_gen.setChecked(
            get_cfg("enable_dataset_generation", default=False)
        )
        self._panels.dataset.line_dataset_class_name.setText(
            get_cfg(
                "dataset_class_names",
                default=get_cfg("dataset_class_name", default="object"),
            )
        )
        self._panels.dataset.spin_dataset_max_frames.setValue(
            get_cfg("dataset_max_frames", default=100)
        )
        self._panels.dataset.spin_dataset_min_selection_score.setValue(
            get_cfg("dataset_min_selection_score", default=0.0)
        )
        preset_name = get_cfg("dataset_al_preset", default="tracker_default")
        preset_idx = self._panels.dataset.combo_dataset_preset.findText(preset_name)
        self._panels.dataset.combo_dataset_preset.setCurrentIndex(
            preset_idx if preset_idx >= 0 else 0
        )
        # Note: dataset YOLO conf/IOU now in advanced_config.json, not per-video config
        self._panels.dataset.sync_diversity_window_bounds(
            int(getattr(self._mw, "video_total_frames", 0) or 0)
        )
        self._panels.dataset.spin_dataset_diversity_window.setValue(
            get_cfg("dataset_diversity_window", default=-1)
        )
        self._panels.dataset.restore_export_levels(
            get_cfg("dataset_export_levels", default=None)
        )
        dedup_idx = self._panels.dataset.combo_dataset_dedup.findText(
            get_cfg("dataset_dedup_method", default="none")
        )
        self._panels.dataset.combo_dataset_dedup.setCurrentIndex(
            dedup_idx if dedup_idx >= 0 else 0
        )
        self._panels.dataset.spin_dataset_dedup_threshold.setValue(
            get_cfg("dataset_dedup_threshold", default=0)
        )
        self._panels.dataset.chk_dataset_include_context.setChecked(
            get_cfg("dataset_include_context", default=False)
        )
        self._panels.dataset.chk_dataset_probabilistic.setChecked(
            get_cfg("dataset_probabilistic_sampling", default=True)
        )
        self._panels.dataset.chk_metric_low_confidence.setChecked(
            get_cfg("metric_low_confidence", default=True)
        )
        self._panels.dataset.chk_metric_count_mismatch.setChecked(
            get_cfg("metric_count_mismatch", default=True)
        )
        self._panels.dataset.chk_metric_fragmented_detections.setChecked(
            get_cfg("metric_fragmented_detections", default=True)
        )
        self._panels.dataset.chk_metric_crowding.setChecked(
            get_cfg("metric_crowding", default=True)
        )
        self._panels.dataset.chk_metric_high_assignment_cost.setChecked(
            get_cfg("metric_high_assignment_cost", default=True)
        )
        self._panels.dataset.chk_metric_track_loss.setChecked(
            get_cfg("metric_track_loss", default=True)
        )
        self._panels.dataset.chk_metric_high_uncertainty.setChecked(
            get_cfg("metric_high_uncertainty", default=False)
        )
        # NOTE: `refresh_export_levels()` is deliberately NOT called here. It
        # is a derived-UI refresh, not config loading, and running it mid-chain
        # inside the caller's single try/except let any throw in it silently
        # skip `_load_config_individual_analysis` for that video. It is
        # invoked once, last, under its own guard -- see `_load_config`.

    def _load_config_individual_analysis(self, cfg, get_cfg):
        old_method = str(get_cfg("identity_method", default="none_disabled")).lower()
        # Backward compat: rename color_tags_yolo -> cnn_classifier on load
        if old_method == "color_tags_yolo":
            old_method = "cnn_classifier"
        self._panels.identity.g_identity.setChecked(old_method != "none_disabled")
        self._panels.identity._clear_cnn_classifier_rows()
        self._panels.identity.g_apriltags.setChecked(False)

        # --- New format or migrate from old format ---
        _new_cnn_classifiers = get_cfg("cnn_classifiers", default=None)
        if _new_cnn_classifiers is not None:
            # New format: load use_apriltags + cnn_classifiers list
            self._panels.identity.g_apriltags.setChecked(
                bool(get_cfg("use_apriltags", default=False))
            )
            for entry in _new_cnn_classifiers or []:
                row = self._panels.identity._add_cnn_classifier_row()
                row.load_from_config(entry)
        else:
            # Old single-method config: migrate
            if old_method == "apriltags":
                self._panels.identity.g_apriltags.setChecked(True)
            elif old_method in ("cnn_classifier",):
                cnn_model_rel = get_cfg("cnn_classifier_model_path", default="")
                if cnn_model_rel:
                    row = self._panels.identity._add_cnn_classifier_row()
                    row.load_from_config(
                        {
                            "rel_path": cnn_model_rel,
                            "label": get_cfg(
                                "cnn_classifier_label", default="identity"
                            ),
                            "confidence": float(
                                get_cfg("cnn_classifier_confidence", default=0.5)
                            ),
                            "window": int(get_cfg("cnn_classifier_window", default=10)),
                            "unique_identifier": False,
                        }
                    )

        # Identity decoder settings (tracking panel)
        self._panels.tracking.chk_enable_identity_in_tracking.setChecked(
            bool(get_cfg("enable_identity_in_tracking", default=True))
        )
        self._panels.tracking._on_identity_in_tracking_toggled(
            self._panels.tracking.chk_enable_identity_in_tracking.isChecked()
        )
        self._panels.tracking.chk_enable_identity_online_decoder.setChecked(
            bool(get_cfg("enable_identity_online_decoder", default=False))
        )
        self._panels.tracking.spin_identity_weight.setValue(
            float(get_cfg("identity_weight", default=1.0))
        )
        self._panels.tracking.spin_identity_commit_threshold.setValue(
            float(get_cfg("identity_commit_threshold", default=0.85))
        )
        self._panels.tracking.spin_identity_display_threshold.setValue(
            float(get_cfg("identity_display_threshold", default=0.6))
        )
        self._panels.tracking.spin_identity_transition_epsilon.setValue(
            float(get_cfg("identity_transition_epsilon", default=0.02))
        )
        self._panels.tracking.spin_identity_unknown_prior.setValue(
            float(get_cfg("identity_unknown_prior", default=0.05))
        )
        self._panels.tracking.spin_identity_rejoin_threshold.setValue(
            float(get_cfg("identity_rejoin_threshold", default=0.5))
        )
        self._panels.tracking.chk_enable_identity_swap_correction.setChecked(
            bool(get_cfg("enable_identity_swap_correction", default=True))
        )
        self._panels.tracking.spin_identity_swap_min_frames.setValue(
            int(get_cfg("identity_swap_min_frames", default=8))
        )
        apriltag_family = get_cfg("apriltag_family", default="tag36h11")
        idx = self._panels.identity.combo_apriltag_family.findText(apriltag_family)
        self._panels.identity.combo_apriltag_family.setCurrentIndex(max(0, idx))
        self._panels.identity.spin_apriltag_decimate.setValue(
            float(get_cfg("apriltag_decimate", default=1.0))
        )
        self._panels.identity.spin_apriltag_crop_padding.setValue(
            float(get_cfg("apriltag_crop_padding", default=0.0))
        )
        self._panels.identity.line_color_tag_model.setText(
            str(get_cfg("color_tag_model_path", default=""))
        )
        self._panels.identity.spin_color_tag_conf.setValue(
            float(get_cfg("color_tag_confidence", default=0.5))
        )

        self._panels.identity.chk_enable_pose_extractor.setChecked(
            get_cfg("enable_pose_extractor", default=False)
        )
        pose_backend = str(get_cfg("pose_model_type", default="yolo")).strip().upper()
        pose_backend_idx = self._panels.identity.combo_pose_model_type.findText(
            pose_backend, Qt.MatchFixedString
        )
        if pose_backend_idx >= 0:
            self._panels.identity.combo_pose_model_type.setCurrentIndex(
                pose_backend_idx
            )
        yolo_pose_model = str(get_cfg("pose_yolo_model_dir", default="")).strip()
        sleap_pose_model = str(get_cfg("pose_sleap_model_dir", default="")).strip()
        legacy_pose_model = str(get_cfg("pose_model_dir", default="")).strip()
        if not yolo_pose_model and pose_backend.lower() == "yolo":
            yolo_pose_model = legacy_pose_model
        if not sleap_pose_model and pose_backend.lower() == "sleap":
            sleap_pose_model = legacy_pose_model
        vitpose_pose_model = str(get_cfg("pose_vitpose_model_dir", default="")).strip()
        if not vitpose_pose_model and pose_backend.lower() == "vitpose":
            vitpose_pose_model = legacy_pose_model
        self._mw._set_pose_model_path_for_backend(yolo_pose_model, backend="yolo")
        self._mw._set_pose_model_path_for_backend(sleap_pose_model, backend="sleap")
        self._mw._set_pose_model_path_for_backend(vitpose_pose_model, backend="vitpose")
        active_backend = (
            self._panels.identity.combo_pose_model_type.currentText().strip().lower()
        )
        self._mw._refresh_pose_model_combo(
            preferred_model_path=self._mw._pose_model_path_for_backend(active_backend)
        )
        # Pose runtime is fully derived from Compute tier (spec §2/§5.2) — any
        # legacy per-preset "pose_runtime_flavor" value is ignored on load.
        self._panels.identity.spin_pose_min_kpt_conf_valid.setValue(
            get_cfg("pose_min_kpt_conf_valid", default=0.2)
        )
        self._panels.identity.line_pose_skeleton_file.setText(
            get_cfg("pose_skeleton_file", default="")
        )
        self._panels.identity._refresh_pose_direction_keypoint_lists()
        pose_group_lists = (
            self._panels.identity.list_pose_ignore_keypoints,
            self._panels.identity.list_pose_direction_anterior,
            self._panels.identity.list_pose_direction_posterior,
        )
        for list_widget in pose_group_lists:
            list_widget.blockSignals(True)
            list_widget.clearSelection()
        ignore_kpts = get_cfg("pose_ignore_keypoints", default=[])
        self._mw._set_pose_group_selection(
            self._panels.identity.list_pose_ignore_keypoints, ignore_kpts
        )
        ant_kpts = get_cfg("pose_direction_anterior_keypoints", default=[])
        self._mw._set_pose_group_selection(
            self._panels.identity.list_pose_direction_anterior, ant_kpts
        )
        post_kpts = get_cfg("pose_direction_posterior_keypoints", default=[])
        self._mw._set_pose_group_selection(
            self._panels.identity.list_pose_direction_posterior, post_kpts
        )
        for list_widget in pose_group_lists:
            list_widget.blockSignals(False)
        self._mw._apply_pose_keypoint_selection_constraints("ignore")
        self._mw.advanced_config["pose_sleap_env"] = str(
            get_cfg("pose_sleap_env", default="sleap")
        )
        self._panels.identity._refresh_pose_sleap_envs()
        shared_pose_batch = int(
            get_cfg(
                "pose_batch_size",
                default=get_cfg(
                    "pose_yolo_batch",
                    default=get_cfg("pose_sleap_batch", default=4),
                ),
            )
        )
        self._panels.identity.spin_pose_batch.setValue(shared_pose_batch)
        self._panels.identity._sync_realtime_individual_batch_ui()

        self._panels.dataset.chk_suppress_foreign_obb_individual_dataset.setChecked(
            get_cfg(
                "suppress_foreign_obb_individual_dataset",
                "suppress_foreign_obb_dataset",
                default=False,
            )
        )
        self._panels.dataset.chk_suppress_foreign_obb_oriented_videos.setChecked(
            get_cfg(
                "suppress_foreign_obb_oriented_videos",
                "suppress_foreign_obb_dataset",
                default=False,
            )
        )
        realtime_mode = bool(
            get_cfg(
                "realtime_tracking_mode",
                default=(
                    str(get_cfg("tracking_workflow_mode", default="non_realtime"))
                    .strip()
                    .lower()
                    == "realtime"
                ),
            )
        )
        self._panels.setup.chk_realtime_mode.setChecked(realtime_mode)
        self._panels.dataset.chk_enable_individual_dataset.setChecked(
            get_cfg(
                "export_final_canonical_images",
                "enable_individual_image_save",
                "enable_individual_dataset",
                default=False,
            )
        )
        self._panels.dataset.chk_generate_individual_track_videos.setChecked(
            get_cfg(
                "final_media_export_videos_enabled",
                "generate_oriented_track_videos",
                default=False,
            )
        )
        self._panels.dataset.chk_fix_oriented_video_direction_flips.setChecked(
            get_cfg(
                "final_media_export_fix_direction_flips",
                "fix_oriented_video_direction_flips",
                default=False,
            )
        )
        self._panels.dataset.spin_oriented_video_heading_flip_burst.setValue(
            get_cfg(
                "final_media_export_heading_flip_burst",
                "oriented_video_heading_flip_burst",
                default=5,
            )
        )
        self._panels.dataset.chk_enable_oriented_video_affine_stabilization.setChecked(
            get_cfg(
                "final_media_export_enable_affine_stabilization",
                "enable_oriented_video_affine_stabilization",
                default=False,
            )
        )
        self._panels.dataset.spin_oriented_video_stabilization_window.setValue(
            get_cfg(
                "final_media_export_stabilization_window",
                "oriented_video_stabilization_window",
                default=5,
            )
        )
        self._panels.dataset.spin_oriented_video_scale.setValue(
            float(get_cfg("final_media_export_video_scale", default=1.0))
        )
        self._panels.dataset.chk_oriented_video_show_pose.setChecked(
            bool(get_cfg("final_media_export_show_pose", default=False))
        )
        self._panels.dataset.combo_oriented_video_pose_color_mode.setCurrentIndex(
            0
            if str(
                get_cfg("final_media_export_pose_color_mode", default="track")
            ).lower()
            == "track"
            else 1
        )
        self._panels.dataset.spin_oriented_video_pose_point_radius.setValue(
            int(get_cfg("final_media_export_pose_point_radius", default=3))
        )
        self._panels.dataset.spin_oriented_video_pose_point_thickness.setValue(
            int(get_cfg("final_media_export_pose_point_thickness", default=-1))
        )
        self._panels.dataset.spin_oriented_video_pose_line_thickness.setValue(
            int(get_cfg("final_media_export_pose_line_thickness", default=2))
        )
        _oriented_pose_color = get_cfg(
            "final_media_export_pose_color", default=[255, 255, 255]
        )
        if (
            isinstance(_oriented_pose_color, (list, tuple))
            and len(_oriented_pose_color) == 3
        ):
            self._panels.dataset._oriented_video_pose_color = tuple(
                int(max(0, min(255, float(v)))) for v in _oriented_pose_color
            )
            self._panels.dataset._update_oriented_video_pose_color_button()
        self._panels.dataset._sync_oriented_video_pose_controls()
        format_text = get_cfg("individual_output_format", default="png").upper()
        format_idx = self._panels.dataset.combo_individual_format.findText(format_text)
        if format_idx >= 0:
            self._panels.dataset.combo_individual_format.setCurrentIndex(format_idx)
        self._panels.dataset.spin_individual_interval.setValue(
            get_cfg("individual_save_interval", default=1)
        )
        self._panels.identity.chk_individual_interpolate.setChecked(
            get_cfg("individual_interpolate_occlusions", default=True)
        )
        # Load background color
        bg_color = get_cfg("individual_background_color", default=[0, 0, 0])
        if isinstance(bg_color, (list, tuple)) and len(bg_color) == 3:
            self._panels.identity._background_color = tuple(bg_color)
        self._mw._update_background_color_button()
        self._panels.identity.chk_suppress_foreign_obb.setChecked(
            get_cfg("suppress_foreign_obb_regions", default=True)
        )
        self._mw._sync_individual_analysis_mode_ui()

        # === ROI ===
        # ONE animal-count control (user decision, task-8 fix round 1):
        # "Animals per arena" IS spin_max_targets, already loaded by
        # _load_config_core_tracking above from cfg["max_targets"]. There is
        # no separate `animals_per_arena` config key to restore -- syncing
        # self._mw.config.animals_per_arena and the derived-total label just
        # needs the now-current spin_max_targets value plus the roi_shapes
        # about to be loaded below.
        self._mw.roi_shapes = cfg.get("roi_shapes", [])
        # Resume arena assignment from the highest id already used (includes
        # and excludes), so newly drawn shapes on a reloaded multi-arena project
        # join the last existing arena (not a fresh one) until the user presses
        # "New Arena" -- matching the in-session behavior rather than
        # collapsing back into arena 0.
        used_arena_ids = [int(s.get("arena_id", 0)) for s in self._mw.roi_shapes]
        self._mw._session_orch.current_arena_id = (
            max(used_arena_ids) if used_arena_ids else 0
        )
        self._mw._update_animals_per_arena_total_label()
        if self._mw.roi_shapes:
            # Regenerate the combined mask from loaded shapes
            # Need to get video frame dimensions first
            video_path = cfg.get("file_path", "")
            if video_path and os.path.exists(video_path):
                cap = cv2.VideoCapture(video_path)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret:
                        fh, fw = frame.shape[:2]
                        self._mw._generate_combined_roi_mask(fh, fw)
                        num_shapes = len(self._mw.roi_shapes)
                        shape_summary = ", ".join(
                            [s["type"] for s in self._mw.roi_shapes]
                        )
                        self._mw.roi_status_label.setText(
                            f"Loaded ROI: {num_shapes} shape(s) ({shape_summary})"
                        )
                        self._panels.arena.set_shapes(self._mw.roi_shapes)
                        self._panels.arena.mark_hand_drawn()
                        self._panels.arena.set_frame_size(fw, fh)
                        self._mw._session_orch.update_roi_preview()
                        self._panels.arena.open_in_done_state_if_shapes_exist()
                        logger.info(f"Loaded {num_shapes} ROI shapes from config")
                    cap.release()
            else:
                # Video not available yet, just store shapes for later
                logger.info(
                    f"Loaded {len(self._mw.roi_shapes)} ROI shapes (mask will be generated when video loads)"
                )

    def _atomic_json_write(self, cfg, path):
        """Write a JSON config atomically. Returns (success, error_message)."""
        import tempfile as _tempfile

        tmp_path = None
        try:
            with _tempfile.NamedTemporaryFile(
                mode="w",
                dir=os.path.dirname(path),
                delete=False,
                suffix=".tmp",
            ) as tmp:
                json.dump(cfg, tmp, indent=2)
                tmp_path = tmp.name
            os.replace(tmp_path, path)
            return True, ""
        except Exception as e:
            if tmp_path:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            return False, str(e)

    def _resolve_config_save_path(self, prompt_if_exists):
        """Determine the config file save path, prompting the user if needed."""
        video_path = self._panels.setup.file_line.text()
        default_path = (
            _get_video_config_path(video_path) if video_path else CONFIG_FILENAME
        )

        if default_path and os.path.exists(default_path) and prompt_if_exists:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Question)
            msg.setWindowTitle("Configuration File Exists")
            msg.setText(
                f"A configuration file already exists:\n{os.path.basename(default_path)}"
            )
            msg.setInformativeText(
                "Do you want to replace it or save to a different location?"
            )
            replace_btn = msg.addButton("Replace Existing", QMessageBox.AcceptRole)
            save_as_btn = msg.addButton("Save As...", QMessageBox.ActionRole)
            msg.addButton(QMessageBox.Cancel)
            msg.setDefaultButton(replace_btn)
            msg.exec()
            clicked = msg.clickedButton()
            if clicked == replace_btn:
                return default_path
            if clicked == save_as_btn:
                path, _ = QFileDialog.getSaveFileName(
                    self, "Save Configuration As", default_path, "JSON Files (*.json)"
                )
                return path or None
            return None

        if default_path:
            return default_path
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Configuration", CONFIG_FILENAME, "JSON Files (*.json)"
        )
        return path or None

    def build_config_dict(
        self,
        preset_mode: bool = False,
        preset_name: object = None,
        preset_description: object = None,
    ) -> dict:
        """Assemble the config dict from current widget state.

        Pure: touches no filesystem and shows no dialog.

        Args:
            preset_mode: If True, skip video paths, device settings, and ROI data (for organism presets)
            preset_name: Name for the preset (only used in preset_mode)
            preset_description: Description for the preset (only used in preset_mode)

        Returns:
            dict: the assembled config dict.
        """
        from hydra_suite.core.inference.model_paths import (
            get_yolo_model_metadata,
            make_model_path_relative,
            make_pose_model_path_relative,
        )

        self._mw._commit_pending_setup_edits()

        yolo_mode = (
            "sequential"
            if self._panels.detection.combo_yolo_obb_mode.currentIndex() == 1
            else "direct"
        )
        yolo_direct_path = self._mw._get_selected_yolo_model_path()
        yolo_detect_path = self._mw._get_selected_yolo_detect_model_path()
        yolo_crop_obb_path = self._mw._get_selected_yolo_crop_obb_model_path()
        yolo_headtail_path = (
            self._panels.identity._get_configured_yolo_headtail_model_path()
        )
        yolo_path = yolo_direct_path if yolo_mode == "direct" else yolo_crop_obb_path
        yolo_cls = (
            [
                int(x.strip())
                for x in self._panels.detection.line_yolo_classes.text().split(",")
            ]
            if self._panels.detection.line_yolo_classes.text().strip()
            else None
        )

        cfg = {}

        # === PRESET METADATA ===
        # Add name and description when saving as preset
        if preset_mode:
            cfg.update(
                {
                    "preset_name": preset_name or "Custom",
                    "description": preset_description or "User-defined custom preset",
                }
            )

        # === FILE MANAGEMENT ===
        # Skip file paths when saving as preset
        if not preset_mode:
            cfg.update(
                {
                    "file_path": self._panels.setup.file_line.text(),
                    "csv_path": self._panels.setup.csv_line.text(),
                    "video_output_enabled": self._panels.postprocess.check_video_output.isChecked(),
                    "video_output_path": self._panels.postprocess.video_out_line.text(),
                    # Video-specific reference parameters
                    "fps": self._panels.setup.spin_fps.value(),
                    "reference_body_size": self._panels.detection.spin_reference_body_size.value(),
                    # Frame range
                    "start_frame": (
                        self._panels.setup.spin_start_frame.value()
                        if self._panels.setup.spin_start_frame.isEnabled()
                        else 0
                    ),
                    "end_frame": (
                        self._panels.setup.spin_end_frame.value()
                        if self._panels.setup.spin_end_frame.isEnabled()
                        else None
                    ),
                }
            )

        resolved_obb = self._mw._resolved_obb_backend()

        cfg.update(
            {
                # === SYSTEM PERFORMANCE ===
                "resize_factor": self._panels.setup.spin_resize.value(),
                "use_cached_detections": self._panels.setup.chk_use_cached_detections.isChecked(),
                "apply_tuned_inference": self._mw.config.apply_tuned_inference,
                "inference_autotune_manual_fields": list(
                    self._mw.config.inference_autotune_manual_fields
                ),
                "inference_autotune_budget_seconds": float(
                    self._mw.config.inference_autotune_budget_seconds
                ),
                "visualization_free_mode": self._panels.setup.is_visualization_free(),
                "prompt_open_refinekit_on_tracking_complete": self._panels.postprocess.chk_prompt_open_refinekit.isChecked(),
                # === DETECTION STRATEGY ===
                "detection_method": (
                    "background_subtraction"
                    if self._panels.detection.combo_detection_method.currentIndex() == 0
                    else "yolo_obb"
                ),
                # === SIZE FILTERING ===
                "enable_size_filtering": self._panels.detection.chk_size_filtering.isChecked(),
                "min_object_size_multiplier": self._panels.detection.spin_min_object_size.value(),
                "max_object_size_multiplier": self._panels.detection.spin_max_object_size.value(),
                # === IMAGE ENHANCEMENT ===
                "brightness": self._panels.detection.slider_brightness.value(),
                "contrast": self._panels.detection.slider_contrast.value() / 100.0,
                "gamma": self._panels.detection.slider_gamma.value() / 100.0,
                "dark_on_light_background": self._panels.detection.chk_dark_on_light.isChecked(),
                # === BACKGROUND SUBTRACTION ===
                "background_prime_seconds": self._panels.detection.spin_bg_prime.value(),
                "enable_adaptive_background": self._panels.detection.chk_adaptive_bg.isChecked(),
                "background_learning_rate": self._panels.detection.spin_bg_learning.value(),
                "subtraction_threshold": self._panels.detection.spin_threshold.value(),
                # === LIGHTING STABILIZATION ===
                "enable_lighting_stabilization": self._panels.detection.chk_lighting_stab.isChecked(),
                "lighting_smooth_factor": self._panels.detection.spin_lighting_smooth.value(),
                "lighting_median_window": self._panels.detection.spin_lighting_median.value(),
                # === MORPHOLOGY & NOISE ===
                "morph_kernel_size": self._panels.detection.spin_morph_size.value(),
                "min_contour_area": self._panels.detection.spin_min_contour.value(),
                "max_contour_multiplier": self._panels.detection.spin_max_contour_multiplier.value(),
                # === ADVANCED SEPARATION ===
                "enable_conservative_split": self._panels.detection.chk_conservative_split.isChecked(),
                "conservative_kernel_size": self._panels.detection.spin_conservative_kernel.value(),
                "conservative_erode_iterations": self._panels.detection.spin_conservative_erode.value(),
                "enable_additional_dilation": self._panels.detection.chk_additional_dilation.isChecked(),
                "dilation_kernel_size": self._panels.detection.spin_dilation_kernel_size.value(),
                "dilation_iterations": self._panels.detection.spin_dilation_iterations.value(),
                # === YOLO CONFIGURATION ===
                # Store relative path if model is in archive, otherwise absolute
                "yolo_model_path": make_model_path_relative(yolo_path),
                "yolo_obb_mode": yolo_mode,
                "yolo_obb_direct_task": ["obb", "detect", "segment"][
                    self._panels.detection.combo_yolo_direct_task.currentIndex()
                ],
                "yolo_fixed_angle_deg": self._panels.detection.spin_yolo_fixed_angle.value(),
                "slice_enabled": self._panels.detection.chk_slice_enabled.isChecked(),
                "slice_geometry_mode": self._panels.detection.combo_slice_geometry.currentData(),
                "slice_profile_id": str(
                    self._mw.advanced_config.get("slice_profile_id", "") or ""
                ),
                "slice_profile_settings": self._slice_profile_settings_snapshot(),
                "yolo_obb_direct_model_path": make_model_path_relative(
                    yolo_direct_path
                ),
                "yolo_detect_model_path": make_model_path_relative(yolo_detect_path),
                "yolo_crop_obb_model_path": make_model_path_relative(
                    yolo_crop_obb_path
                ),
                "yolo_headtail_model_path": make_model_path_relative(
                    yolo_headtail_path
                ),
                "enable_headtail_orientation": self._panels.identity.g_headtail.isChecked(),
                "pose_overrides_headtail": self._panels.identity.chk_pose_overrides_headtail.isChecked(),
                "yolo_seq_crop_pad_ratio": self._panels.detection.spin_yolo_seq_crop_pad.value(),
                "yolo_seq_min_crop_size_px": self._panels.detection.spin_yolo_seq_min_crop_px.value(),
                "yolo_seq_enforce_square_crop": self._panels.detection.chk_yolo_seq_square_crop.isChecked(),
                "yolo_seq_stage2_imgsz": self._panels.detection.spin_yolo_seq_stage2_imgsz.value(),
                "yolo_seq_individual_batch_size": self._panels.detection.spin_yolo_seq_individual_batch_size.value(),
                "yolo_seq_stage2_pow2_pad": self._panels.detection.chk_yolo_seq_stage2_pow2_pad.isChecked(),
                "yolo_seq_detect_conf_threshold": self._panels.detection.spin_yolo_seq_detect_conf.value(),
                "yolo_headtail_conf_threshold": self._panels.identity.spin_yolo_headtail_conf.value(),
                "yolo_headtail_detect_conf_threshold": self._panels.identity.spin_yolo_headtail_detect_conf.value(),
                "headtail_batch_size": self._panels.identity.spin_headtail_batch.value(),
                "reference_aspect_ratio": self._panels.detection.spin_reference_aspect_ratio.value(),
                "canonical_margin": self._panels.detection.spin_canonical_margin.value(),
                "enable_aspect_ratio_filtering": self._panels.detection.chk_enable_aspect_ratio_filtering.isChecked(),
                "min_aspect_ratio_multiplier": self._panels.detection.spin_min_ar_multiplier.value(),
                "max_aspect_ratio_multiplier": self._panels.detection.spin_max_ar_multiplier.value(),
                "yolo_confidence_threshold": self._panels.detection.spin_yolo_confidence.value(),
                "yolo_iou_threshold": self._panels.detection.spin_yolo_iou.value(),
                "use_custom_obb_iou_filtering": self._panels.detection.chk_use_custom_obb_iou.isChecked(),
                "yolo_target_classes": yolo_cls,
            }
        )
        yolo_meta = get_yolo_model_metadata(yolo_path) or {}
        if yolo_meta:
            cfg["yolo_model_size"] = yolo_meta.get("size", "")
            cfg["yolo_model_species"] = yolo_meta.get("species", "")
            cfg["yolo_model_info"] = yolo_meta.get("model_info", "")
            cfg["yolo_model_added_at"] = yolo_meta.get("added_at", "")

        role_models = {
            "yolo_obb_direct": yolo_direct_path,
            "yolo_seq_detect": yolo_detect_path,
            "yolo_seq_crop_obb": yolo_crop_obb_path,
            "yolo_headtail": yolo_headtail_path,
        }
        for role_key, model_path in role_models.items():
            if not model_path:
                continue
            role_meta = get_yolo_model_metadata(model_path) or {}
            if not role_meta:
                continue
            cfg[f"{role_key}_model_size"] = role_meta.get("size", "")
            cfg[f"{role_key}_model_species"] = role_meta.get("species", "")
            cfg[f"{role_key}_model_info"] = role_meta.get("model_info", "")
            cfg[f"{role_key}_model_added_at"] = role_meta.get("added_at", "")
            cfg[f"{role_key}_task_family"] = role_meta.get("task_family", "")
            cfg[f"{role_key}_usage_role"] = role_meta.get("usage_role", "")

        # === COMPUTE RUNTIME ===
        runtime_detection = legacy_detection_runtime_fields(resolved_obb)
        cfg["runtime_tier"] = self._mw._selected_runtime_tier()
        # Keep legacy fields writable for backward compatibility.
        if not preset_mode:
            cfg["yolo_device"] = runtime_detection["yolo_device"]

        # Solver auto-pick must see the DERIVED total slot count
        # (n_arenas * animals_per_arena), not the per-arena spinbox value --
        # otherwise a many-arena session with few animals per arena
        # auto-picks as though tracking only that per-arena count, while the
        # engine actually allocates n_arenas * that many slots. Uses the
        # same n_arenas_from_shapes the save gate uses, so there is one
        # definition of arena count in this file.
        _derived_total_targets = (
            n_arenas_from_shapes(self._mw.roi_shapes)
            * self._panels.setup.spin_max_targets.value()
        )

        cfg.update(
            {
                # Detection frame batching (drives InferenceConfig.detection_batch_size)
                "detection_batch_size": self._panels.detection.spin_detection_batch_size.value(),
                # TensorRT: derived from the selected runtime, retained for
                # legacy config round-tripping and the engine-cache key.
                "enable_tensorrt": runtime_detection["enable_tensorrt"],
                "tensorrt_max_batch_size": resolve_tensorrt_max_batch_size(
                    detection_batch_size=self._panels.detection.spin_detection_batch_size.value(),
                    fixed_runtime=self._mw._runtime_requires_fixed_yolo_batch(
                        resolved_obb
                    ),
                ),
                # === CORE TRACKING ===
                "max_targets": self._panels.setup.spin_max_targets.value(),
                "max_assignment_distance_multiplier": self._panels.tracking.spin_max_dist.value(),
                "enable_backward_tracking": self._panels.tracking.chk_enable_backward.isChecked(),
                # === KALMAN FILTER ===
                "kalman_process_noise": self._panels.tracking.spin_kalman_noise.value(),
                "kalman_measurement_noise": self._panels.tracking.spin_kalman_meas.value(),
                "kalman_velocity_damping": self._panels.tracking.spin_kalman_damping.value(),
                "kalman_maturity_age_seconds": self._panels.tracking.spin_kalman_maturity_age.value(),
                "kalman_initial_velocity_retention": self._panels.tracking.spin_kalman_initial_velocity_retention.value(),
                "kalman_max_velocity_multiplier": self._panels.tracking.spin_kalman_max_velocity.value(),
                "kalman_longitudinal_noise_multiplier": self._panels.tracking.spin_kalman_longitudinal_noise.value(),
                "kalman_lateral_noise_multiplier": self._panels.tracking._kalman_lateral_noise_multiplier,
                # === COST FUNCTION WEIGHTS ===
                "weight_position": self._panels.tracking.spin_Wp.value(),
                "weight_orientation": self._panels.tracking.spin_Wo.value(),
                "weight_area": self._panels.tracking.spin_Wa.value(),
                "weight_aspect_ratio": self._panels.tracking.spin_Wasp.value(),
                "pose_valid_orientation_scale": 0.15,
                "use_mahalanobis_distance": self._panels.tracking.chk_use_mahal.isChecked(),
                # === ASSIGNMENT ALGORITHM ===
                # Solver flags: respect saved override, else auto-pick from
                # the DERIVED total slot count (see _derived_total_targets
                # above), not the per-arena spinbox value.
                "enable_greedy_assignment": _resolve_solver_flags(
                    self._panels.tracking,
                    _derived_total_targets,
                )[0],
                "enable_spatial_optimization": _resolve_solver_flags(
                    self._panels.tracking,
                    _derived_total_targets,
                )[1],
                "association_stage1_motion_gate_multiplier": self._panels.tracking.spin_assoc_gate_multiplier.value(),
                "association_stage1_max_area_ratio": self._panels.tracking.spin_assoc_max_area_ratio.value(),
                "association_stage1_max_aspect_diff": self._panels.tracking.spin_assoc_max_aspect_diff.value(),
                "enable_pose_rejection": self._panels.tracking.chk_enable_pose_rejection.isChecked(),
                "pose_rejection_threshold": self._panels.tracking._pose_rejection_threshold,
                "pose_rejection_min_visibility": self._panels.tracking._pose_rejection_min_visibility,
                "track_feature_ema_alpha": self._panels.tracking.spin_track_feature_ema_alpha.value(),
                "association_high_confidence_threshold": self._panels.tracking.spin_assoc_high_conf_threshold.value(),
                # === ORIENTATION & MOTION ===
                "velocity_threshold": self._panels.tracking.spin_velocity.value(),
                "enable_instant_flip": self._panels.tracking.chk_instant_flip.isChecked(),
                "max_orientation_delta_stopped": self._panels.tracking.spin_max_orient.value(),
                # === TRACK LIFECYCLE ===
                "lost_threshold_seconds": self._panels.tracking.spin_lost_thresh.value(),
                "min_respawn_distance_multiplier": self._panels.tracking.spin_min_respawn_distance.value(),
                "min_detections_to_start_seconds": self._panels.tracking._min_detections_to_start_seconds,
                "min_detect_seconds": self._panels.tracking.spin_min_detect.value(),
                # === POST-PROCESSING ===
                "enable_postprocessing": self._panels.postprocess.enable_postprocessing.isChecked(),
                "identity_postprocess_mode": self._panels.postprocess.cmb_identity_postprocess_mode.currentText(),
                "min_trajectory_length_seconds": self._panels.postprocess.spin_min_trajectory_length.value(),
                "max_velocity_break": self._panels.postprocess.spin_max_velocity_break.value(),
                "max_occlusion_gap_seconds": self._panels.postprocess.spin_max_occlusion_gap.value(),
                "enable_tracklet_relinking": self._panels.postprocess.chk_enable_tracklet_relinking.isChecked(),
                "relink_pose_max_distance": self._panels.postprocess.spin_relink_pose_max_distance.value(),
                "pose_export_min_valid_fraction": self._panels.postprocess.spin_pose_export_min_valid_fraction.value(),
                "pose_export_min_valid_keypoints": self._panels.postprocess.spin_pose_export_min_valid_keypoints.value(),
                "relink_min_pose_quality": self._panels.postprocess.spin_relink_min_pose_quality.value(),
                "pose_postproc_max_gap": self._panels.postprocess.spin_pose_postproc_max_gap.value(),
                "pose_temporal_outlier_zscore": self._panels.postprocess.spin_pose_temporal_outlier_zscore.value(),
                "enable_confidence_density_map": self._panels.tracking.chk_enable_confidence_density_map.isChecked(),
                "density_gaussian_sigma_scale": self._panels.tracking._density_gaussian_sigma_scale,
                "density_temporal_sigma": self._panels.tracking.spin_density_temporal_sigma.value(),
                "density_binarize_threshold": self._panels.tracking._density_binarize_threshold,
                "density_conservative_factor": self._panels.tracking.spin_density_conservative_factor.value(),
                "density_min_frame_duration": self._panels.tracking.spin_density_min_duration.value(),
                "density_min_area_bodies": self._panels.tracking.spin_density_min_area_bodies.value(),
                "density_downsample_factor": self._panels.tracking._density_downsample_factor,
                "max_velocity_zscore": self._panels.postprocess.spin_max_velocity_zscore.value(),
                "velocity_zscore_window_seconds": self._panels.postprocess.spin_velocity_zscore_window.value(),
                "velocity_zscore_min_velocity": self._panels.postprocess.spin_velocity_zscore_min_vel.value(),
                "interpolation_method": self._panels.postprocess.combo_interpolation_method.currentText(),
                "interpolation_max_gap_seconds": self._panels.postprocess.spin_interpolation_max_gap.value(),
                "changepoint_penalty": self._panels.postprocess.spin_changepoint_penalty.value(),
                "fragment_cnn_weight": self._panels.postprocess.spin_fragment_cnn_weight.value(),
                "fragment_tag_weight": self._panels.postprocess.spin_fragment_tag_weight.value(),
                "online_prior_weight": self._panels.postprocess.spin_online_prior_weight.value(),
                "fragment_length_weight": self._panels.postprocess.spin_fragment_length_weight.value(),
                "assignment_margin_threshold": self._panels.postprocess.spin_assignment_margin_threshold.value(),
                "min_fragment_frames": self._panels.postprocess.spin_min_fragment_frames.value(),
                "pelt_model": self._panels.postprocess.cmb_pelt_model.currentText(),
                "enable_fragment_scoring": self._panels.postprocess.chk_enable_fragment_scoring.isChecked(),
                "enable_pelt_splitting": self._panels.postprocess.chk_enable_pelt_splitting.isChecked(),
                "enable_identity_smoothing": self._panels.postprocess.chk_enable_identity_smoothing.isChecked(),
                "identity_evidence_trust": self._panels.postprocess.chk_identity_evidence_trust.isChecked(),
                "identity_trust_isolation_bl": self._panels.postprocess.spin_identity_trust_isolation_bl.value(),
                "fragment_min_absolute_posterior": self._panels.postprocess.spin_fragment_min_absolute_posterior.value(),
                "identity_trust_contact_split": self._panels.postprocess.chk_identity_trust_contact_split.isChecked(),
                "identity_trust_contact_bl": self._panels.postprocess.spin_identity_trust_contact_bl.value(),
                "identity_trust_split_min_log_odds": self._panels.postprocess.spin_identity_trust_split_min_log_odds.value(),
                "identity_trust_label_crowd_fragments": self._panels.postprocess.chk_identity_trust_label_crowd_fragments.isChecked(),
                "identity_max_speed": self._panels.postprocess.spin_identity_max_speed.value(),
                "identity_veto_slack_body": self._panels.postprocess.spin_identity_veto_slack_body.value(),
                "identity_motion_envelope": self._panels.postprocess.chk_identity_motion_envelope.isChecked(),
                "identity_envelope_min_tracks": self._panels.postprocess.spin_identity_envelope_min_tracks.value(),
                "identity_handoff_max_distance_body": self._panels.postprocess.spin_identity_handoff_max_distance_body.value(),
                "identity_handoff_edge_distance_body": self._panels.postprocess.spin_identity_handoff_edge_distance_body.value(),
                "heading_flip_max_burst": self._panels.postprocess.spin_heading_flip_max_burst.value(),
                # === TRAJECTORY MERGING (Conservative Strategy) ===
                # Agreement distance and min overlap frames for conservative merging
                "merge_agreement_distance_multiplier": self._panels.postprocess.spin_merge_overlap_multiplier.value(),
                "min_overlap_frames": self._panels.postprocess.spin_min_overlap_frames.value(),
                "stitch_max_gap_seconds": self._panels.postprocess.spin_stitch_max_gap_seconds.value(),
                "stitch_density_tighten_factor": self._panels.postprocess.spin_stitch_density_tighten_factor.value(),
                "stitch_single_option_margin": self._panels.postprocess.spin_stitch_single_option_margin.value(),
                "stitch_heading_gate_deg": self._panels.postprocess.spin_stitch_heading_gate_deg.value(),
                "identity_disagree_min_run": self._panels.postprocess.spin_identity_disagree_min_run.value(),
                "identity_gates_trajectory_structure": self._panels.postprocess.chk_identity_gates_trajectory_structure.isChecked(),
                "max_bridge_gap_frames": self._panels.postprocess.spin_max_bridge_gap_frames.value(),
                "fragment_spatial_veto_threshold": self._panels.postprocess.spin_fragment_spatial_veto_threshold.value(),
                "fragment_min_support": self._panels.postprocess.spin_fragment_min_support.value(),
                # === VIDEO VISUALIZATION ===
                "video_show_labels": self._panels.postprocess.check_show_labels.isChecked(),
                "video_show_orientation": self._panels.postprocess.check_show_orientation.isChecked(),
                "video_show_trails": self._panels.postprocess.check_show_trails.isChecked(),
                "video_trail_duration": self._panels.postprocess.spin_trail_duration.value(),
                "video_marker_size": self._panels.postprocess.spin_marker_size.value(),
                "video_text_scale": self._panels.postprocess.spin_text_scale.value(),
                "video_arrow_length": self._panels.postprocess.spin_arrow_length.value(),
                "video_output_scale": self._panels.postprocess.spin_video_output_scale.value(),
                "video_show_pose": self._panels.postprocess.check_video_show_pose.isChecked(),
                "video_pose_color_mode": (
                    "track"
                    if self._panels.postprocess.combo_video_pose_color_mode.currentIndex()
                    == 0
                    else "fixed"
                ),
                "video_pose_color": [
                    int(self._panels.postprocess._video_pose_color[0]),
                    int(self._panels.postprocess._video_pose_color[1]),
                    int(self._panels.postprocess._video_pose_color[2]),
                ],
                "video_pose_point_radius": self._panels.postprocess.spin_video_pose_point_radius.value(),
                "video_pose_point_thickness": self._panels.postprocess.spin_video_pose_point_thickness.value(),
                "video_pose_line_thickness": self._panels.postprocess.spin_video_pose_line_thickness.value(),
                # === VISUALIZATION OVERLAYS ===
                "show_track_markers": self._panels.setup.chk_show_circles.isChecked(),
                "show_orientation_lines": self._panels.setup.chk_show_orientation.isChecked(),
                "show_trajectory_trails": self._panels.setup.chk_show_trajectories.isChecked(),
                "show_id_labels": self._panels.setup.chk_show_labels.isChecked(),
                "show_state_text": self._panels.setup.chk_show_state.isChecked(),
                "trajectory_history_seconds": self._panels.setup.spin_traj_hist.value(),
                "debug_mode": self._mw.btn_debug_mode.isChecked(),
                "zoom_factor": self._mw.slider_zoom.value() / 100.0,
            }
        )

        # === ROI ===
        # Skip ROI when saving as preset
        if not preset_mode:
            cfg["roi_shapes"] = self._mw.roi_shapes
            # ONE animal-count control (user decision, task-8 fix round 1):
            # "Animals per arena" IS spin_max_targets -- read it directly
            # here rather than through self._mw.config.animals_per_arena, so
            # this write can never go stale relative to the live widget.
            # Only emit an explicit override once more than one arena is
            # actually in use -- build_engine_params falls back to the
            # legacy `max_targets` spinner when this key is absent, so a
            # single-arena user who never presses "New Arena" gets EXACTLY
            # today's MAX_TARGETS. Writing this key unconditionally would
            # silently collapse MAX_TARGETS down to a stray/default
            # animals_per_arena value for every existing user.
            if n_arenas_from_shapes(self._mw.roi_shapes) > 1:
                cfg["animals_per_arena"] = int(
                    self._panels.setup.spin_max_targets.value()
                )

        cfg.update(
            {
                # === DATASET GENERATION ===
                "enable_dataset_generation": self._panels.dataset.chk_enable_dataset_gen.isChecked(),
                "dataset_class_name": self._panels.dataset.line_dataset_class_name.text(),
                "dataset_class_names": self._panels.dataset.line_dataset_class_name.text(),
                "dataset_max_frames": self._panels.dataset.spin_dataset_max_frames.value(),
            }
        )

        _export_levels = []
        if self._panels.dataset.chk_level_polygon.isChecked():
            _export_levels.append("polygon")
        if self._panels.dataset.chk_level_obb.isChecked():
            _export_levels.append("obb")
        if self._panels.dataset.chk_level_aabb.isChecked():
            _export_levels.append("aabb")

        cfg.update(
            {
                "dataset_min_selection_score": self._panels.dataset.spin_dataset_min_selection_score.value(),
                "dataset_al_preset": self._panels.dataset.combo_dataset_preset.currentText(),
                # Note: dataset YOLO conf/IOU now in advanced_config.json, not per-video
                # config
                "dataset_diversity_window": self._panels.dataset.spin_dataset_diversity_window.value(),
                "dataset_export_levels": _export_levels,
                "dataset_dedup_method": self._panels.dataset.combo_dataset_dedup.currentText(),
                "dataset_dedup_threshold": self._panels.dataset.spin_dataset_dedup_threshold.value(),
                "dataset_include_context": self._panels.dataset.chk_dataset_include_context.isChecked(),
                "dataset_probabilistic_sampling": self._panels.dataset.chk_dataset_probabilistic.isChecked(),
                "metric_low_confidence": self._panels.dataset.chk_metric_low_confidence.isChecked(),
                "metric_count_mismatch": self._panels.dataset.chk_metric_count_mismatch.isChecked(),
                "metric_fragmented_detections": self._panels.dataset.chk_metric_fragmented_detections.isChecked(),
                "metric_crowding": self._panels.dataset.chk_metric_crowding.isChecked(),
                "metric_high_assignment_cost": self._panels.dataset.chk_metric_high_assignment_cost.isChecked(),
                "metric_track_loss": self._panels.dataset.chk_metric_track_loss.isChecked(),
                "metric_high_uncertainty": self._panels.dataset.chk_metric_high_uncertainty.isChecked(),
                # === INDIVIDUAL ANALYSIS ===
                # The individual pipeline is the YOLO-only infrastructure used
                # by pose, crops, and identity.  Identity itself has a separate
                # master UI gate; persisting the pipeline state here previously
                # made a disabled identity panel look enabled to downstream
                # consumers such as the final-video renderer.
                "enable_identity_analysis": self._mw._is_identity_analysis_enabled(),
                "enable_individual_pipeline": self._mw._is_individual_pipeline_enabled(),
                "identity_method": self._mw._selected_identity_method(),
                "use_apriltags": self._mw._identity_config().get(
                    "use_apriltags", False
                ),
                # Each entry's model_path is relativized on save; the load
                # side already resolves it (engine_params.py:927-932).
                "cnn_classifiers": [
                    {
                        **entry,
                        "model_path": make_model_path_relative(
                            entry.get("model_path", "")
                        ),
                    }
                    for entry in self._mw._identity_config().get("cnn_classifiers", [])
                ],
                # Legacy CNN Classifier settings (for backward compat on load)
                "cnn_classifier_confidence": self._panels.identity.spin_cnn_confidence.value(),
                "enable_identity_in_tracking": self._panels.tracking.chk_enable_identity_in_tracking.isChecked(),
                "enable_identity_online_decoder": self._panels.tracking.chk_enable_identity_online_decoder.isChecked(),
                "identity_weight": self._panels.tracking.spin_identity_weight.value(),
                "identity_commit_threshold": self._panels.tracking.spin_identity_commit_threshold.value(),
                "identity_display_threshold": self._panels.tracking.spin_identity_display_threshold.value(),
                "identity_transition_epsilon": self._panels.tracking.spin_identity_transition_epsilon.value(),
                "identity_unknown_prior": self._panels.tracking.spin_identity_unknown_prior.value(),
                "identity_rejoin_threshold": self._panels.tracking.spin_identity_rejoin_threshold.value(),
                "enable_identity_swap_correction": self._panels.tracking.chk_enable_identity_swap_correction.isChecked(),
                "identity_swap_min_frames": self._panels.tracking.spin_identity_swap_min_frames.value(),
                "cnn_classifier_window": self._panels.identity.spin_cnn_window.value(),
            }
        )
        # Keep capability-aware level selection as an automatic default after
        # saving and reloading. Persist only a deliberate Advanced-options
        # override, including an explicit empty list ("export nothing").
        if self._panels.dataset._export_levels_follow_capability:
            cfg.pop("dataset_export_levels", None)

        cfg.update(
            {
                "apriltag_family": self._panels.identity.combo_apriltag_family.currentText(),
                "apriltag_decimate": self._panels.identity.spin_apriltag_decimate.value(),
                "apriltag_crop_padding": self._panels.identity.spin_apriltag_crop_padding.value(),
                # Relativized like every other model key so a saved config is
                # portable by construction; engine_params resolves it back.
                "color_tag_model_path": make_model_path_relative(
                    self._panels.identity.line_color_tag_model.text()
                ),
                "color_tag_confidence": self._panels.identity.spin_color_tag_conf.value(),
                "enable_pose_extractor": self._panels.identity.chk_enable_pose_extractor.isChecked(),
                "pose_model_type": self._panels.identity.combo_pose_model_type.currentText()
                .strip()
                .lower(),
                "pose_model_dir": make_pose_model_path_relative(
                    self._mw._pose_model_path_for_backend(
                        self._panels.identity.combo_pose_model_type.currentText()
                        .strip()
                        .lower()
                    )
                ),
                "pose_yolo_model_dir": make_pose_model_path_relative(
                    self._mw._pose_model_path_for_backend("yolo")
                ),
                "pose_sleap_model_dir": make_pose_model_path_relative(
                    self._mw._pose_model_path_for_backend("sleap")
                ),
                "pose_vitpose_model_dir": make_pose_model_path_relative(
                    self._mw._pose_model_path_for_backend("vitpose")
                ),
                "pose_exported_model_path": "",
                "pose_min_kpt_conf_valid": self._panels.identity.spin_pose_min_kpt_conf_valid.value(),
                "pose_skeleton_file": self._panels.identity.line_pose_skeleton_file.text().strip(),
                "pose_ignore_keypoints": self._mw._parse_pose_ignore_keypoints(),
                "pose_direction_anterior_keypoints": self._mw._parse_pose_direction_anterior_keypoints(),
                "pose_direction_posterior_keypoints": self._mw._parse_pose_direction_posterior_keypoints(),
                "pose_batch_size": self._panels.identity.spin_pose_batch.value(),
                "pose_yolo_batch": self._panels.identity.spin_pose_batch.value(),
                "pose_sleap_env": self._mw._selected_pose_sleap_env(),
                "pose_sleap_batch": self._panels.identity.spin_pose_batch.value(),
                "pose_sleap_max_instances": 1,
                "tracking_workflow_mode": self._mw._session_orch._workflow_mode_key(),
                "realtime_tracking_mode": self._mw._is_realtime_tracking_mode_enabled(),
                # === FINAL MEDIA EXPORT ===
                "export_final_canonical_images": self._mw._is_individual_image_save_enabled(),
                "enable_individual_dataset": self._mw._is_individual_image_save_enabled(),
                "enable_individual_image_save": self._mw._is_individual_image_save_enabled(),
                "final_media_export_videos_enabled": bool(
                    self._panels.dataset.chk_generate_individual_track_videos.isChecked()
                ),
                "final_media_export_fix_direction_flips": bool(
                    self._panels.dataset.chk_fix_oriented_video_direction_flips.isChecked()
                ),
                "final_media_export_heading_flip_burst": self._panels.dataset.spin_oriented_video_heading_flip_burst.value(),
                "final_media_export_enable_affine_stabilization": bool(
                    self._panels.dataset.chk_enable_oriented_video_affine_stabilization.isChecked()
                ),
                "final_media_export_stabilization_window": self._panels.dataset.spin_oriented_video_stabilization_window.value(),
                "final_media_export_video_scale": float(
                    self._panels.dataset.spin_oriented_video_scale.value()
                ),
                "final_media_export_show_pose": bool(
                    self._panels.dataset.chk_oriented_video_show_pose.isChecked()
                ),
                "final_media_export_pose_color_mode": (
                    "track"
                    if self._panels.dataset.combo_oriented_video_pose_color_mode.currentIndex()
                    == 0
                    else "fixed"
                ),
                "final_media_export_pose_color": [
                    int(c) for c in self._panels.dataset._oriented_video_pose_color
                ],
                "final_media_export_pose_point_radius": self._panels.dataset.spin_oriented_video_pose_point_radius.value(),
                "final_media_export_pose_point_thickness": self._panels.dataset.spin_oriented_video_pose_point_thickness.value(),
                "final_media_export_pose_line_thickness": self._panels.dataset.spin_oriented_video_pose_line_thickness.value(),
                "individual_output_format": self._panels.dataset.combo_individual_format.currentText().lower(),
            }
        )

        cfg.update(
            {
                "individual_save_interval": self._panels.dataset.spin_individual_interval.value(),
                "individual_interpolate_occlusions": self._panels.identity.chk_individual_interpolate.isChecked(),
                "individual_background_color": [
                    int(c) for c in self._panels.identity._background_color
                ],  # Ensure JSON serializable
                "suppress_foreign_obb_regions": self._panels.identity.chk_suppress_foreign_obb.isChecked(),
                "suppress_foreign_obb_individual_dataset": self._panels.dataset.chk_suppress_foreign_obb_individual_dataset.isChecked(),
                "suppress_foreign_obb_oriented_videos": self._panels.dataset.chk_suppress_foreign_obb_oriented_videos.isChecked(),
            }
        )

        # Widgetless keys: carried from the loaded file, never invented.
        for key, value in getattr(self, "_config_only_values", {}).items():
            cfg.setdefault(key, value)

        return cfg

    def save_config(
        self: object,
        preset_mode: object = False,
        preset_path: object = None,
        preset_name: object = None,
        preset_description: object = None,
        prompt_if_exists: bool = True,
    ) -> object:
        """Save current configuration to JSON file.

        Args:
            preset_mode: If True, skip video paths, device settings, and ROI data (for organism presets)
            preset_path: If provided, save directly to this path without prompting
            preset_name: Name for the preset (only used in preset_mode)
            preset_description: Description for the preset (only used in preset_mode)
            prompt_if_exists: If False, overwrite default config path without interactive replace dialog.

        Returns:
            bool: True if config was saved successfully, False if cancelled or failed
        """
        cfg = self.build_config_dict(
            preset_mode=preset_mode,
            preset_name=preset_name,
            preset_description=preset_description,
        )

        # If preset mode with path provided, save directly
        if preset_mode and preset_path:
            os.makedirs(os.path.dirname(preset_path), exist_ok=True)
            ok, err = self._atomic_json_write(cfg, preset_path)
            if ok:
                logger.info(f"Saved preset to {preset_path}")
                return True
            logger.error(f"Failed to save preset: {err}")
            QMessageBox.critical(
                self._mw, "Save Error", f"Failed to save preset:\n{err}"
            )
            return False

        config_path = self._resolve_config_save_path(prompt_if_exists)
        if not config_path:
            return False

        ok, err = self._atomic_json_write(cfg, config_path)
        if ok:
            logger.info(f"Configuration saved to {config_path} (including ROI shapes)")
            return True
        logger.warning(f"Failed to save configuration: {err}")
        return False

    # =========================================================================
    # PARAMETERS DICT
    # =========================================================================

    def get_parameters_dict(self):
        """Build the flat engine-params dict for the tracking worker.

        Thin wrapper over the shared, Qt-free ``build_engine_params``: the
        persisted config (``build_config_dict``) plus a per-run
        ``RuntimeContext`` produce every tracking + inert key identically to the
        CLI, and a small GUI-only display overlay layers the cosmetic
        visualization state on top. ``advanced_config`` is passed explicitly
        (``self._mw.advanced_config``) so the builder overlays the live
        advanced knobs onto the SAME base the GUI has always used, rather than
        re-reading the on-disk advanced file.
        """
        self._mw._commit_pending_setup_edits()
        config = self.build_config_dict()
        params = build_engine_params(
            config,
            runtime=self._gui_runtime_context(config),
            advanced_config=self._mw.advanced_config,
        )
        params.update(self._gui_display_overlay())
        return params

    def _gui_video_dataset_dir(self, subfolder: str) -> str:
        """``<video_dir>/<video_stem>_datasets/<subfolder>`` or ``""``.

        Reproduces the exact video-derived output-dir construction the legacy
        ``get_parameters_dict`` used for DATASET_OUTPUT_DIR /
        FINAL_MEDIA_EXPORT_VIDEO_OUTPUT_DIR / INDIVIDUAL_DATASET_OUTPUT_DIR.
        """
        video_path = self._mw.current_video_path
        if not video_path:
            return ""
        stem = os.path.splitext(os.path.basename(video_path))[0]
        return os.path.join(os.path.dirname(video_path), f"{stem}_datasets", subfolder)

    def _gui_runtime_context(self, config) -> RuntimeContext:
        """Per-run values the pure builder cannot derive from config alone.

        Sources every field exactly as the legacy ``get_parameters_dict`` did,
        with ONE deliberate, in-scope behavior change from this fix round:

        ROI mask: preferred from the live ``self._mw.roi_mask``. The local
        fallback right below (``build_roi_mask(config.get("roi_shapes"),
        None, None)``) is unconditionally dead -- it always returns ``None``
        -- and is left as-is (out of scope here). But
        ``build_engine_params``'s OWN internal fallback
        (``engine_params.py``, right after ``RuntimeContext`` construction:
        ``build_roi_mask(cfg.get("roi_shapes"), runtime.frame_width,
        runtime.frame_height)``) now receives REAL dimensions instead of the
        ``None, None`` it always got before this fix round, because it reads
        the same ``runtime.frame_width``/``frame_height`` fields
        ``build_arena_labels`` needs. That fallback predates the arena work
        entirely (``cadce564``, the original CLI/GUI builder extraction) and
        the CLI has always fed it real dimensions -- only the GUI path left
        it permanently dead. So this is a genuine, deliberate GUI/CLI parity
        fix, reachable whenever ``self._mw.roi_mask`` is ``None`` while
        ``roi_shapes`` is populated (e.g. a config loaded when the saved
        video path didn't exist yet -- ``_load_config_individual_analysis``'s
        "video not available yet" branch -- followed by the user manually
        loading a video later; ``_setup_video_file`` never re-derives
        ``self._mw.roi_mask`` in that case). Previously ROI gating was
        silently OFF in that state; now it correctly turns ON, matching what
        the CLI has always done. Pinned by
        ``test_stale_roi_mask_now_rasterizes_with_real_dimensions`` in
        ``tests/test_arena_gui_frame_dimensions.py``.

        frame_width / frame_height from ``self._mw.video_width`` /
        ``.video_height`` (set in ``SessionOrchestrator._init_video_player``
        off ``CAP_PROP_FRAME_WIDTH``/``_HEIGHT`` -- the exact pixel
        coordinate space ROI shapes are drawn in); ``None`` before any video
        is loaded, which keeps ``build_arena_labels`` on its ``(None, 1)``
        short-circuit); START/END frame straight off the setup spin boxes
        (kept stable even while the controls are disabled during a
        tracking/backward pass); the video-derived output dirs; and the
        individual-properties cache path / dataset run id.
        """
        fps = float(config.get("fps", 30.0) or 30.0)
        total_frames = int(getattr(self._mw, "video_total_frames", 0) or 0)
        roi_mask = self._mw.roi_mask
        if roi_mask is None and config.get("roi_shapes"):
            # Dead: always None, None -- see the docstring above. Left as-is;
            # build_engine_params' own fallback (fed real dims now) is what
            # actually rasterizes ROI_MASK in this state.
            roi_mask = build_roi_mask(config.get("roi_shapes"), None, None)
        headtail_selected = bool(
            str(
                self._panels.identity._get_selected_yolo_headtail_model_path() or ""
            ).strip()
        )
        return RuntimeContext(
            fps=fps,
            total_frames=total_frames,
            frame_width=getattr(self._mw, "video_width", None),
            frame_height=getattr(self._mw, "video_height", None),
            roi_mask=roi_mask,
            start_frame=self._panels.setup.spin_start_frame.value(),
            end_frame=self._panels.setup.spin_end_frame.value(),
            dataset_output_dir=self._gui_video_dataset_dir("active_learning"),
            final_media_video_output_dir=self._gui_video_dataset_dir("oriented_videos"),
            individual_dataset_output_dir=self._gui_video_dataset_dir(
                "individual_crops"
            ),
            individual_dataset_name="" if headtail_selected else "unoriented",
            individual_dataset_run_id=self._mw._individual_dataset_run_id,
            individual_properties_cache_path=str(
                self._mw.current_individual_properties_cache_path or ""
            ).strip(),
        )

    def _gui_display_overlay(self) -> dict:
        """GUI-only cosmetic/visualization keys layered over the shared params.

        These have no engine-tracking meaning; the shared builder emits inert
        defaults for them and this overlay replaces them with the live widget
        state, matching the legacy ``get_parameters_dict`` byte-for-byte.
        """
        from hydra_suite.core.tracking.session_policy import build_trajectory_colors

        N = self._panels.setup.spin_max_targets.value()
        return {
            "TRAJECTORY_COLORS": build_trajectory_colors(N),
            "SHOW_FG": bool(self._mw.config.debug_mode),
            "SHOW_BG": bool(self._mw.config.debug_mode),
            "SHOW_CIRCLES": self._panels.setup.chk_show_circles.isChecked(),
            "SHOW_ORIENTATION": self._panels.setup.chk_show_orientation.isChecked(),
            "SHOW_YOLO_OBB": bool(self._mw.config.debug_mode),
            "SHOW_TRAJECTORIES": self._panels.setup.chk_show_trajectories.isChecked(),
            "SHOW_LABELS": self._panels.setup.chk_show_labels.isChecked(),
            "SHOW_STATE": self._panels.setup.chk_show_state.isChecked(),
            "SHOW_KALMAN_UNCERTAINTY": bool(self._mw.config.debug_mode),
            "VISUALIZATION_FREE_MODE": self._panels.setup.is_visualization_free(),
            "TRACKING_REALTIME_MODE": self._mw._is_realtime_tracking_mode_enabled(),
            "TRACKING_WORKFLOW_MODE": self._mw._session_orch._workflow_mode_key(),
            "zoom_factor": self._mw.slider_zoom.value() / 100.0,
        }

    # =========================================================================
    # PRESET MANAGEMENT
    # =========================================================================

    def _populate_preset_combo(self):
        """Populate the preset combo box by auto-scanning configs folder."""
        presets_dir = self._mw._get_presets_dir()

        if not os.path.exists(presets_dir):
            return

        presets = []
        custom_preset = None

        # Scan all JSON files in configs directory
        for filename in sorted(os.listdir(presets_dir)):
            if not filename.endswith(".json") or is_hidden_file(filename):
                continue

            filepath = os.path.join(presets_dir, filename)

            try:
                with open(filepath, "r") as f:
                    cfg = json.load(f)

                # Get preset name from file, fallback to filename
                preset_name = cfg.get(
                    "preset_name",
                    filename.replace(".json", "").replace("_", " ").title(),
                )

                # Custom preset gets special treatment (star marker, shown first)
                if filename == "custom.json":
                    custom_preset = (f"{preset_name} ★", filepath)
                else:
                    presets.append((preset_name, filepath))
            except Exception as e:
                logger.warning(f"Failed to load preset {filename}: {e}")
                continue

        # Populate combo box (custom first, then others alphabetically)
        self._panels.setup.combo_presets.clear()
        if custom_preset:
            self._panels.setup.combo_presets.addItem(custom_preset[0], custom_preset[1])
        for name, filepath in presets:
            self._panels.setup.combo_presets.addItem(name, filepath)

    def _load_selected_preset(self):
        """Load the currently selected preset."""
        filepath = self._panels.setup.combo_presets.currentData()
        if not filepath or not os.path.exists(filepath):
            QMessageBox.warning(
                self._mw, "Preset Not Found", f"Preset file not found: {filepath}"
            )
            return

        # Confirm if current settings differ significantly
        reply = QMessageBox.question(
            self._mw,
            "Load Preset",
            f"Load preset: {self._panels.setup.combo_presets.currentText()}?\n\n"
            "This will replace your current parameter values.\n"
            "(Video-specific configs will still override presets when loading videos)",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )

        if reply == QMessageBox.Yes:
            # Use existing config loader in preset mode
            self._load_config_from_file(filepath, preset_mode=True)

            # Update status
            preset_name = self._panels.setup.combo_presets.currentText()
            self._panels.setup.preset_status_label.setText(f"✓ Loaded: {preset_name}")
            self._panels.setup.preset_status_label.setStyleSheet(
                "color: #4fc1ff; font-style: italic; font-size: 10px;"
            )
            self._panels.setup.preset_status_label.setVisible(True)
            logger.info(f"Loaded preset: {preset_name} from {filepath}")

    def _save_custom_preset(self):
        """Save current settings as custom preset with user-defined name and description."""
        from PySide6.QtWidgets import QTextEdit

        # Create dialog for preset metadata
        dialog = QDialog(self._mw)
        dialog.setWindowTitle("Save Preset")
        dialog.setModal(True)
        dialog_layout = QVBoxLayout(dialog)

        # Name input
        name_label = QLabel("Preset name (e.g., danio rerio / zebrafish)")
        name_label.setStyleSheet("color: #e0e0e0; font-weight: bold;")
        name_input = QLineEdit()
        name_input.setPlaceholderText("Scientific Name (Common Name)")
        name_input.setText("Custom")

        # Description input
        desc_label = QLabel("Description (optional)")
        desc_label.setStyleSheet("color: #e0e0e0; font-weight: bold; margin-top: 10px;")
        desc_input = QTextEdit()
        desc_input.setPlaceholderText(
            "Describe the optimizations or use case for this preset..."
        )
        desc_input.setMaximumHeight(80)

        # Buttons
        button_box = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        button_box.accepted.connect(dialog.accept)
        button_box.rejected.connect(dialog.reject)

        dialog_layout.addWidget(name_label)
        dialog_layout.addWidget(name_input)
        dialog_layout.addWidget(desc_label)
        dialog_layout.addWidget(desc_input)
        dialog_layout.addWidget(button_box)

        if dialog.exec() != QDialog.Accepted:
            return

        preset_name = name_input.text().strip() or "Custom"
        description = desc_input.toPlainText().strip() or "User-defined custom preset"

        # Ask user for filename
        presets_dir = self._mw._get_presets_dir()
        os.makedirs(presets_dir, exist_ok=True)

        # Generate suggested filename from preset name
        suggested_filename = preset_name.lower()
        suggested_filename = suggested_filename.split("(")[
            0
        ].strip()  # Remove common name part
        suggested_filename = suggested_filename.replace(" ", "_").replace(".", "")
        suggested_filename = "".join(
            c for c in suggested_filename if c.isalnum() or c == "_"
        )
        suggested_filename = suggested_filename or "custom"
        suggested_path = os.path.join(presets_dir, f"{suggested_filename}.json")

        preset_path, _ = QFileDialog.getSaveFileName(
            self._mw, "Save Preset As", suggested_path, "JSON Files (*.json)"
        )

        if not preset_path:
            return

        custom_path = preset_path

        # Use existing config saver in preset mode with custom metadata
        success = self.save_config(
            preset_mode=True,
            preset_path=custom_path,
            preset_name=preset_name,
            preset_description=description,
        )

        if success:
            # Refresh combo box to show new preset
            self._populate_preset_combo()
            # Select the newly saved preset
            for i in range(self._panels.setup.combo_presets.count()):
                item_path = self._panels.setup.combo_presets.itemData(i)
                if item_path == custom_path:
                    self._panels.setup.combo_presets.setCurrentIndex(i)
                    break

            self._panels.setup.preset_status_label.setText(f"✓ Saved: {preset_name}")
            self._panels.setup.preset_status_label.setStyleSheet(
                "color: #4fc1ff; font-style: italic; font-size: 10px;"
            )
            self._panels.setup.preset_status_label.setVisible(True)

            filename = os.path.basename(custom_path)
            is_custom = filename == "custom.json"

            QMessageBox.information(
                self._mw,
                "Preset Saved",
                f"Your settings have been saved as:\n{preset_name}\n\n"
                f"Location: {custom_path}\n\n"
                + (
                    "This preset will be loaded automatically on startup and will appear\n"
                    "at the top of the preset selector with a ★ indicator."
                    if is_custom
                    else "This preset is now available in the preset selector."
                ),
            )

    def _load_default_preset_on_startup(self):
        """Load default preset on application startup."""
        presets_dir = self._mw._get_presets_dir()

        # Try custom preset first
        custom_path = os.path.join(presets_dir, "custom.json")
        if os.path.exists(custom_path):
            logger.info("Loading custom preset on startup")
            self._load_config_from_file(custom_path, preset_mode=True)
            return

        # Fall back to default preset
        default_path = os.path.join(presets_dir, "default.json")
        if os.path.exists(default_path):
            logger.info("Loading default preset on startup")
            self._load_config_from_file(default_path, preset_mode=True)
            return

        logger.info("No preset found, using hardcoded defaults")

    # =========================================================================
    # ROI OPTIMIZATION AND VIDEO CROPPING
    # =========================================================================

    # =========================================================================
    # ADVANCED CONFIG
    # =========================================================================

    def _load_advanced_config(self):
        """Load advanced configuration for power users."""
        # Store config in the package directory (where this file is located)
        from hydra_suite.paths import get_advanced_config_path

        config_path = str(get_advanced_config_path())

        default_config = {
            "roi_crop_warning_threshold": 0.6,  # Warn if ROI is <60% of frame
            "roi_crop_auto_suggest": True,  # Auto-suggest cropping
            "roi_crop_remind_every_session": False,  # Remind every time or once
            # Padding as fraction of min(width, height) - typically 5%
            "roi_crop_padding_fraction": 0.05,
            # Codec for cropped videos (libx264 for quality)
            "video_crop_codec": "libx264",
            # CRF quality (lower = better, 18 = visually lossless)
            "video_crop_crf": 18,
            # ffmpeg preset (ultrafast, fast, medium, slow, veryslow)
            "video_crop_preset": "medium",
            # YOLO Batching - Memory Fractions (device-specific optimization)
            # Conservative 30% of unified memory for MPS (Apple Silicon)
            "mps_memory_fraction": 0.3,
            "cuda_memory_fraction": 0.7,  # 70% of VRAM for CUDA (NVIDIA GPUs)
            "tensorrt_build_workspace_gb": 4.0,  # TensorRT builder workspace limit in GB
            "tensorrt_build_batch_size": None,  # Optional fixed TensorRT build batch override
            # Minimum detection confidence before head-tail inference runs;
            # lower-confidence detections remain unknown
            "yolo_headtail_detect_conf_threshold": 0.25,
            "headtail_batch_size": 64,  # Canonical crop batch size for head-tail classifier inference
            # Emit GUI overlays every Nth frame during realtime tracking while
            # preserving full-speed tracking/video output
            "realtime_visualization_emit_stride": 1,
            "visualization_emit_stride": 1,  # Optional GUI overlay decimation for non-realtime runs
            # Dataset Generation - YOLO Detection Parameters (separate from tracking)
            # Very low - detect all animals including uncertain ones for annotation
            "dataset_yolo_confidence_threshold": 0.05,
            # Moderate - remove obvious duplicates but keep borderline cases for
            # manual review
            "dataset_yolo_iou_threshold": 0.5,
            # Identity swap-correction & rejoin gate (advanced; UI-exposed defaults
            # cover most cases — tune here only if defaults are inappropriate).
            "identity_swap_conf_margin": 0.2,  # prob margin to count a frame as mutual mismatch
            # safety factor on (frames_lost * v_max) for identity rejoin distance
            "identity_rejoin_velocity_budget": 1.5,
            # absolute min rejoin distance (None = 2 * body_size)
            "identity_rejoin_dist_floor": None,
            # Segment-as-OBB rotated-rect kernel (advanced; only read when
            # YOLO_OBB_DIRECT_TASK == "segment" -- tune here only if the
            # defaults are too slow/inaccurate for your footage).
            # coarse angle-search steps over [0, pi); linear cost
            "obb_seg_num_angles": 24,
            # mask resample resolution (crop_size^2 pixels); quadratic cost
            "obb_seg_crop_size": 64,
            # fractional padding around the box before cropping (clip safety)
            "obb_seg_pad_ratio": 0.15,
            "obb_seg_mask_threshold": 0.5,  # foreground cutoff on the resampled soft mask
        }

        if os.path.exists(config_path):
            try:
                with open(config_path, "r") as f:
                    user_config = json.load(f)
                default_config.update(user_config)
                # Retired knob (the process-local SAHI tile-batch tuner);
                # dropped silently so it cannot linger as a stale key that
                # nothing reads and _save_advanced_config would re-persist.
                default_config.pop("slice_tile_batch_autotune", None)
                logger.info(f"Loaded advanced config from {config_path}")
            except Exception as e:
                logger.warning(f"Could not load advanced config: {e}")
        else:
            # Auto-create advanced_config.json with defaults on first run
            # This makes the file discoverable for power users who want to customize
            try:
                config_dir = os.path.dirname(config_path)
                os.makedirs(config_dir, exist_ok=True)
                with open(config_path, "w") as f:
                    json.dump(default_config, f, indent=2)
                logger.info(f"Created default advanced config at {config_path}")
            except Exception as e:
                logger.warning(f"Could not create advanced config file: {e}")

        return default_config

    def _save_advanced_config(self):
        """Save advanced configuration."""
        from hydra_suite.paths import get_advanced_config_path

        config_path = str(get_advanced_config_path())
        try:
            import tempfile

            # Write to temp file first, then rename (atomic on most filesystems)
            config_dir = os.path.dirname(config_path)
            os.makedirs(config_dir, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", dir=config_dir, delete=False, suffix=".tmp"
            ) as tmp:
                json.dump(self._mw.advanced_config, tmp, indent=2)
                tmp_path = tmp.name
            os.replace(tmp_path, config_path)  # Atomic rename
            logger.info(f"Saved advanced config to {config_path}")
        except Exception as e:
            logger.error(f"Could not save advanced config: {e}")

    # =========================================================================
    # VIDEO SETUP
    # =========================================================================

    def _setup_video_file(self, fp, skip_config_load=False, _probe=None):
        """
        Setup a video file for tracking.

        Args:
            fp: Path to the video file
            skip_config_load: If True, skip auto-loading config (used when loading config itself)
            _probe: Optional pre-loaded video probe from SessionOrchestrator._probe_video_io.
                    When provided, the VideoCapture open and first-frame decode are skipped
                    inside _init_video_player because they were already done in a background
                    thread (i.e. via run_blocking_with_busy_dialog).
        """
        self._panels.setup.file_line.setText(fp)
        self._mw.current_video_path = fp

        # Reset caches for the new video
        self._mw.current_detection_cache_path = None
        self._mw.current_individual_properties_cache_path = None

        self._mw.clear_roi(show_toast=False)

        # Auto-generate output paths based on video name
        video_dir = os.path.dirname(fp)
        video_name = os.path.splitext(os.path.basename(fp))[0]

        # Auto-populate CSV output
        csv_path = os.path.join(video_dir, f"{video_name}_tracking.csv")
        self._panels.setup.csv_line.setText(csv_path)

        # Auto-populate video output and enable it
        video_out_path = os.path.join(video_dir, f"{video_name}_tracking.mp4")
        self._panels.postprocess.video_out_line.setText(video_out_path)
        self._panels.postprocess.check_video_output.setChecked(True)

        # Enable preview detection button
        self._mw.btn_test_detection.setEnabled(True)
        self._panels.setup.btn_detect_fps.setEnabled(True)

        # Initialize video player (pass probe so the heavy I/O is not repeated)
        self._mw._init_video_player(fp, _probe=_probe)

        # Update window title
        self._mw.setWindowTitle(f"HYDRA - {os.path.basename(fp)}")

        # Update Start/End frame spins
        self._panels.setup.spin_start_frame.setValue(0)
        self._panels.setup.spin_end_frame.setValue(self._mw.video_total_frames - 1)

        # Auto-load config if it exists for this video (unless explicitly skipped)
        if not skip_config_load:
            config_path = _get_video_config_path(fp)
            if config_path and os.path.isfile(config_path):
                self._load_config_from_file(config_path)
                self._panels.setup.config_status_label.setText(
                    f"✓ Loaded: {os.path.basename(config_path)}"
                )
        else:
            self._panels.setup.config_status_label.setText(
                "ℹ️ Using current UI parameters (Keystone)"
            )
            self._panels.setup.config_status_label.setStyleSheet(
                "color: #f39c12; font-style: italic; font-size: 10px;"
            )

        # Enable controls
        self._mw._apply_ui_state("idle")
        if hasattr(self._mw, "_recents_store"):
            self._mw._recents_store.add(fp)
        self._mw._show_workspace()

    # =========================================================================
    # ROI UTILITIES
    # =========================================================================

    def _invalidate_roi_cache(self):
        """Invalidate ROI display cache when ROI changes."""
        self._mw._roi_masked_cache.clear()

    # =========================================================================
    # PRESET MANAGEMENT
    # =========================================================================

    def _calculate_roi_bounding_box(self, padding=None):
        """Calculate the bounding box of the current ROI mask with optional padding.

        Args:
            padding: Fraction of min(width, height) to add as padding (e.g., 0.05 = 5%).
                    If None, uses value from advanced config.

        Returns:
            Tuple (x, y, w, h) or None if no ROI
        """
        if self._mw.roi_mask is None:
            return None

        # Find all non-zero points in the mask
        points = cv2.findNonZero(self._mw.roi_mask)
        if points is None or len(points) == 0:
            return None

        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(points)

        # Apply padding if requested (helps with detection by providing context)
        if padding is None:
            padding = self._mw.advanced_config.get("roi_crop_padding_fraction", 0.05)

        if padding > 0:
            # Get frame dimensions
            frame_h, frame_w = self._mw.roi_mask.shape[:2]

            # Calculate padding in pixels based on smaller dimension
            min_dim = min(frame_w, frame_h)
            padding_pixels = int(min_dim * padding)

            # Add padding while staying within frame bounds
            x = max(0, x - padding_pixels)
            y = max(0, y - padding_pixels)
            w = min(frame_w - x, w + 2 * padding_pixels)
            h = min(frame_h - y, h + 2 * padding_pixels)

        return (x, y, w, h)

    def _estimate_roi_efficiency(self):
        """Estimate the efficiency gain from cropping to ROI.

        Returns:
            tuple: (roi_coverage_percent, potential_speedup_factor) or (None, None)
        """
        if self._mw.roi_mask is None or self._mw.preview_frame_original is None:
            return (None, None)

        bbox = self._calculate_roi_bounding_box()
        if bbox is None:
            return (None, None)

        x, y, w, h = bbox
        frame_h, frame_w = self._mw.roi_mask.shape

        frame_area = frame_w * frame_h
        roi_area = w * h

        roi_coverage = roi_area / frame_area
        # Speedup is roughly inverse of area ratio (simplification, but good estimate)
        potential_speedup = 1.0 / roi_coverage if roi_coverage > 0 else 1.0

        return (roi_coverage * 100, potential_speedup)

    def _update_roi_optimization_info(self):
        """Update the ROI optimization label with efficiency information."""
        coverage, speedup = self._estimate_roi_efficiency()

        if coverage is None:
            if hasattr(self, "roi_optimization_label"):
                self._mw.roi_optimization_label.setText("")
            return

        threshold = (
            self._mw.advanced_config.get("roi_crop_warning_threshold", 0.6) * 100
        )

        if coverage < threshold and hasattr(self, "roi_optimization_label"):
            self._mw.roi_optimization_label.setText(
                f"⚡ ROI is {coverage:.1f}% of frame - up to {speedup:.1f}x faster if cropped!"
            )
        elif hasattr(self, "roi_optimization_label"):
            self._mw.roi_optimization_label.setText("")

    def crop_video_to_roi(self: object) -> object:
        """Crop the video to the ROI bounding box and save as new file."""
        if self._mw.roi_mask is None:
            QMessageBox.warning(
                self._mw, "No ROI", "Please define an ROI before cropping."
            )
            return

        video_path = self._panels.setup.file_line.text()
        if not video_path or not os.path.exists(video_path):
            QMessageBox.warning(self._mw, "No Video", "Please load a video first.")
            return

        # Get padding fraction from advanced config (default 5% of min dimension)
        padding_fraction = self._mw.advanced_config.get(
            "roi_crop_padding_fraction", 0.05
        )

        bbox = self._calculate_roi_bounding_box(padding=padding_fraction)
        if bbox is None:
            QMessageBox.warning(
                self, "Invalid ROI", "Could not calculate ROI bounding box."
            )
            return

        x, y, w, h = bbox
        padding_percent = padding_fraction * 100
        logger.info(
            f"ROI crop with {padding_percent:.1f}% padding: x={x}, y={y}, w={w}, h={h}"
        )

        # Suggest output filename
        video_dir = os.path.dirname(video_path)
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        suggested_name = f"{video_name}_cropped_roi.mp4"
        suggested_path = os.path.join(video_dir, suggested_name)

        # Ask user for output location
        output_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Cropped Video",
            suggested_path,
            "Video Files (*.mp4 *.avi *.mov);;All Files (*)",
        )

        if not output_path:
            return  # User cancelled

        try:
            # Use ffmpeg for high-quality cropping that preserves video properties
            # This is much faster and maintains quality better than re-encoding with
            # OpenCV
            import subprocess

            # Get video properties for the success message
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise Exception("Cannot open source video")

            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()

            # Build ffmpeg command for high-quality cropping
            # Get settings from advanced config
            codec = self._mw.advanced_config.get("video_crop_codec", "libx264")
            crf = str(self._mw.advanced_config.get("video_crop_crf", 18))
            preset = self._mw.advanced_config.get("video_crop_preset", "medium")

            from hydra_suite.utils.ffmpeg import ffmpeg_exe

            ffmpeg_bin = ffmpeg_exe()
            if ffmpeg_bin is None:
                raise Exception(
                    "ffmpeg was not found on PATH and imageio-ffmpeg is unavailable; "
                    "re-run install.py to install it"
                )
            ffmpeg_cmd = [
                ffmpeg_bin,
                "-i",
                video_path,
                "-filter:v",
                f"crop={w}:{h}:{x}:{y}",  # Crop to ROI bounding box
                "-c:v",
                codec,  # Video codec from config
                "-crf",
                crf,  # Quality (lower = better, 18 is visually lossless)
                "-preset",
                preset,  # Encoding speed preset
                "-c:a",
                "copy",  # Copy audio without re-encoding
                "-movflags",
                "+faststart",  # Enable streaming/fast preview
                "-y",  # Overwrite output file
                output_path,
            ]

            # Log the ffmpeg command for debugging
            logger.info(
                "Starting video crop: %sx%s -> %sx%s (padding: %.1f%%)",
                frame_w,
                frame_h,
                w,
                h,
                padding_percent,
            )
            logger.info(f"ffmpeg command: {' '.join(ffmpeg_cmd)}")

            # Show non-blocking message
            QMessageBox.information(
                self._mw,
                "Cropping Video",
                f"Video cropping has started in the background.\n\n"
                f"Original: {frame_w}x{frame_h}\n"
                f"Cropped: {w}x{h}\n"
                f"Padding: {padding_percent:.1f}% of frame (improves detection)\n\n"
                f"Note: Padding provides visual context for better YOLO confidence.\n"
                f"Adjust 'roi_crop_padding_fraction' in advanced_config.json if needed.\n\n"
                f"This may take a few minutes. The application will remain responsive.\n"
                f"You'll be notified when cropping is complete.",
            )

            # Run ffmpeg in background with progress logging

            # Run ffmpeg in background with progress logging
            # Capture stderr for progress tracking but don't block UI
            process = subprocess.Popen(
                ffmpeg_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                start_new_session=True,  # Detach from parent process
            )

            # Get total frames for progress tracking
            cap_temp = cv2.VideoCapture(video_path)
            total_frames = int(cap_temp.get(cv2.CAP_PROP_FRAME_COUNT))
            cap_temp.release()

            # Store process info for potential future use
            self._mw._crop_process = {
                "process": process,
                "output_path": output_path,
                "original_size": (frame_w, frame_h),
                "cropped_size": (w, h),
                "total_frames": total_frames,
                "last_logged_progress": 0,
            }

            # Set up a timer to check when process completes
            from PySide6.QtCore import QTimer

            self._mw._crop_check_timer = QTimer()
            self._mw._crop_check_timer.timeout.connect(self._check_crop_completion)
            self._mw._crop_check_timer.start(2000)  # Check every 2 seconds

            # Disable UI controls while cropping is in progress
            self._mw._set_ui_controls_enabled(False)

            logger.info(f"Started background video crop: {video_path} -> {output_path}")

        except Exception as e:
            # Re-enable UI if crop failed to start
            self._mw._set_ui_controls_enabled(True)

            QMessageBox.critical(
                self,
                "Crop Failed",
                f"Failed to start video crop:\n{str(e)}",
            )
            logger.error(f"Video crop failed: {e}")
            import traceback

            traceback.print_exc()

    def _poll_crop_stderr_progress(self, process):
        """Read ffmpeg stderr in non-blocking mode and log progress."""
        if not process.stderr:
            return
        try:
            import fcntl
            import os as os_module

            fd = process.stderr.fileno()
            flags = fcntl.fcntl(fd, fcntl.F_GETFL)
            fcntl.fcntl(fd, fcntl.F_SETFL, flags | os_module.O_NONBLOCK)
            try:
                while True:
                    line = process.stderr.readline()
                    if not line:
                        break
                    if "frame=" in line:
                        try:
                            frame_str = line.split("frame=")[1].split()[0]
                            current_frame = int(frame_str)
                            total_frames = self._mw._crop_process.get("total_frames", 0)
                            if total_frames > 0:
                                progress_pct = int((current_frame / total_frames) * 100)
                                last_logged = self._mw._crop_process.get(
                                    "last_logged_progress", 0
                                )
                                if progress_pct >= last_logged + 10:
                                    logger.info(
                                        f"Video crop progress: {progress_pct}% ({current_frame}/{total_frames} frames)"
                                    )
                                    self._mw._crop_process["last_logged_progress"] = (
                                        progress_pct
                                    )
                        except (ValueError, IndexError):
                            pass
            except (IOError, OSError):
                pass
        except Exception:
            pass

    def _load_cropped_video(self, output_path):
        """Set up the UI to use the newly cropped video."""
        self._panels.setup.file_line.setText(output_path)
        self._mw.current_video_path = output_path
        self._mw.clear_roi(show_toast=False)

        video_dir = os.path.dirname(output_path)
        video_name = os.path.splitext(os.path.basename(output_path))[0]

        csv_path = os.path.join(video_dir, f"{video_name}_tracking.csv")
        self._panels.setup.csv_line.setText(csv_path)

        video_out_path = os.path.join(video_dir, f"{video_name}_tracking.mp4")
        self._panels.postprocess.video_out_line.setText(video_out_path)
        self._panels.postprocess.check_video_output.setChecked(True)

        self._mw.btn_test_detection.setEnabled(True)
        self._panels.setup.btn_detect_fps.setEnabled(True)
        if hasattr(self._mw, "roi_optimization_label"):
            self._mw.roi_optimization_label.setText("")

        config_path = _get_video_config_path(output_path)
        if config_path and os.path.isfile(config_path):
            self._load_config_from_file(config_path)
            self._panels.setup.config_status_label.setText(
                f"\u2713 Loaded: {os.path.basename(config_path)}"
            )
            self._panels.setup.config_status_label.setStyleSheet(
                "color: #4fc1ff; font-style: italic; font-size: 10px;"
            )
            logger.info(f"Cropped video loaded: {output_path} (auto-loaded config)")
        else:
            self._panels.setup.config_status_label.setText(
                "No config found (using current settings)"
            )
            self._panels.setup.config_status_label.setStyleSheet(
                "color: #f39c12; font-style: italic; font-size: 10px;"
            )
            logger.info(f"Cropped video loaded: {output_path} (no config found)")

    def _handle_crop_success(self, output_path, orig_w, orig_h, crop_w, crop_h):
        """Handle a successful crop completion."""
        reply = QMessageBox.question(
            self._mw,
            "Crop Complete",
            f"Video successfully cropped to ROI!\n\n"
            f"Original: {orig_w}x{orig_h}\n"
            f"Cropped: {crop_w}x{crop_h}\n"
            f"Saved to: {os.path.basename(output_path)}\n\n"
            f"Would you like to load the cropped video now?\n"
            f"(Note: ROI will be cleared since the video is already cropped)",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply == QMessageBox.Yes:
            self._load_cropped_video(output_path)

        self._mw._set_ui_controls_enabled(True)
        logger.info(f"Successfully cropped video to {output_path}")

    def _handle_crop_failure(self, return_code):
        """Handle a failed crop completion."""
        self._mw._set_ui_controls_enabled(True)
        logger.error(f"Video crop failed with return code {return_code}")
        QMessageBox.critical(
            self._mw,
            "Crop Failed",
            f"Video cropping failed (return code: {return_code})\n\n"
            f"Check that ffmpeg is installed and the video is valid.",
        )

    def _check_crop_completion(self):
        """Check if background crop process has completed."""
        if not hasattr(self._mw, "_crop_process"):
            if hasattr(self._mw, "_crop_check_timer"):
                self._mw._crop_check_timer.stop()
            return

        process = self._mw._crop_process["process"]
        self._poll_crop_stderr_progress(process)

        return_code = process.poll()
        if return_code is not None:
            self._mw._crop_check_timer.stop()
            output_path = self._mw._crop_process["output_path"]
            orig_w, orig_h = self._mw._crop_process["original_size"]
            crop_w, crop_h = self._mw._crop_process["cropped_size"]

            if return_code == 0 and os.path.exists(output_path):
                self._handle_crop_success(output_path, orig_w, orig_h, crop_w, crop_h)
            else:
                self._handle_crop_failure(return_code)

            del self._mw._crop_process

    # =========================================================================
    # OPTIMIZER / PARAMETER HELPER
    # =========================================================================

    def _find_or_plan_optimizer_cache_path(
        self, video_path: str, params: dict, start_frame: int, end_frame: int
    ) -> tuple:
        """
        Return (cache_path, already_valid) where:
          - cache_path  : best path to use (existing covering cache, or new build target)
          - already_valid: True when that path exists AND covers start_frame..end_frame

        Search order:
          1. current_detection_cache_path (set by the last tracking run in this session)
             — compatibility with the current detection method/model is enforced by
             the cache's stored ``cache_key`` (see ``detection_cache_dir_covers_range``),
             not by filename.
          2. Any compatible detection cache in the video's dedicated cache directory,
             same key-based compatibility check.
          3. A freshly-computed optimizer-specific path in the dedicated cache directory
             (name encodes the detection method so different methods never collide).
        """
        import re

        from hydra_suite.core.tracking.optimization.production_replay import (
            cache_directory,
        )
        from hydra_suite.utils.video_artifacts import (
            build_optimizer_detection_cache_path,
            candidate_artifact_base_dirs,
            choose_writable_artifact_base_dir,
            iter_detection_cache_candidates,
        )

        detection_method = params.get("DETECTION_METHOD", "background_subtraction")

        def _is_valid(path: str) -> bool:
            """Return True if *path* is a compatible cache covering the frame range."""
            return detection_cache_dir_covers_range(
                path, video_path, params, start_frame, end_frame
            )

        # 1. Production cache from current session — key-checked by _is_valid.
        if _is_valid(self._mw.current_detection_cache_path):
            return str(cache_directory(self._mw.current_detection_cache_path)), True

        csv_dir = (
            os.path.dirname(self._panels.setup.csv_line.text())
            if self._panels.setup.csv_line.text()
            else ""
        )
        artifact_base_dirs = candidate_artifact_base_dirs(
            video_path,
            preferred_base_dirs=[csv_dir],
        )

        # 2. Scan known cache directories — key-checked by _is_valid.
        for candidate in iter_detection_cache_candidates(
            video_path,
            artifact_base_dirs=artifact_base_dirs,
        ):
            candidate_str = str(candidate)
            if _is_valid(candidate_str):
                return str(cache_directory(candidate_str)), True

        # 3. Fallback: compute a write-target path for a replay-evidence
        #    preparation pass. It persists raw detections and every configured
        #    downstream stage needed by production-faithful replay.
        #    Include the detection method so different methods never share a cache.
        if detection_method == "yolo_obb":
            model_raw = os.path.splitext(
                os.path.basename(params.get("YOLO_MODEL_PATH", "model"))
            )[0]
            model = re.sub(r"[^A-Za-z0-9_-]", "_", model_raw)
            opt_model_name = f"yolo_{model}"
        else:
            opt_model_name = "bgsub"
        resize = int(params.get("RESIZE_FACTOR", 1.0) * 100)
        artifact_base_dir = choose_writable_artifact_base_dir(
            video_path,
            preferred_base_dirs=[csv_dir],
        )
        new_path = build_optimizer_detection_cache_path(
            video_path,
            opt_model_name,
            resize,
            artifact_base_dir=artifact_base_dir,
        )
        return str(new_path), False

    def _build_optimizer_detection_cache(
        self, video_path: str, cache_path: str, params: dict
    ):
        """Prepare replay evidence in the background and show progress.

        ``cache_path`` is used as the InferenceRunner cache **directory**
        (it holds ``detection.npz`` plus configured downstream evidence and
        cache keys), not a legacy single-file ``DetectionCache``.
        """
        from hydra_suite.trackerkit.gui.workers.param_optimizer_worker import (
            DetectionCacheBuildWorker,
        )

        self._mw._cache_builder_worker = DetectionCacheBuildWorker(
            video_path,
            cache_path,
            params,
            self._panels.setup.spin_start_frame.value(),
            self._panels.setup.spin_end_frame.value(),
        )
        self._mw._cache_builder_worker.progress_signal.connect(
            self._mw.on_progress_update
        )
        self._mw._cache_builder_worker.finished_signal.connect(
            self._mw._on_optimizer_cache_built
        )
        # After run() returns: re-apply a CPU budget deferred during the build.
        self._mw._cache_builder_worker.finished.connect(
            self._mw._on_cache_builder_thread_finished
        )
        self._mw.progress_bar.setVisible(True)
        self._mw.progress_label.setVisible(True)
        self._mw.progress_bar.setValue(0)
        self._mw.progress_label.setText("Preparing replay evidence for optimizer...")
        self._mw._cache_builder_worker.start()

    def _apply_optimized_params(self, new_params):
        """Apply a selected auto-tuner candidate to the matching UI controls."""
        apply_tracking_autotune_candidate(new_params, self._panels)

    def _open_parameter_helper(self):
        """Open the tracking parameter selection helper dialog."""
        from hydra_suite.trackerkit.gui.dialogs.parameter_helper import (
            ParameterHelperDialog,
        )

        video_path = self._panels.setup.file_line.text().strip()
        if not video_path or not os.path.exists(video_path):
            QMessageBox.warning(self._mw, "No Video", "Please load a video first.")
            return

        start_frame = self._panels.setup.spin_start_frame.value()
        end_frame = self._panels.setup.spin_end_frame.value()
        selected_frame_count = max(end_frame - start_frame + 1, 0)
        fps = float(self._panels.setup.spin_fps.value())
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        max_autotune_duration_seconds = 5 * 60

        if (selected_frame_count / fps) > max_autotune_duration_seconds:
            QMessageBox.warning(
                self._mw,
                "Range Too Large",
                "The selected range spans more than 5 minutes at the current "
                "FPS. For faster optimization, please select a smaller slice "
                "using the 'Start Frame' and 'End Frame' boxes.",
            )
            return

        from hydra_suite.trackerkit.gui.limit_guard import params_or_report_limit

        params = params_or_report_limit(
            self._mw, "Optimizer", getter=self.get_parameters_dict
        )
        if params is None:
            return

        cache_path, already_valid = self._find_or_plan_optimizer_cache_path(
            video_path, params, start_frame, end_frame
        )

        if not already_valid:
            res = QMessageBox.question(
                self._mw,
                "Replay Evidence Required",
                "No replay-evidence cache covering frames "
                f"{start_frame}\u2013{end_frame} was found.\n\n"
                "Prepare production-faithful replay evidence now?\n"
                "(This runs raw detection and any configured head-tail, CNN, "
                "pose, or AprilTag stages. No configuration save or tracking "
                "CSV output.)",
                QMessageBox.Yes | QMessageBox.No,
            )
            if res == QMessageBox.Yes:
                self._build_optimizer_detection_cache(video_path, cache_path, params)
            return  # dialog opens via _on_optimizer_cache_built when ready

        dialog = ParameterHelperDialog(
            video_path, cache_path, start_frame, end_frame, params, self._mw
        )

        if dialog.exec() == QDialog.Accepted:
            new_params = dialog.get_selected_params()
            if new_params:
                try:
                    self._apply_optimized_params(new_params)
                except AutotuneCandidateApplicationError as exc:
                    QMessageBox.warning(self._mw, "Candidate Not Applied", str(exc))
                    return
                QMessageBox.information(
                    self._mw,
                    "Parameters Applied",
                    "The selected candidate settings have been applied to the UI.",
                )

    # ── BG-subtraction auto-tuner ─────────────────────────────────────────

    def _open_bg_parameter_helper(self):
        """Open the BG-subtraction parameter auto-tuner dialog."""
        from hydra_suite.trackerkit.gui.dialogs.bg_parameter_helper import (
            BgParameterHelperDialog,
        )

        video_path = self._panels.setup.file_line.text().strip()
        if not video_path or not os.path.exists(video_path):
            QMessageBox.warning(self._mw, "No Video", "Please load a video first.")
            return

        from hydra_suite.trackerkit.gui.limit_guard import params_or_report_limit

        params = params_or_report_limit(
            self._mw, "Background helper", getter=self.get_parameters_dict
        )
        if params is None:
            return

        dialog = BgParameterHelperDialog(video_path, params, self._mw)
        if dialog.exec() == QDialog.Accepted:
            new_p = dialog.get_selected_params()
            if not new_p:
                return
            import math

            fps = max(float(self._panels.setup.spin_fps.value()), 1e-6)
            reference_body_size = float(
                self._panels.detection.spin_reference_body_size.value()
            )
            resize_factor = float(self._panels.setup.spin_resize.value())
            scaled_body_area = (
                math.pi * (reference_body_size / 2.0) ** 2 * (resize_factor**2)
            )

            # Apply optimised values back to the UI widgets
            if "BRIGHTNESS" in new_p:
                self._panels.detection.slider_brightness.setValue(
                    int(new_p["BRIGHTNESS"])
                )
            if "CONTRAST" in new_p:
                self._panels.detection.slider_contrast.setValue(
                    int(round(float(new_p["CONTRAST"]) * 100.0))
                )
            if "GAMMA" in new_p:
                self._panels.detection.slider_gamma.setValue(
                    int(round(float(new_p["GAMMA"]) * 100.0))
                )
            if "DARK_ON_LIGHT_BACKGROUND" in new_p:
                self._panels.detection.chk_dark_on_light.setChecked(
                    bool(new_p["DARK_ON_LIGHT_BACKGROUND"])
                )
            if "BACKGROUND_PRIME_FRAMES" in new_p:
                self._panels.detection.spin_bg_prime.setValue(
                    float(new_p["BACKGROUND_PRIME_FRAMES"]) / fps
                )
            if "ENABLE_ADAPTIVE_BACKGROUND" in new_p:
                self._panels.detection.chk_adaptive_bg.setChecked(
                    bool(new_p["ENABLE_ADAPTIVE_BACKGROUND"])
                )
            if "BACKGROUND_LEARNING_RATE" in new_p:
                self._panels.detection.spin_bg_learning.setValue(
                    float(new_p["BACKGROUND_LEARNING_RATE"])
                )
            if "ENABLE_LIGHTING_STABILIZATION" in new_p:
                self._panels.detection.chk_lighting_stab.setChecked(
                    bool(new_p["ENABLE_LIGHTING_STABILIZATION"])
                )
            if "LIGHTING_SMOOTH_FACTOR" in new_p:
                self._panels.detection.spin_lighting_smooth.setValue(
                    float(new_p["LIGHTING_SMOOTH_FACTOR"])
                )
            if "LIGHTING_MEDIAN_WINDOW" in new_p:
                self._panels.detection.spin_lighting_median.setValue(
                    int(new_p["LIGHTING_MEDIAN_WINDOW"])
                )
            if "THRESHOLD_VALUE" in new_p:
                self._panels.detection.spin_threshold.setValue(new_p["THRESHOLD_VALUE"])
            if "MORPH_KERNEL_SIZE" in new_p:
                self._panels.detection.spin_morph_size.setValue(
                    new_p["MORPH_KERNEL_SIZE"]
                )
            if "MIN_CONTOUR_AREA" in new_p:
                self._panels.detection.spin_min_contour.setValue(
                    new_p["MIN_CONTOUR_AREA"]
                )
            if "MAX_CONTOUR_MULTIPLIER" in new_p:
                self._panels.detection.spin_max_contour_multiplier.setValue(
                    int(new_p["MAX_CONTOUR_MULTIPLIER"])
                )
            if "ENABLE_SIZE_FILTERING" in new_p:
                self._panels.detection.chk_size_filtering.setChecked(
                    bool(new_p["ENABLE_SIZE_FILTERING"])
                )
            if "MIN_OBJECT_SIZE" in new_p and scaled_body_area > 0:
                self._panels.detection.spin_min_object_size.setValue(
                    float(new_p["MIN_OBJECT_SIZE"]) / scaled_body_area
                )
            if "MAX_OBJECT_SIZE" in new_p and scaled_body_area > 0:
                self._panels.detection.spin_max_object_size.setValue(
                    float(new_p["MAX_OBJECT_SIZE"]) / scaled_body_area
                )
            if "ENABLE_ADDITIONAL_DILATION" in new_p:
                self._panels.detection.chk_additional_dilation.setChecked(
                    new_p["ENABLE_ADDITIONAL_DILATION"]
                )
            if "DILATION_KERNEL_SIZE" in new_p:
                self._panels.detection.spin_dilation_kernel_size.setValue(
                    new_p["DILATION_KERNEL_SIZE"]
                )
            if "DILATION_ITERATIONS" in new_p:
                self._panels.detection.spin_dilation_iterations.setValue(
                    new_p["DILATION_ITERATIONS"]
                )
            if "ENABLE_CONSERVATIVE_SPLIT" in new_p:
                self._panels.detection.chk_conservative_split.setChecked(
                    new_p["ENABLE_CONSERVATIVE_SPLIT"]
                )
            if "CONSERVATIVE_KERNEL_SIZE" in new_p:
                self._panels.detection.spin_conservative_kernel.setValue(
                    new_p["CONSERVATIVE_KERNEL_SIZE"]
                )
            if "CONSERVATIVE_ERODE_ITER" in new_p:
                self._panels.detection.spin_conservative_erode.setValue(
                    new_p["CONSERVATIVE_ERODE_ITER"]
                )
            QMessageBox.information(
                self._mw,
                "Parameters Applied",
                "Detection parameters have been applied to the UI.\n"
                "Use 'Preview Detection' to verify the results.",
            )

    # =========================================================================
    # MODEL MANAGEMENT
    # =========================================================================

    def _format_yolo_model_label(self, model_path):
        """Build combo-box label for a model path, including metadata if available."""
        rel_path = make_model_path_relative(model_path)
        filename = os.path.basename(rel_path)
        metadata = get_yolo_model_metadata(rel_path) or {}

        size = metadata.get("size") or metadata.get("model_size")
        species = metadata.get("species")
        model_info = metadata.get("model_info")
        task_family = str(metadata.get("task_family", "")).strip().lower()
        usage_role = str(metadata.get("usage_role", "")).strip().lower()
        model_id = None
        if species and model_info:
            model_id = f"{species}_{model_info}"
        elif species:
            model_id = species
        suffix_parts = []
        if size:
            suffix_parts.append(str(size))
        if model_id:
            suffix_parts.append(str(model_id))
        if usage_role:
            suffix_parts.append(usage_role)
        elif task_family:
            suffix_parts.append(task_family)
        if suffix_parts:
            return f"{filename} ({', '.join(suffix_parts)})"
        return filename

    @staticmethod
    def _is_registered_yolo_model(metadata):
        if not isinstance(metadata, dict):
            return False
        return bool(
            str(metadata.get("task_family", "")).strip()
            or _normalize_usage_role(metadata.get("usage_role", ""))
        )

    @staticmethod
    def _is_in_model_dirs(model_abs, models_dir, model_dirs):
        """True when ``model_abs`` sits directly in one of ``model_dirs``."""
        parent = os.path.normcase(
            os.path.normpath(os.path.relpath(os.path.dirname(model_abs), models_dir))
        )
        return any(parent == os.path.normcase(os.path.normpath(d)) for d in model_dirs)

    @staticmethod
    def _yolo_model_matches_filter(metadata, task_family=None, usage_role=None):
        if not isinstance(metadata, dict):
            return True
        meta_task = str(metadata.get("task_family", "")).strip().lower()
        meta_role = _normalize_usage_role(metadata.get("usage_role", ""))
        if not meta_task and not meta_role:
            return True
        task_families = {
            str(value).strip().lower()
            for value in (
                task_family
                if isinstance(task_family, (list, tuple, set, frozenset))
                else (task_family,)
            )
            if str(value).strip()
        }
        usage_roles = {
            _normalize_usage_role(value)
            for value in (
                usage_role
                if isinstance(usage_role, (list, tuple, set, frozenset))
                else (usage_role,)
            )
            if str(value).strip()
        }
        if task_families and meta_task and meta_task not in task_families:
            return False
        if usage_roles and meta_role and meta_role not in usage_roles:
            return False
        return True

    def _populate_yolo_model_combo(
        self,
        combo,
        preferred_model_path=None,
        default_path="",
        include_none=False,
        task_family=None,
        usage_role=None,
        repository_dir=None,
        recursive=False,
        unregistered_dirs=None,
    ):
        """Populate a YOLO-model combo with optional metadata role filtering.

        ``unregistered_dirs`` (paths relative to the scanned directory) limits
        where a checkpoint with no registry role may come from. A recursive
        scan of the models root otherwise lists SAM, pose and classifier
        weights, which carry no role and so pass the role filter.
        """
        selected_path = preferred_model_path
        if selected_path is None:
            selected_data = combo.currentData(Qt.UserRole)
            if selected_data and selected_data not in ("__add_new__", "__none__"):
                selected_path = str(selected_data)

        entries = {}
        models_dir = str(
            repository_dir
            or get_yolo_model_repository_directory(
                task_family=task_family, usage_role=usage_role
            )
        )
        try:
            if recursive:
                local_model_paths = []
                for dirpath, _dirnames, filenames in os.walk(models_dir):
                    for fn in sorted(filenames):
                        if is_hidden_file(fn):
                            continue
                        if os.path.splitext(fn)[1].lower() in (".pt", ".pth"):
                            local_model_paths.append(os.path.join(dirpath, fn))
            else:
                local_model_paths = sorted(
                    os.path.join(models_dir, f)
                    for f in os.listdir(models_dir)
                    if os.path.splitext(f)[1].lower() in (".pt", ".pth")
                    and not is_hidden_file(f)
                )
        except Exception as e:
            logger.warning(f"Failed to list YOLO model directory '{models_dir}': {e}")
            local_model_paths = []

        for model_abs in local_model_paths:
            rel_path = make_model_path_relative(model_abs)
            metadata = get_yolo_model_metadata(rel_path) or {}
            if not self._yolo_model_matches_filter(
                metadata, task_family=task_family, usage_role=usage_role
            ):
                continue
            if unregistered_dirs is not None and not self._is_registered_yolo_model(
                metadata
            ):
                if not self._is_in_model_dirs(model_abs, models_dir, unregistered_dirs):
                    continue
            entries[rel_path] = self._format_yolo_model_label(rel_path)

        combo.blockSignals(True)
        combo.clear()
        for model_path, label in entries.items():
            combo.addItem(label, model_path)
        if include_none:
            combo.insertItem(0, "— None —", "__none__")
        combo.addItem("＋ Add New Model…", "__add_new__")
        combo.blockSignals(False)

        self._set_model_selection_for_selector(
            combo, selected_path, default_path=default_path
        )

    def _set_model_selection_for_selector(self, combo, model_path, default_path=""):
        target_path = make_model_path_relative(model_path or "")
        if not target_path:
            target_path = str(default_path or "")
        for i in range(combo.count()):
            item_data = combo.itemData(i, Qt.UserRole)
            if item_data == target_path:
                combo.setCurrentIndex(i)
                return
        none_idx = combo.findData("__none__", Qt.UserRole)
        if none_idx >= 0:
            combo.setCurrentIndex(none_idx)
        else:
            combo.setCurrentIndex(0)

    def _get_selected_model_path_from_selector(self, combo, default_path=""):
        selected_data = combo.currentData(Qt.UserRole)
        if selected_data and selected_data not in ("__add_new__", "__none__"):
            return str(selected_data)
        return str(default_path or "")

    @staticmethod
    def _selector_has_removable_model(combo) -> bool:
        """Return True when the selector currently points at a stored model."""
        selected_data = combo.currentData(Qt.UserRole)
        return bool(selected_data and selected_data not in ("__add_new__", "__none__"))

    def _confirm_and_remove_repository_model(
        self, model_path: object, *, model_kind: str = "model"
    ) -> bool:
        """Confirm and remove a specific stored model from the local repository."""
        stored_path = str(model_path or "").strip()
        if not stored_path:
            return False

        display_name = os.path.basename(stored_path.rstrip("/\\")) or stored_path
        reply = QMessageBox.question(
            self._mw,
            f"Remove {model_kind}",
            f"Remove this {model_kind} from the local repository?\n\n"
            f"{display_name}\n\n"
            "This deletes the stored model and removes any registry entry. "
            "This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return False

        try:
            removed = remove_model_from_repository(stored_path)
        except Exception as exc:
            logger.error("Failed to remove %s '%s': %s", model_kind, stored_path, exc)
            QMessageBox.warning(
                self._mw,
                f"Remove {model_kind}",
                f"Could not remove the selected {model_kind}:\n{exc}",
            )
            return False

        if not removed:
            QMessageBox.warning(
                self._mw,
                f"Remove {model_kind}",
                f"The selected {model_kind} could not be removed.",
            )
            return False

        logger.info("Removed %s from repository: %s", model_kind, stored_path)
        return True

    def _import_yolo_model_to_repository(
        self,
        source_path,
        task_family=None,
        usage_role=None,
        repository_dir=None,
    ):
        """Import a YOLO model file into the repository with metadata."""
        src = str(source_path or "")
        if not src or not os.path.exists(src):
            return None

        src_abs = os.path.abspath(src)
        models_dir = str(
            repository_dir
            or get_yolo_model_repository_directory(
                task_family=task_family, usage_role=usage_role
            )
        )
        try:
            rel_existing = os.path.relpath(src_abs, models_dir)
            if not rel_existing.startswith(".."):
                return make_model_path_relative(src_abs)
        except Exception:
            pass

        now_preview = datetime.now()
        dlg = QDialog(self._mw)
        dlg.setWindowTitle("Model Metadata")
        dlg_layout = QVBoxLayout(dlg)
        dlg_form = QFormLayout()

        size_combo = QComboBox(dlg)
        size_combo.addItems(["26n", "26s", "26m", "26l", "26x", "custom", "unknown"])
        size_combo.setCurrentText("26s")
        dlg_form.addRow("YOLO model size:", size_combo)

        stem_tokens = [t for t in Path(src).stem.replace("-", "_").split("_") if t]
        default_species = (
            _sanitize_model_token(stem_tokens[0]) if stem_tokens else "species"
        )
        default_info = (
            _sanitize_model_token("_".join(stem_tokens[1:]))
            if len(stem_tokens) > 1
            else "model"
        )

        species_line = QLineEdit(default_species, dlg)
        species_line.setPlaceholderText("species")
        dlg_form.addRow("Model species:", species_line)

        info_line = QLineEdit(default_info, dlg)
        info_line.setPlaceholderText("model-info")
        dlg_form.addRow("Model info:", info_line)

        ts_label = QLabel(now_preview.isoformat(timespec="seconds"), dlg)
        ts_label.setToolTip("Timestamp applied when model is added to repository")
        dlg_form.addRow("Added timestamp:", ts_label)

        dlg_layout.addLayout(dlg_form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dlg)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        dlg_layout.addWidget(buttons)

        if dlg.exec() != QDialog.Accepted:
            return None

        model_size = size_combo.currentText().strip() or "unknown"
        model_species = _sanitize_model_token(species_line.text())
        model_info = _sanitize_model_token(info_line.text())
        if not model_species or not model_info:
            QMessageBox.warning(
                self._mw,
                "Invalid Metadata",
                "Species and model info must both be provided.",
            )
            return None

        now = datetime.now()
        timestamp_token = now.strftime("%Y%m%d-%H%M%S")
        added_at = now.isoformat(timespec="seconds")
        ext = os.path.splitext(src)[1].lower() or ".pt"

        model_slug = f"{model_species}_{model_info}"
        base_name = f"{timestamp_token}_{model_size}_{model_slug}"
        dest_path = os.path.join(models_dir, f"{base_name}{ext}")
        counter = 1
        while os.path.exists(dest_path):
            dest_path = os.path.join(models_dir, f"{base_name}_{counter}{ext}")
            counter += 1

        try:
            shutil.copy2(src, dest_path)
        except Exception as e:
            logger.error(f"Failed to copy model to repository: {e}")
            QMessageBox.warning(
                self._mw,
                "Import Failed",
                f"Could not import model into repository:\n{e}",
            )
            return None

        try:
            copy_model_metadata_sidecars(Path(src), Path(dest_path))
        except Exception as exc:  # sidecars are best-effort, weights are not
            logger.warning("Could not copy model metadata sidecars: %s", exc)

        rel_path = make_model_path_relative(dest_path)
        metadata = {
            "size": model_size,
            "species": model_species,
            "model_info": model_info,
            "added_at": added_at,
            "source_path": src,
            "stored_filename": os.path.basename(dest_path),
        }
        if task_family:
            metadata["task_family"] = str(task_family).strip().lower()
        if usage_role:
            metadata["usage_role"] = str(usage_role).strip().lower()
        imported_meta = read_slice_meta(dest_path)
        if imported_meta:
            metadata["slice_profiles"] = profile_summary(imported_meta)
        register_yolo_model(rel_path, metadata)
        logger.info(f"Imported model to repository: {dest_path}")
        return rel_path

    def _populate_pose_model_combo(self, combo, backend, preferred_model_path=None):
        """Populate the pose model combo for the given backend."""
        selected_path = preferred_model_path
        if selected_path is None:
            selected_data = combo.currentData(Qt.UserRole)
            if selected_data and selected_data not in ("__add_new__", "__none__"):
                selected_path = str(selected_data)

        backend_key = (
            "sleap"
            if backend == "sleap"
            else ("vitpose" if backend == "vitpose" else "yolo")
        )
        repo_dir = get_pose_models_directory(backend_key)
        os.makedirs(repo_dir, exist_ok=True)

        entries = {}
        try:
            if backend_key == "sleap":
                for name in sorted(os.listdir(repo_dir)):
                    full = os.path.join(repo_dir, name)
                    if os.path.isdir(full) and not is_hidden_file(name):
                        rel = make_pose_model_path_relative(full)
                        entries[rel] = name
            else:
                for fn in sorted(os.listdir(repo_dir)):
                    if os.path.splitext(fn)[1].lower() in (
                        ".pt",
                        ".pth",
                    ) and not is_hidden_file(fn):
                        full = os.path.join(repo_dir, fn)
                        rel = make_pose_model_path_relative(full)
                        entries[rel] = self._format_yolo_model_label(rel)
        except Exception as e:
            logger.warning(f"Failed to list pose model directory '{repo_dir}': {e}")

        combo.blockSignals(True)
        combo.clear()
        for path, label in entries.items():
            combo.addItem(label, path)
        combo.insertItem(0, "— None —", "__none__")
        combo.addItem("＋ Add New Model…", "__add_new__")
        combo.blockSignals(False)

        self._set_model_selection_for_selector(combo, selected_path, default_path="")

    def _refresh_pose_model_combo(self, preferred_model_path=None):
        """Refresh the pose model combo for the current backend."""
        if not hasattr(self._mw, "_identity_panel"):
            return
        backend = self._mw._current_pose_backend_key()
        self._populate_pose_model_combo(
            self._mw._identity_panel.combo_pose_model,
            backend=backend,
            preferred_model_path=preferred_model_path,
        )
        self._mw._identity_panel._sync_pose_model_remove_button()

    def _handle_add_new_yolo_model(
        self,
        combo,
        refresh_callback,
        selection_callback,
        task_family,
        usage_role,
        dialog_title,
        repository_dir=None,
    ):
        """Browse for a model, import it, refresh the combo, and select it."""
        prev_data = None
        for i in range(combo.count()):
            d = combo.itemData(i, Qt.UserRole)
            if d not in ("__add_new__", "__none__", None):
                prev_data = d
                break

        start_dir = str(
            repository_dir
            or get_yolo_model_repository_directory(
                task_family=task_family, usage_role=usage_role
            )
        )
        from hydra_suite.utils.file_dialogs import HydraFileDialog as QFileDialog

        fp, _ = QFileDialog.getOpenFileName(
            self._mw,
            dialog_title,
            start_dir,
            "PyTorch Model Files (*.pt *.pth);;All Files (*)",
        )
        if not fp:
            combo.blockSignals(True)
            self._set_model_selection_for_selector(combo, prev_data)
            combo.blockSignals(False)
            return

        selected_abs = os.path.abspath(fp)
        try:
            rel_existing = os.path.relpath(selected_abs, start_dir)
            is_in_repo = not rel_existing.startswith("..")
        except (ValueError, TypeError):
            is_in_repo = False

        if is_in_repo:
            final_path = make_model_path_relative(selected_abs)
        else:
            final_path = self._import_yolo_model_to_repository(
                selected_abs,
                task_family=task_family,
                usage_role=usage_role,
                repository_dir=start_dir,
            )
            if not final_path:
                combo.blockSignals(True)
                self._set_model_selection_for_selector(combo, prev_data)
                combo.blockSignals(False)
                return
            QMessageBox.information(
                self._mw,
                "Model Added",
                f"Model added to repository:\n{os.path.basename(final_path)}",
            )

        refresh_callback(preferred_model_path=final_path)
        selection_callback(final_path)

    def _handle_remove_selected_yolo_model(
        self,
        combo,
        refresh_callback,
        selection_callback,
        *,
        model_kind: str = "model",
    ) -> None:
        """Remove the currently selected repository-backed YOLO/classification model."""
        if not self._selector_has_removable_model(combo):
            return

        selected_path = str(combo.currentData(Qt.UserRole) or "").strip()
        if not self._confirm_and_remove_repository_model(
            selected_path,
            model_kind=model_kind,
        ):
            return

        refresh_callback(preferred_model_path="")
        selection_callback("")

    def _handle_add_new_pose_model(self):
        """Browse for a pose model, import it if outside repo, refresh combo, and select it."""
        from hydra_suite.core.inference.model_paths import (
            get_pose_models_directory,
            make_pose_model_path_relative,
        )
        from hydra_suite.utils.file_dialogs import HydraFileDialog as _QFileDialog

        combo = getattr(self._mw, "combo_pose_model", None)
        prev_data = None
        if combo is not None:
            for i in range(combo.count()):
                d = combo.itemData(i, Qt.UserRole)
                if d and d not in ("__add_new__", "__none__"):
                    prev_data = d
                    break

        def _restore():
            if combo is not None:
                combo.blockSignals(True)
                self._set_model_selection_for_selector(combo, prev_data)
                combo.blockSignals(False)

        from hydra_suite.core.inference.model_paths import resolve_pose_model_path

        backend = (
            self._mw._identity_panel.combo_pose_model_type.currentText().strip().lower()
        )
        backend_key = (
            "sleap"
            if backend == "sleap"
            else ("vitpose" if backend == "vitpose" else "yolo")
        )
        current = self._mw._pose_model_path_for_backend(backend)
        if current:
            resolved_current = str(resolve_pose_model_path(current, backend=backend))
            from pathlib import Path as _Path

            start = (
                resolved_current
                if os.path.isdir(resolved_current)
                else (os.path.dirname(resolved_current) or str(_Path.home()))
            )
        else:
            start = get_pose_models_directory(backend_key)

        if backend == "sleap":
            selected = _QFileDialog.getExistingDirectory(
                self._mw, "Select SLEAP Model Directory", start
            )
            if not selected:
                _restore()
                return
            selected_abs = os.path.abspath(selected)
            pose_root = get_pose_models_directory(backend_key)
            try:
                rel_path = os.path.relpath(selected_abs, pose_root)
                is_in_repo = not rel_path.startswith("..")
            except (ValueError, TypeError):
                is_in_repo = False
            if is_in_repo:
                final_path = make_pose_model_path_relative(selected_abs)
            else:
                final_path = self._import_pose_model_to_repository(
                    selected_abs, backend=backend_key
                )
                if not final_path:
                    _restore()
                    return
                QMessageBox.information(
                    self._mw,
                    "Model Added",
                    f"SLEAP model added to repository:\n{final_path}",
                )
            self._mw._set_pose_model_path_for_backend(
                final_path, backend=backend, update_combo=True
            )
            return

        selected, _ = _QFileDialog.getOpenFileName(
            self._mw,
            "Select Pose Weights",
            start,
            "PyTorch Weights (*.pt *.pth);;All Files (*)",
        )
        if not selected:
            _restore()
            return
        selected_abs = os.path.abspath(selected)
        pose_root = get_pose_models_directory(backend_key)
        try:
            rel_path = os.path.relpath(selected_abs, pose_root)
            is_in_repo = not rel_path.startswith("..")
        except (ValueError, TypeError):
            is_in_repo = False
        if is_in_repo:
            final_path = make_pose_model_path_relative(selected_abs)
        else:
            final_path = self._import_pose_model_to_repository(
                selected_abs, backend=backend_key
            )
            if not final_path:
                _restore()
                return
            QMessageBox.information(
                self._mw,
                "Model Added",
                f"Pose model added to repository:\n{final_path}",
            )
        self._mw._set_pose_model_path_for_backend(
            final_path, backend=backend, update_combo=True
        )

    def _handle_remove_selected_pose_model(self) -> None:
        """Remove the currently selected pose model or SLEAP model directory."""
        if not hasattr(self._mw, "_identity_panel"):
            return

        combo = self._mw._identity_panel.combo_pose_model
        if not self._selector_has_removable_model(combo):
            return

        backend = self._mw._current_pose_backend_key()
        model_kind = "SLEAP model" if backend == "sleap" else "pose model"
        selected_path = str(combo.currentData(Qt.UserRole) or "").strip()
        if not self._confirm_and_remove_repository_model(
            selected_path,
            model_kind=model_kind,
        ):
            return

        self._mw._set_pose_model_path_for_backend(
            "", backend=backend, update_combo=True
        )

    def _import_pose_model_to_repository(self, source_path, backend="yolo"):
        """Copy a selected pose model into models/pose/{YOLO|SLEAP|ViTPose} and return relative path."""
        import shutil as _shutil
        from pathlib import Path as _Path

        from hydra_suite.core.inference.model_paths import (
            get_pose_models_directory,
            make_pose_model_path_relative,
        )

        src = str(source_path or "").strip()
        if not src or not os.path.exists(src):
            return None

        bk = str(backend).strip().lower()
        backend_key = (
            "sleap" if bk == "sleap" else ("vitpose" if bk == "vitpose" else "yolo")
        )
        dest_dir = get_pose_models_directory(backend_key)

        try:
            src_path = _Path(src).expanduser().resolve()
        except Exception:
            src_path = _Path(src)

        try:
            rel_existing = os.path.relpath(
                str(src_path), str(_Path(dest_dir).resolve())
            )
            if not rel_existing.startswith(".."):
                return make_pose_model_path_relative(str(src_path))
        except Exception:
            pass

        now_preview = datetime.now()
        dlg = QDialog(self._mw)
        dlg.setWindowTitle("Pose Model Metadata")
        dlg_layout = QVBoxLayout(dlg)
        dlg_form = QFormLayout()

        stem_tokens = [t for t in src_path.stem.replace("-", "_").split("_") if t]
        default_species = (
            _sanitize_model_token(stem_tokens[0]) if stem_tokens else "species"
        )
        default_info = (
            _sanitize_model_token("_".join(stem_tokens[1:]))
            if len(stem_tokens) > 1
            else "model"
        )

        size_combo = None
        type_line = None
        if backend_key == "yolo":
            size_combo = QComboBox(dlg)
            size_combo.addItems(
                ["26n", "26s", "26m", "26l", "26x", "custom", "unknown"]
            )
            size_combo.setCurrentText("26s")
            dlg_form.addRow("YOLO model size:", size_combo)
        else:
            default_type = _sanitize_model_token(src_path.name) or "sleap_model"
            type_line = QLineEdit(default_type, dlg)
            type_line.setPlaceholderText("model-type")
            dlg_form.addRow("Model type:", type_line)

        species_line = QLineEdit(default_species, dlg)
        species_line.setPlaceholderText("species")
        dlg_form.addRow("Model species:", species_line)

        info_line = QLineEdit(default_info, dlg)
        info_line.setPlaceholderText("model-info")
        dlg_form.addRow("Model info:", info_line)

        ts_label = QLabel(now_preview.isoformat(timespec="seconds"), dlg)
        ts_label.setToolTip("Timestamp applied when model is added to repository")
        dlg_form.addRow("Added timestamp:", ts_label)

        dlg_layout.addLayout(dlg_form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dlg)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        dlg_layout.addWidget(buttons)

        if dlg.exec() != QDialog.Accepted:
            return None

        model_species = _sanitize_model_token(species_line.text())
        model_info = _sanitize_model_token(info_line.text())
        if not model_species or not model_info:
            QMessageBox.warning(
                self._mw,
                "Invalid Metadata",
                "Species and model info must both be provided.",
            )
            return None

        now = datetime.now()
        timestamp = now.strftime("%Y%m%d-%H%M%S")
        if backend_key == "sleap":
            model_type = _sanitize_model_token(type_line.text()) if type_line else ""
            if not model_type:
                QMessageBox.warning(
                    self._mw,
                    "Invalid Metadata",
                    "SLEAP model type must be provided.",
                )
                return None
            target_name = f"{timestamp}_{model_type}_{model_species}_{model_info}"
            dest_path = _Path(dest_dir) / target_name
            counter = 1
            while dest_path.exists():
                dest_path = _Path(dest_dir) / f"{target_name}_{counter}"
                counter += 1
            try:
                _shutil.copytree(
                    src_path,
                    dest_path,
                    ignore=lambda _d, names: [n for n in names if is_hidden_file(n)],
                )
            except Exception as exc:
                logger.error("Failed to copy SLEAP model directory: %s", exc)
                QMessageBox.warning(
                    self._mw,
                    "Import Failed",
                    f"Could not import SLEAP model directory:\n{exc}",
                )
                return None
            return make_pose_model_path_relative(str(dest_path))

        model_size = size_combo.currentText().strip() if size_combo else "unknown"
        model_size = _sanitize_model_token(model_size) or "unknown"
        ext = src_path.suffix or ".pt"
        target_name = f"{timestamp}_{model_size}_{model_species}_{model_info}{ext}"
        dest_path = _Path(dest_dir) / target_name
        counter = 1
        while dest_path.exists():
            dest_path = (
                _Path(dest_dir)
                / f"{timestamp}_{model_size}_{model_species}_{model_info}_{counter}{ext}"
            )
            counter += 1
        try:
            _shutil.copy2(src_path, dest_path)
        except Exception as exc:
            logger.error("Failed to copy pose model: %s", exc)
            QMessageBox.warning(
                self._mw,
                "Import Failed",
                f"Could not import pose model:\n{exc}",
            )
            return None
        return make_pose_model_path_relative(str(dest_path))
