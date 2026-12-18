"""Fail early for settings that would strand workers or produce invalid frames."""
import math
import threading
from collections.abc import Callable
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output"
TEMP_DIR = PROJECT_ROOT / "temp"
TEMP_STAGING_DIR = TEMP_DIR / "staging"
TEMP_BATCHES_DIR = TEMP_DIR / "batches"
TEMP_SCRIPTS_DIR = TEMP_DIR / "scripts"
LOGS_DIR = PROJECT_ROOT / "logs"
DB_PATH = PROJECT_ROOT / "data" / "vlog.db"

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
CONFIG_PATH = DEFAULT_CONFIG_PATH

SETTINGS: dict = {}
_config_lock = threading.RLock()
SOFTWARE_RENDER_POLICIES = {"cpu_only", "software"}


def uses_software_pipeline(config: dict) -> bool:
    return config.get("pipeline", {}).get("render_gpu_policy") in SOFTWARE_RENDER_POLICIES


def load_config(
    config_path: str | Path | None = None,
    reload: bool = False,
    *,
    prepare: Callable[[dict], dict] | None = None,
) -> dict:
    """Load, optionally prepare, and validate settings before publishing them."""
    global SETTINGS, CONFIG_PATH
    with _config_lock:
        if config_path is not None:
            CONFIG_PATH = Path(config_path).resolve()
            reload = True
        if SETTINGS and not reload:
            return SETTINGS
        if not CONFIG_PATH.exists():
            raise FileNotFoundError(f"config not found: {CONFIG_PATH}")
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            candidate = yaml.safe_load(f) or {}
        from src.core.profiles import resolve_profile_config
        candidate = resolve_profile_config(candidate)
        if prepare is not None:
            candidate = prepare(candidate)
        validate_config(candidate)
        SETTINGS = candidate

        for d in [OUTPUT_DIR, TEMP_DIR, TEMP_STAGING_DIR, TEMP_BATCHES_DIR, TEMP_SCRIPTS_DIR, LOGS_DIR, DB_PATH.parent]:
            d.mkdir(parents=True, exist_ok=True)

        return SETTINGS


def _check_bool(cfg: dict, section: str, key: str) -> None:
    sec = cfg.get(section, {})
    if isinstance(sec, dict) and key in sec and not isinstance(sec[key], bool):
        raise ValueError(f"{section}.{key} must be a boolean")


def _check_int(
    cfg: dict, section: str, key: str, *, min_val: int | None = None, max_val: int | None = None,
) -> None:
    sec = cfg.get(section, {})
    if not isinstance(sec, dict) or key not in sec:
        return
    val = sec[key]
    bad_type = isinstance(val, bool) or not isinstance(val, (int, float)) or int(val) != float(val)
    if min_val is not None and max_val is not None:
        if bad_type or not (min_val <= int(val) <= max_val):
            raise ValueError(f"{section}.{key} must be an integer between {min_val} and {max_val}")
        return
    if min_val == 1 and max_val is None:
        if bad_type or int(val) < 1:
            raise ValueError(f"{section}.{key} must be a positive integer")
        return
    if bad_type:
        raise ValueError(f"{section}.{key} must be an integer")
    if min_val == 0 and int(val) < 0:
        raise ValueError(f"{section}.{key} must be non-negative")


def _check_float(
    cfg: dict, section: str, key: str, *,
    min_val: float | None = None, max_val: float | None = None,
    strict_min: bool = False, allow_none: bool = False,
) -> None:
    sec = cfg.get(section, {})
    if not isinstance(sec, dict) or key not in sec:
        return
    val = sec[key]
    if val is None and allow_none:
        return
    bad_num = isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val))
    if min_val is not None and max_val is not None:
        if bad_num or (float(val) <= min_val if strict_min else float(val) < min_val) or float(val) > max_val:
            raise ValueError(f"{section}.{key} must be between {min_val} and {max_val}")
        return
    if bad_num:
        raise ValueError(f"{section}.{key} must be a finite number")
    fval = float(val)
    if min_val == 0.0 and strict_min and fval <= 0.0:
        raise ValueError(f"{section}.{key} must be positive and finite")
    if min_val == 0.0 and not strict_min and fval < 0.0:
        raise ValueError(f"{section}.{key} must be non-negative and finite")
    if min_val is not None and (fval <= min_val if strict_min else fval < min_val):
        raise ValueError(f"{section}.{key} must be >= {min_val} and finite")


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    for section, key in (
        ("detection", "iframe_prescreen_enabled"),
        ("scheduler", "work_stealing_enabled"),
        ("scheduler", "steal_enabled"),
        ("recovery", "skip_corrupt"),
        ("render", "cleanup_batches_on_success"),
        ("render", "night_sparse_enabled"),
        ("segment", "adaptive_stationary_speed"),
    ):
        _check_bool(config, section, key)

    for section, key, lo, hi, strict_lo, allow_none in (
        ("detection", "iframe_min_file_duration", 0.0, None, False, False),
        ("detection", "iframe_energy_margin", 0.10, 1.00, False, False),
        ("detection", "iframe_burst_ratio", 1.00, 5.00, False, False),
        ("detection", "iframe_window_padding", 1.0, 10.0, False, False),
        ("detection", "iframe_window_gap_merge", 1.0, 20.0, False, False),
        ("detection", "iframe_fallback_active_ratio", 0.20, 0.90, False, False),
        ("scheduler", "steal_sublongest_min_duration", 0.0, None, True, True),
        ("scheduler", "steal_sublongest_max_duration", 0.0, None, True, True),
        ("render", "night_sparse_min_duration_s", 4.0, None, False, True),
        ("render", "dynamic_coalesce_gap_s", 0.0, None, False, True),
        ("render", "virtual_concat_max_decode_ratio", 0.0, 1.0, True, True),
    ):
        _check_float(config, section, key, min_val=lo, max_val=hi, strict_min=strict_lo, allow_none=allow_none)

    for section, key, lo, hi in (
        ("detection", "iframe_max_isolated_windows", 1, 32),
        ("scheduler", "steal_backlog_threshold", 1, None),
        ("scheduler", "steal_vram_margin_mb", 1, None),
        ("logging", "retention_days", 1, None),
        ("detection", "cpu_decode_threads", 0, None),
    ):
        _check_int(config, section, key, min_val=lo, max_val=hi)

    sched_cfg = config.get("scheduler", {})
    if isinstance(sched_cfg, dict):
        min_dur = sched_cfg.get("steal_sublongest_min_duration")
        max_dur = sched_cfg.get("steal_sublongest_max_duration")
        if min_dur is not None and max_dur is not None and float(min_dur) >= float(max_dur):
            raise ValueError("scheduler.steal_sublongest_min_duration cannot be greater than or equal to steal_sublongest_max_duration")

    qsv = config.get("output", {}).get("qsv", {})
    if qsv.get("maxrate") or qsv.get("bufsize"):
        raise ValueError("QSV ICQ uses global_quality; remove maxrate/bufsize to avoid CQP fallback")

    positive = {
        "hardware": ("max_nv_concurrency", "max_qsv_concurrency", "max_qsv_analysis_concurrency", "max_qsv_render_concurrency", "max_io_concurrency"),
        "scheduler": ("max_nv_decoders",),
        "detection": ("prescreen_parallel", "analysis_max_workers", "analysis_buffer_mb", "prescreen_segments", "analysis_fps", "prescreen_diff_threshold", "motion_sensitivity"),
        "render": ("batch_max_files", "max_concurrency", "inactivity_timeout_s", "qsv_timeout_s", "static_sample_window_s", "dynamic_window_max_s"),
        "segment": ("min_motion_duration", "min_static_duration", "static_keyframe_interval", "keyframe_display_duration", "min_static_display_duration", "max_static_display_duration"),
        "audio_vad": ("window_ms", "sample_rate"),
        "yolo": ("batch_size", "sample_fps", "max_frames_per_file"),
        "output": ("fps",),
    }
    for section, keys in positive.items():
        for key in keys:
            _check_float(config, section, key, min_val=0.0, strict_min=True, allow_none=(key == "max_static_display_duration"))

    from src.core.profiles import PROFILES
    allowed_profiles = set(PROFILES.keys())
    det_profile = config.get("detection", {}).get("profile")
    if det_profile is not None and det_profile not in allowed_profiles:
        raise ValueError(f"Unsupported detection.profile: {det_profile}")
    cam_cfg = config.get("cameras", {})
    if isinstance(cam_cfg, dict):
        for cam_key, cam_val in cam_cfg.items():
            if isinstance(cam_val, dict):
                p = cam_val.get("profile")
                if p is not None and p not in allowed_profiles:
                    raise ValueError(f"cameras.{cam_key}.profile unsupported: {p}")
                sens = cam_val.get("motion_sensitivity")
                if sens is not None and (not math.isfinite(float(sens)) or float(sens) <= 0):
                    raise ValueError(f"cameras.{cam_key}.motion_sensitivity must be positive")

    modes = {
        ("detection", "prescreen_mode"): {"keyframes", "auto", "legacy_seek"},
        ("pipeline", "prescreen_gpu_policy"): {"qsv_only", "cuda_only", "alternating"},
        ("pipeline", "render_gpu_policy"): {"heterogeneous", "nv_only", "qsv_only"} | SOFTWARE_RENDER_POLICIES,
        ("render", "static_mode"): {"hybrid_keyframe", "continuous"},
    }
    for (section, key), allowed in modes.items():
        value = config.get(section, {}).get(key)
        if value is not None and value not in allowed:
            raise ValueError(f"Unsupported {section}.{key}: {value}")

    render_policy = config.get("pipeline", {}).get("render_gpu_policy")
    render_conc = config.get("render", {}).get("max_concurrency")
    if uses_software_pipeline(config) and render_conc is not None and float(render_conc) < 1:
        raise ValueError("software rendering requires render.max_concurrency >= 1")
    if render_policy == "heterogeneous" and render_conc is not None:
        if int(render_conc) < 2:
            raise ValueError("pipeline.render_gpu_policy 'heterogeneous' requires render.max_concurrency >= 2")
        if int(render_conc) > 3:
            raise ValueError("heterogeneous rendering supports at most 3 workers (2 NVENC + 1 QSV)")

    hw = config.get("hardware", {})
    qsv_total = hw.get("max_qsv_concurrency")
    qsv_analysis = hw.get("max_qsv_analysis_concurrency")
    if qsv_total is not None and qsv_analysis is not None and float(qsv_analysis) > float(qsv_total):
        raise ValueError("hardware.max_qsv_analysis_concurrency cannot exceed max_qsv_concurrency")
    qsv_render = hw.get("max_qsv_render_concurrency")
    if qsv_total is not None and qsv_analysis is not None and qsv_render is not None and int(qsv_analysis) + int(qsv_render) > int(qsv_total):
        raise ValueError("QSV analysis + render concurrency cannot exceed max_qsv_concurrency")

    for section, keys in {
        "hardware": ("max_nv_concurrency", "max_qsv_concurrency", "max_qsv_analysis_concurrency", "max_qsv_render_concurrency", "max_io_concurrency"),
        "scheduler": ("max_nv_decoders",),
        "detection": ("prescreen_parallel", "analysis_max_workers"),
        "render": ("batch_max_files", "max_concurrency"),
    }.items():
        for key in keys:
            _check_int(config, section, key)

    seg_cfg = config.get("segment", {})
    min_disp, max_disp = seg_cfg.get("min_static_display_duration"), seg_cfg.get("max_static_display_duration")
    if min_disp is not None and max_disp is not None and float(min_disp) > float(max_disp):
        raise ValueError("segment.min_static_display_duration cannot exceed max_static_display_duration")
    for name, rate in config.get("detection", {}).get("analysis_fps_tiers", {}).items():
        if not 0.5 <= float(rate) <= 5:
            raise ValueError(f"analysis_fps_tiers.{name} must be between 0.5 and 5")
    for section, key in (("detection", "analysis_resolution"), ("detection", "prescreen_resolution"), ("output", "resolution")):
        value = config.get(section, {}).get(key)
        if value:
            width, height = (int(v) for v in value.lower().split("x"))
            if min(width, height) <= 0 or width % 2 or height % 2:
                raise ValueError(f"{section}.{key} requires positive even dimensions")
