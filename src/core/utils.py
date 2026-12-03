import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

import src.core.config as _config
from src.core.config import (
    PROJECT_ROOT,
    OUTPUT_DIR,
    TEMP_DIR,
    TEMP_STAGING_DIR,
    TEMP_BATCHES_DIR,
    TEMP_SCRIPTS_DIR,
    LOGS_DIR,
    DB_PATH,
)

CONFIG_PATH: Path
SETTINGS: dict


def size_metrics(size_bytes: int | float) -> dict[str, float | int]:
    """Return explicitly labelled decimal and binary file-size units."""
    size = max(0, int(size_bytes))
    return {
        "output_size_bytes": size,
        "output_size_mb": round(size / 1_000_000, 2),
        "output_size_mib": round(size / (1024 * 1024), 2),
        "output_size_gb": round(size / 1_000_000_000, 3),
    }


def load_config(
    config_path: str | Path | None = None,
    reload: bool = False,
    *,
    prepare: Callable[[dict], dict] | None = None,
) -> dict:
    # Legacy assignments are explicit overrides, not a second configuration cache.
    # Consume them under the loader's lock; ordinary reads delegate via __getattr__.
    with _config._config_lock:
        for name in ("CONFIG_PATH", "SETTINGS"):
            if name in globals():
                setattr(_config, name, globals().pop(name))
        return _config.load_config(config_path=config_path, reload=reload, prepare=prepare)


def __getattr__(name):
    if name in ("CONFIG_PATH", "SETTINGS"):
        return getattr(_config, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")



_active_dashboard = None
_dashboard_lock = threading.Lock()


def register_dashboard(dashboard) -> None:
    """注册活跃的终端仪表盘实例，用于实时告警联动。"""
    global _active_dashboard
    with _dashboard_lock:
        _active_dashboard = dashboard


def unregister_dashboard() -> None:
    """注销终端仪表盘实例。"""
    global _active_dashboard
    with _dashboard_lock:
        _active_dashboard = None


class ContextualFormatter(logging.Formatter):
    """支持自动回退的子系统上下文日志格式化器。"""

    def format(self, record: logging.LogRecord) -> str:
        if not hasattr(record, "subsystem"):
            # 未显式指定子系统时，使用子 logger 名或调用模块名
            name_parts = record.name.split(".")
            record.subsystem = name_parts[-1] if len(name_parts) > 1 else record.module
        return super().format(record)


class JsonLinesFormatter(logging.Formatter):
    """结构化 JSONL 日志格式化器。"""

    def format(self, record: logging.LogRecord) -> str:
        import json
        log_obj = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)) + f".{int(record.msecs):03d}",
            "level": record.levelname,
            "subsystem": getattr(record, "subsystem", record.module),
            "logger": record.name,
            "message": record.getMessage(),
            "caller": f"{record.filename}:{record.lineno}",
        }
        from src.core.run_observation import log_context
        log_obj.update(log_context())
        for key in ("event", "run_id", "worker", "phase", "status", "counts", "retained", "queue_wait_s", "duration_s", "reason", "date", "cam", "batch", "expected_frames", "actual_frames", "disposition"):
            if hasattr(record, key):
                if key == "batch" and key in log_obj and isinstance(getattr(record, key), str):
                    log_obj["artifact"] = record.batch
                else:
                    log_obj[key] = getattr(record, key)
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_obj, ensure_ascii=False)


class RichConsoleBridgeHandler(logging.Handler):
    """
    智能富文本控制台日志桥接器：
    - 当 Live 仪表盘激活时：将 WARNING/ERROR 汇流到仪表盘告警面板，避免破坏终端布局；
    - 当无 Live 仪表盘时：通过 Rich 格式化输出彩色控制台日志。
    """

    def __init__(self, level=logging.WARNING):
        super().__init__(level=level)
        self.normal_level = level
        from rich.console import Console
        self._console = Console(stderr=True)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if (record.levelno < self.normal_level
                    and not getattr(record, "startup_progress", False)):
                return
            self.format(record)
            with _dashboard_lock:
                dash = _active_dashboard

            if dash is not None:
                # 仪表盘处于激活态：仅将告警与异常送入跑马灯
                if record.levelno >= logging.WARNING:
                    brief = f"[{record.levelname}] {record.getMessage()}"
                    dash.add_alert(brief, key=getattr(record, "reason", None))
            else:
                # 仪表盘未激活：直接着色输出到终端
                color = "white"
                if record.levelno >= logging.ERROR:
                    color = "bold red"
                elif record.levelno >= logging.WARNING:
                    color = "yellow"
                elif record.levelno == logging.INFO:
                    color = "cyan"

                sub = getattr(record, "subsystem", "core")
                self._console.print(f"[{color}][{record.levelname:<5}][/{color}] [dim]\\[{sub}][/dim] {record.getMessage()}")
        except Exception:
            self.handleError(record)


class SubsystemAdapter(logging.LoggerAdapter):
    """自动绑定子系统名称的 Logger 适配器。"""

    def process(self, msg, kwargs):
        extra = kwargs.get("extra", {})
        if "subsystem" not in extra:
            extra["subsystem"] = self.extra.get("subsystem", "core")
        kwargs["extra"] = extra
        return msg, kwargs


def get_logger(subsystem: str = "core") -> logging.LoggerAdapter:
    """获取绑定了指定子系统上下文的 Logger 适配器。"""
    base_logger = logging.getLogger("homevlog")
    if not base_logger.handlers:
        setup_logging()
    return SubsystemAdapter(base_logger, {"subsystem": subsystem})


def cleanup_stale_logs(retention_days: int = 7) -> int:
    """清理 logs/ 运行子目录下超过 retention_days 天的历史日志文件（保留 logs/perf 基准遥测）。"""
    if not LOGS_DIR.exists():
        return 0
    now = time.time()
    cutoff = now - (retention_days * 86400)
    removed = 0
    perf_dir = (LOGS_DIR / "perf").resolve()
    for path_item in LOGS_DIR.rglob("*"):
        if path_item.is_file() and path_item.suffix in {".log", ".jsonl", ".json"}:
            try:
                if perf_dir in path_item.resolve().parents:
                    continue
                if path_item.stat().st_mtime < cutoff:
                    path_item.unlink()
                    removed += 1
            except OSError:
                pass
    return removed


def setup_logging(level_override: int | None = None) -> logging.Logger:
    """
    初始化全新的多目标分流日志体系：
    1. 主运行日志：logs/runs/homevlog_{timestamp}.log (默认 INFO)
    2. 独立错误排错日志：logs/error/error_{timestamp}.log (仅 WARNING/ERROR/CRITICAL)
    3. 结构化 JSONL 事件流：logs/events/events_{timestamp}.jsonl
    4. 智能富文本终端桥接器 (RichConsoleBridgeHandler)
    并且执行 7 天生命周期自动轮转清理。
    """
    config = load_config()
    log_cfg = config.get("logging", {})

    level = level_override
    if level is None:
        level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)

    logger = logging.getLogger("homevlog")
    logger.setLevel(logging.DEBUG)  # 允许底层捕获全级别，具体级别由 Handler 自行把控

    if logger.handlers:
        if level_override is not None:
            for handler in logger.handlers:
                role = getattr(handler, "homevlog_role", None)
                if role in ("run", "events"):
                    handler.setLevel(level)
                elif role == "console":
                    handler.setLevel(logging.DEBUG if level == logging.DEBUG else min(level, logging.INFO))
                    handler.normal_level = logging.DEBUG if level == logging.DEBUG else max(level, logging.WARNING)
        return logger

    runs_dir = LOGS_DIR / "runs"
    error_dir = LOGS_DIR / "error"
    events_dir = LOGS_DIR / "events"
    perf_dir = LOGS_DIR / "perf"
    for d in [runs_dir, error_dir, events_dir, perf_dir]:
        d.mkdir(parents=True, exist_ok=True)

    cleanup_stale_logs(retention_days=log_cfg.get("retention_days", 7))

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = runs_dir / f"homevlog_{timestamp}.log"
    err_file = error_dir / f"error_{timestamp}.log"
    jsonl_file = events_dir / f"events_{timestamp}.jsonl"

    from logging.handlers import RotatingFileHandler
    max_bytes = log_cfg.get("rotation_max_bytes", 10485760)
    backup_count = log_cfg.get("rotation_backup_count", 5)

    human_fmt = ContextualFormatter(
        "[%(asctime)s.%(msecs)03d] [%(levelname)-5s] [%(subsystem)-10s] %(message)s (%(filename)s:%(lineno)d)",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 1. 主日志 (INFO 及以上)
    fh_main = RotatingFileHandler(log_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
    fh_main.homevlog_role = "run"
    fh_main.setLevel(level)
    fh_main.setFormatter(human_fmt)
    routine_events = {"batch_queued", "batch_started", "batch_attempt_finished", "batch_encoded", "batch_reused"}
    fh_main.addFilter(lambda record: record.levelno >= logging.WARNING or getattr(record, "event", "") not in routine_events)
    logger.addHandler(fh_main)

    # 2. 独立错误排错日志 (WARNING 及以上)
    fh_err = RotatingFileHandler(err_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
    fh_err.setLevel(logging.WARNING)
    fh_err.setFormatter(human_fmt)
    logger.addHandler(fh_err)

    # 3. 结构化 JSONL 日志流 (记录 INFO 及以上事件)
    fh_jsonl = RotatingFileHandler(jsonl_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
    fh_jsonl.homevlog_role = "events"
    fh_jsonl.setLevel(level)
    fh_jsonl.setFormatter(JsonLinesFormatter())
    logger.addHandler(fh_jsonl)

    # 4. 控制台桥接 Handler (WARNING/ERROR 或交互式通知)
    sh = RichConsoleBridgeHandler(level=logging.DEBUG if level == logging.DEBUG else min(level, logging.INFO))
    sh.homevlog_role = "console"
    sh.normal_level = logging.DEBUG if level == logging.DEBUG else max(level, logging.WARNING)
    sh.setFormatter(human_fmt)
    logger.addHandler(sh)

    return logger


def ts_to_unix(ts_str: str) -> float:
    """Parse YYYYMMDDHHMMSS timestamp to Unix epoch seconds."""
    t = time.strptime(ts_str, "%Y%m%d%H%M%S")
    return time.mktime(t)


def parse_res(spec: str) -> tuple[int, int]:
    """Parse 'WxH' resolution string to (width, height)."""
    parts = spec.split("x")
    return int(parts[0]), int(parts[1])


def runtime_temp_dir(base_dir: Path | None = None) -> Path:
    """Return the ephemeral per-run temp directory (`temp/runtime`), creating it on demand."""
    d = (base_dir if base_dir is not None else TEMP_DIR) / "runtime"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cleanup_temp_artifacts(clean_batches: bool = False) -> int:
    from src.core.process_lock import workspace_lease
    with workspace_lease(TEMP_DIR):
        return _cleanup_temp_artifacts_owned(clean_batches)


def _cleanup_temp_artifacts_owned(clean_batches: bool = False) -> int:
    """清理 temp/ 下上次运行遗留的中间临时产物。

    默认 clean_batches=False：保留已渲染完成的完整 _batch*.mp4，仅清理未完成的 *.tmp.mp4、
    temp/runtime/ 下的所有临时脚本/日志/预编码音频，以及根目录遗留的旧格式碎片，保障断点续传复用。
    当 clean_batches=True（如用户传入 --clean-temp 时）：全量清理所有批次成片。
    返回清理的文件数。
    """
    removed = 0
    if not TEMP_DIR.exists():
        return 0
    patterns = [
        "*.tmp.mp4", "_batch*.tmp.mp4", "_fc_*.txt", "_stderr_*.log",
        ".pipe_decode_*.log", ".pipe_win_*.log", ".pipe_coarse_*.log",
        ".concat_*.txt", ".concat_audio_*.m4a", "_edl_*.ffconcat",
        "runtime/*", "_render_stage/*.mp4",
        "_render_stage/*.part", "staging/*.mp4", "staging/*.part",
        "scripts/*", "_batch*.json.tmp", ".task_locks/batch-*.lock",
    ]
    if clean_batches:
        patterns.extend([
            "_batch*.mp4", "_batch*.mp4.json",
            "batches/*.mp4", "batches/*.mp4.json",
        ])
    for pattern in patterns:
        for f in TEMP_DIR.glob(pattern):
            try:
                f.unlink()
                removed += 1
            except OSError:
                pass
    if removed:
        logging.getLogger("homevlog").info("temp cleanup: removed %d stale artifacts (clean_batches=%s)", removed, clean_batches)
    return removed


def cleanup_staging_files() -> int:
    """清理本地预暂存目录下的已下载文件，彻底释放本地 SSD 临时存储。"""
    removed = 0
    stage_dirs = [TEMP_DIR / "_render_stage", TEMP_DIR / "staging"]
    for s_dir in stage_dirs:
        if s_dir.exists():
            for f in s_dir.iterdir():
                if f.is_file():
                    try:
                        f.unlink()
                        removed += 1
                    except OSError:
                        pass
    if removed:
        logging.getLogger("homevlog").info("staging cleanup: removed %d cached NAS files", removed)
    return removed


def check_disk_space(path: Path, min_gb: int | None = None) -> bool:
    """Check if free disk space is above minimum threshold."""
    import shutil
    if min_gb is None:
        config = load_config()
        min_gb = config.get("recovery", {}).get("min_disk_space_gb", 20)
    try:
        total, used, free = shutil.disk_usage(path)
        free_gb = free / (1024 ** 3)
        if free_gb < min_gb:
            logging.getLogger("homevlog").error("Disk space critically low on %s: %.1f GB free (< %d GB)", path, free_gb, min_gb)
            return False
        return True
    except Exception as e:
        logging.getLogger("homevlog").warning("Failed to check disk space: %s", e)
        return True


def get_input_dirs(config: dict | None = None) -> list[str]:
    """
    解析配置中的监控素材输入路径，支持多态格式：
    1. paths.input_dirs: ["path1", "path2", ...]
    2. paths.input_dirs: "single_path"
    3. paths.input_dir: "legacy_single_path"
    返回规整后的有效路径字符串列表。
    """
    if config is None:
        config = load_config()
    paths_cfg = config.get("paths", {})
    raw_dirs = paths_cfg.get("input_dirs")
    if raw_dirs is None:
        raw_dirs = paths_cfg.get("input_dir", "")

    if isinstance(raw_dirs, str):
        return [raw_dirs.strip()] if raw_dirs.strip() else []
    elif isinstance(raw_dirs, list):
        return [str(p).strip() for p in raw_dirs if str(p).strip()]
    return []


class InputStorageUnavailable(RuntimeError):
    """Raised when an expected input directory or network share is unreachable."""


def is_directory_accessible(path: str | Path) -> bool:
    """Return True if *path* can actually be opened and enumerated."""
    try:
        with os.scandir(path) as entries:
            next(entries, None)
        return True
    except OSError:
        return False


def raise_if_storage_unavailable(filepath: str, detail: str = "", cause: BaseException | None = None) -> None:
    """Raise InputStorageUnavailable when the parent directory itself is unreachable."""
    parent_dir = Path(filepath).parent
    if str(parent_dir) in ("", "."):
        return
    if not is_directory_accessible(parent_dir):
        msg = f"input storage unavailable for {filepath}"
        if detail:
            msg = f"{msg}: {detail}"
        if cause is not None:
            raise InputStorageUnavailable(msg) from cause
        raise InputStorageUnavailable(msg)


def check_input_storage(input_dirs: list[str] | tuple[str, ...] | None) -> str | None:
    """Return the first inaccessible input directory path, or None if all are online."""
    for directory in input_dirs or ():
        if directory and not is_directory_accessible(directory):
            return str(directory)
    return None


# Keep wildcard imports of the legacy configuration names working without snapshots.
__all__ = [name for name in globals() if not name.startswith("_")] + ["CONFIG_PATH", "SETTINGS"]

