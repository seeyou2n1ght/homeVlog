import logging
import os
import re
import time
import threading
from dataclasses import dataclass
from pathlib import Path

from src.core.database import VlogDatabase
from src.core.config import load_config
from src.core.identity import parse_camera_dir, parse_filename

logger = logging.getLogger("homevlog")
SCAN_BATCH_SIZE = 256


def _lookup_camera_alias(mac: str | None, config: dict) -> str | None:
    if not mac:
        return None
    raw = (config.get("cameras", {}) or {}).get(mac)
    if not raw:
        return None
    if isinstance(raw, dict):
        return str(raw.get("alias") or raw.get("name") or raw.get("profile") or mac)
    return str(raw)


def resolve_camera_identity(dir_path: str, cam_index: int = 0, config: dict | None = None) -> tuple[str, str]:
    """
    自适应解析机位身份 (实现三级平滑降级):
    1. 提取 MAC 地址与别名 (L1): 若配置了别名，显示为 "baby_room (B888805AA3CD)"，标识符为 "baby_room"；
    2. 原生 MAC 地址 (L2): 若未配置别名但识别到 MAC，显示为 "B888805AA3CD (Cam 0)"，标识符为 "B888805AA3CD"；
    3. 目录名或索引 (L3): 若完全无 MAC，取文件夹名 "FrontDoor (Cam 0)"，标识符为 "FrontDoor"；
       若文件夹无名称，最终兜底为 "Cam 0" 与 "cam0"。
    返回: (display_name, identifier)
    """
    if config is None:
        config = load_config()
    mac = parse_camera_dir(dir_path).get("mac")
    if mac:
        alias = _lookup_camera_alias(mac, config)
        if alias is not None:
            return f"{alias} ({mac})", alias
        return f"{mac} (Cam {cam_index})", mac

    p = Path(dir_path) if dir_path else None
    folder_name = p.name if p and p.name else ""
    if folder_name and folder_name.lower() not in ["", ".", "..", "video", "footage", "input", "output", "temp"]:
        return f"{folder_name} (Cam {cam_index})", folder_name

    return f"Cam {cam_index}", f"cam{cam_index}"


def resolve_camera_ui_name(dir_path: str | Path | None = None, cam_index: int = 0, config: dict | None = None) -> str:
    """Human-facing label: semantic mapping, camera ID, then MAC address."""
    if config is None:
        config = load_config()
    dir_str = str(dir_path) if dir_path is not None else ""
    info = parse_camera_dir(dir_str)
    mac = info.get("mac")
    if not mac and dir_str:
        match = re.search(r"(?<![A-Fa-f0-9])[A-Fa-f0-9]{12}(?![A-Fa-f0-9])", Path(dir_str).name)
        mac = match.group().upper() if match else None
    alias = _lookup_camera_alias(mac, config)
    if alias is not None:
        return alias
    if info.get("cam_id") is not None:
        return f"摄像头 {info['cam_id']}"
    if mac:
        return mac
    return resolve_camera_identity(dir_str, cam_index, config)[1]


def resolve_output_filename(
    template: str,
    date: str,
    cam_index: int,
    sample_filepath: str | None = None,
    config: dict | None = None,
) -> str:
    """自适应格式化成片文件名，支持 {date}, {mac}, {camera}, {index} 占位符。

    占位符定义:
    - {date}: 日期字符串 (如 '20260402')
    - {mac}: 摄像机物理 MAC 地址 (如 'B888805AA3CD'，若无则自适应降级为 'cam{cam_index}')
    - {camera}: 语义机位别名 (如 'baby_room'，未设置别名时降级为 MAC，再无则降级为 'cam{cam_index}')
    - {index}: 摄像机逻辑编号数字 (如 0)
    """
    if config is None:
        config = load_config()
    sample_dir = str(Path(sample_filepath).parent) if sample_filepath else ""
    cam_info = parse_camera_dir(sample_dir)
    mac = cam_info.get("mac") or f"cam{cam_index}"
    _, identifier = resolve_camera_identity(sample_dir, cam_index=cam_index, config=config)
    camera = identifier

    name = template.replace("{date}", str(date))
    name = name.replace("{mac}", str(mac))
    name = name.replace("{camera}", str(camera))
    name = name.replace("{index}", str(cam_index))
    return name


class _ScanProgress:
    """Report blocking scan operations without moving NAS/DB work to a thread."""

    def __init__(self, interval_s=10.0):
        self.interval_s = interval_s
        self.started = time.monotonic()
        self.state = ("准备扫描", 0)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._heartbeat, name="scan-progress", daemon=True)

    def update(self, operation, count):
        self.state = (operation, count)

    def _heartbeat(self):
        while not self._stop.wait(self.interval_s):
            operation, count = self.state
            logger.info("扫描仍在进行: 已处理=%d，耗时=%.1fs，当前操作: %s",
                        count, time.monotonic() - self.started, operation,
                        extra={"startup_progress": True})

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        self._thread.join()


@dataclass
class ScanResult:
    added: int
    skipped: int
    frozen_pending: int


def filter_input_dirs_for_camera(
    input_dirs: list[str],
    cam_spec: str | int | None,
    db=None,
    config: dict | None = None,
) -> list[str]:
    """Narrow scan directories to those matching cam_spec when resolvable; otherwise fall back to all."""
    dirs = [str(p) for p in input_dirs]
    if cam_spec is None or len(dirs) <= 1:
        return dirs

    cfg = config if config is not None else load_config()
    cfg_cameras = cfg.get("cameras", {}) or {}
    target_macs: set[str] = set()
    target_dirs_norm: set[str] = set()

    text = str(cam_spec).strip()
    if isinstance(cam_spec, int) or text.isdigit():
        cam_idx = int(cam_spec)
        if db is not None and not getattr(db, "is_closed", False):
            rows = db.conn.execute(
                "SELECT camera_id FROM camera_registry WHERE cam_index = ?",
                (cam_idx,),
            ).fetchall()
            for row in rows:
                identity = str(row["camera_id"])
                mac, sep, _channel = identity.rpartition(":channel")
                if sep and re.fullmatch(r"[A-Fa-f0-9]{12}", mac):
                    target_macs.add(mac.upper())
                elif sep and mac:
                    target_dirs_norm.add(os.path.normcase(os.path.normpath(mac)))
    else:
        token = text.casefold()
        for mac, settings in cfg_cameras.items():
            if isinstance(settings, dict) and token in {
                str(settings.get("alias", "")).strip().casefold(),
                str(settings.get("profile", "")).strip().casefold(),
                str(mac).strip().casefold(),
            }:
                target_macs.add(str(mac).strip().upper())
        if not target_macs and re.fullmatch(r"[a-f0-9]{4,12}", token):
            for d in dirs:
                d_mac = parse_camera_dir(d).get("mac")
                if d_mac and d_mac.casefold().endswith(token):
                    target_macs.add(d_mac.upper())

    if not target_macs and not target_dirs_norm:
        return dirs

    matched: list[str] = []
    for d in dirs:
        d_mac = parse_camera_dir(d).get("mac")
        d_norm = os.path.normcase(os.path.normpath(d))
        if (d_mac and d_mac.upper() in target_macs) or d_norm in target_dirs_norm:
            matched.append(d)
    return matched if matched else dirs


def scan_directory(
    db: VlogDatabase,
    input_dir: str | list[str] | None = None,
    *,
    dates: list[str] | set[str] | None = None,
) -> ScanResult:
    config = load_config()
    if input_dir is None:
        from src.core.utils import get_input_dirs
        target_dirs = get_input_dirs(config)
    elif isinstance(input_dir, str):
        target_dirs = [input_dir]
    elif isinstance(input_dir, (list, tuple)):
        target_dirs = [str(p) for p in input_dir]
    else:
        target_dirs = []

    target_dates = set(dates) if dates is not None else None
    known_paths = db.get_existing_filepaths() if hasattr(db, "get_existing_filepaths") else set()
    freeze_minutes = config.get("recovery", {}).get("scanner_freeze_minutes", 10)
    stabilize_wait = config.get("recovery", {}).get("file_stabilize_wait", 1.2)
    skip_today = config.get("recovery", {}).get("skip_today", False)
    current_date = time.strftime("%Y%m%d")

    total_added = 0
    total_skipped = 0
    total_frozen = 0

    with _ScanProgress() as progress:
        try:
            for target_dir in target_dirs:
                directory_start = time.monotonic()
                progress.update(f"检查目录 {target_dir}", total_added + total_skipped + total_frozen)
                date_note = f", dates={len(target_dates)}" if target_dates is not None else ""
                logger.info("scanning: %s (freeze=%dmin, skip_today=%s%s)", target_dir, freeze_minutes, skip_today, date_note)
                if not os.path.isdir(target_dir):
                    raise FileNotFoundError(f"输入目录不可用，停止本轮处理: {target_dir}")

                progress.update(f"枚举目录 {target_dir}", total_added + total_skipped + total_frozen)
                enumeration_start = waiting_since = time.monotonic()
                enumeration_s = 0.0
                first_entry_s = None
                entry_count = 0
                pending_batch: list[dict] = []
                with os.scandir(target_dir) as entries:
                    for entry in entries:
                        arrived = time.monotonic()
                        enumeration_s += arrived - waiting_since
                        if first_entry_s is None:
                            first_entry_s = arrived - enumeration_start
                        entry_count += 1
                        try:
                            progress.update(f"检查文件 {entry.path}", total_added + total_skipped + total_frozen)
                            if not entry.is_file() or not entry.name.endswith(".mp4"):
                                continue

                            if entry.path in known_paths:
                                total_skipped += 1
                                continue

                            info = parse_filename(entry.name)
                            if info is None:
                                logger.debug("skip unrecognized filename: %s", entry.name)
                                continue

                            if target_dates is not None and info["date"] not in target_dates:
                                total_skipped += 1
                                continue

                            if skip_today and info["date"] == current_date:
                                logger.debug("skip today's file: %s", entry.name)
                                total_skipped += 1
                                continue

                            # 跨零点切片保护：日期归属为昨日但结束时刻落入今日且距当前不足 120s 时暂缓入库（零 stat 开销）
                            if skip_today and info["file_end_time"][:8] == current_date and (time.time() - info["end_ts"]) < 120.0:
                                logger.debug("freeze cross-midnight file near completion: %s", entry.name)
                                total_frozen += 1
                                continue

                            # 若显式配置了 freeze_minutes > 0，执行基于 mtime 的最新文件稳定期保护
                            if freeze_minutes > 0:
                                progress.update(f"读取文件属性 {entry.path}", total_added + total_skipped + total_frozen)
                                stat = entry.stat()
                                age_min = (time.time() - stat.st_mtime) / 60.0
                                if age_min < freeze_minutes:
                                    total_frozen += 1
                                    continue

                                # Stabilize check: only for files near the freeze boundary.
                                if age_min < freeze_minutes + 5:
                                    time.sleep(stabilize_wait)
                                    try:
                                        stat2 = os.stat(entry.path)
                                        if stat2.st_size != stat.st_size:
                                            total_frozen += 1
                                            continue
                                    except OSError:
                                        total_frozen += 1
                                        continue

                            duration = info["end_ts"] - info["start_ts"]
                            task_rec = {
                                "filepath": entry.path,
                                "cam_index": info["cam_index"],
                                "date": info["date"],
                                "file_start_time": info["file_start_time"],
                                "file_end_time": info["file_end_time"],
                                "file_duration": duration,
                            }
                            pending_batch.append(task_rec)
                            if len(pending_batch) == SCAN_BATCH_SIZE:
                                progress.update(f"批量登记 {len(pending_batch)} 个文件", total_added + total_skipped)
                                added, skipped = db.add_file_tasks_batch(pending_batch)
                                total_added += added
                                total_skipped += skipped
                                known_paths.update(t["filepath"] for t in pending_batch)
                                pending_batch.clear()
                        except OSError:
                            logger.exception("无法扫描文件: %s", entry.path)
                            raise
                        finally:
                            progress.update(f"枚举目录 {target_dir}", total_added + total_skipped + total_frozen)
                            waiting_since = time.monotonic()
                enumeration_s += time.monotonic() - waiting_since
                if pending_batch:
                    progress.update(f"批量登记 {len(pending_batch)} 个文件", total_added + total_skipped + total_frozen)
                    b_added, b_skipped = db.add_file_tasks_batch(pending_batch)
                    total_added += b_added
                    total_skipped += b_skipped
                    known_paths.update(t["filepath"] for t in pending_batch)
                finished = time.monotonic()
                logger.info("目录扫描完成 %s: 条目=%d 目录检查=%.3fs 枚举首条=%s 枚举等待=%.3fs 目录总耗时=%.3fs",
                            target_dir, entry_count, enumeration_start - directory_start,
                            f"{first_entry_s:.3f}s" if first_entry_s is not None else "无",
                            enumeration_s, finished - directory_start)
        except OSError:
            logger.exception("扫描失败，停止本轮处理；已入库记录保留，下次可继续。当前操作: %s", progress.state[0])
            raise
        logger.info("扫描完成: 新增=%d 跳过=%d 冻结=%d，耗时=%.1fs",
                    total_added, total_skipped, total_frozen, time.monotonic() - progress.started,
                    extra={"startup_progress": True})
    return ScanResult(added=total_added, skipped=total_skipped, frozen_pending=total_frozen)



def get_date_cam_groups(
    db: VlogDatabase, dates: list[str] | None = None, cam_index: int | None = None,
) -> list[tuple[str, int]]:
    rows = db.conn.execute(
        """SELECT DISTINCT date, cam_index FROM file_tasks
           ORDER BY date, cam_index"""
    ).fetchall()
    selected_dates = set(dates) if dates is not None else None
    return [(r["date"], r["cam_index"]) for r in rows
            if (selected_dates is None or r["date"] in selected_dates)
            and (cam_index is None or r["cam_index"] == cam_index)]
