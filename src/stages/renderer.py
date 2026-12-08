import logging
import re
import subprocess
import time
import threading
import hashlib
import shutil
import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from src.core.utils import raise_if_storage_unavailable, InputStorageUnavailable, runtime_temp_dir
from src.core.run_observation import current_run
from src.core.config import TEMP_DIR
from src.hardware.scheduler import acquire_with_retry, VideoLease
from src.hardware.ffmpeg import (
    run_ffmpeg, run_ffprobe, get_duration, FFmpegProcessRegistry, MediaTerminationUnconfirmed,
    MediaStartTerminationUnconfirmed,
)
from src.stages.timeline import build_concat_filter, compute_display_plans, display_plan_options, normalize_file_timeline as _normalize_file_timeline
from src.hardware.monitor import get_perf, PerfRecord

from src.algorithms.segment import ACTIVE_STATES, SegmentState

logger = logging.getLogger("homevlog")


class RenderInterrupted(InterruptedError):
    """A render subprocess received a conclusive external interruption."""


class RenderTerminationUnconfirmed(MediaTerminationUnconfirmed):
    """The batch still owns resources; fallback and retry must stop."""


_batch_lock_guard = threading.Lock()
_retained_batch_locks: dict[str, ExitStack] = {}

_FFMPEG_PROGRESS_RE = re.compile(

    r"frame=\s*(\d+)\s+fps=\s*([\d.]+).*?speed=\s*([\d.]+)x"
)


def _parse_ffmpeg_progress(err_log: Path) -> dict:
    """从 ffmpeg stderr 日志提取最后一帧进度（编码帧数/fps/倍速）。"""
    try:
        with err_log.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 4000))
            tail = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return {}
    matches = _FFMPEG_PROGRESS_RE.findall(tail.replace("\r", "\n"))
    if not matches:
        return {}
    frames, fps, speed = matches[-1]
    return {
        "enc_frames": int(frames),
        "enc_fps": float(fps),
        "encode_speed_x": float(speed),
    }


def _startup_watchdog_timeout(
    input_count: int,
    steady_timeout: float,
    configured_timeout: float,
    render_timeout: float,
) -> float:
    """Bounded startup grace for serial NAS input/container discovery.

    Guarantees:
    - Never weaker than steady_timeout (inactivity_timeout_s).
    - Respects configured startup_inactivity_timeout_s as the startup grace budget.
    - Never exceeds configured_timeout or render_timeout.
    """
    return max(
        steady_timeout,
        min(render_timeout, configured_timeout),
    )


def _clean_ffmpeg_error(err_tail: str) -> str:
    """提取 FFmpeg stderr 中的关键错误日志，剔除逐帧编码进度（frame=...）噪声。"""
    if not err_tail:
        return ""
    # 按换行符与回车符统一拆分逐帧覆盖文本
    lines = err_tail.replace("\r", "\n").split("\n")
    meaningful = []
    for line in lines:
        line_s = line.strip()
        if not line_s:
            continue
        # 过滤典型逐帧状态与比特率进度
        if line_s.startswith("frame=") or ("fps=" in line_s and "speed=" in line_s and "size=" in line_s):
            continue
        meaningful.append(line_s)
    return "\n".join(meaningful[-40:])


def _reindex_timeline(timeline, files):
    """Rebuild input_index for a timeline subset based on its file list."""
    mapping = {f: i for i, f in enumerate(files)}
    for t in timeline:
        t.input_index = mapping[t.filepath]


@dataclass(frozen=True)
class VirtualConcatPlan:
    """One active decoder context with seekable source ranges.

    Dynamic/audio ranges retain every source frame.  Static ranges retain a
    bounded set of representative frames while their concat ``duration``
    directives preserve the original source-time axis for the shared display
    plan and subtitle inverse mapping.
    """

    text: str
    entries: int
    static_entries: int
    mapped_timeline: tuple = ()
    source_timeline: tuple = ()
    decoded_duration: float = 0.0
    source_duration: float = 0.0


def _safe_load_config(config: dict | None) -> dict:
    if config is not None:
        return config
    try:
        from src.core.config import load_config
        return load_config()
    except Exception:
        return {}


def _hw_decode_input_args(encoder: str) -> list[str]:
    if encoder == "nv":
        return ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    if encoder == "qsv":
        return ["-hwaccel", "qsv", "-hwaccel_output_format", "qsv"]
    return []


def _ffconcat_path(path: str | Path) -> str:
    return str(Path(path).resolve()).replace("\\", "/").replace("'", r"'\''")


def _append_ffconcat_entry(lines: list[str], escaped: str, start: float, end: float, duration: float | None = None) -> float:
    start = max(0.0, start)
    dur = max(0.04, (end - start) if duration is None else duration)
    end_adj = max(start + 0.04, end)
    lines.extend([
        f"file '{escaped}'",
        f"inpoint {start:.6f}",
        f"outpoint {end_adj:.6f}",
        f"duration {dur:.6f}",
    ])
    return dur


def _coalesce_ranges(ranges: list[list[float]], gap_limit: float, window_limit: float) -> list[list[float]]:
    windows: list[list[float]] = []
    for start, end in ranges:
        if windows and start - windows[-1][1] <= gap_limit and end - windows[-1][0] <= window_limit:
            windows[-1][1] = end
        else:
            windows.append([start, end])
    return windows


def _clone_segment(seg, *, input_index: int | None = None, start: float, end: float):
    from src.stages.timeline import TimelineSegment
    return TimelineSegment(
        filepath=seg.filepath,
        input_index=seg.input_index if input_index is None else input_index,
        start_in_file=start,
        end_in_file=end,
        state=seg.state,
        duration=end - start,
        max_energy=seg.max_energy,
        avg_confidence=seg.avg_confidence,
    )


def build_virtual_concat_plan(
    timeline,
    static_sample_window_s: float = 0.25,
    source_override: str | Path | None = None,
    dynamic_coalesce_gap_s: float = 120.0,
    dynamic_window_max_s: float = 600.0,
) -> VirtualConcatPlan:
    """Build a concat-demuxer EDL for a pure-static single source file."""
    _ = dynamic_coalesce_gap_s, dynamic_window_max_s
    files = {str(seg.filepath) for seg in timeline}
    if len(files) != 1:
        raise ValueError("virtual concat rendering requires exactly one source file")
    source = str(source_override) if source_override is not None else next(iter(files))
    escaped = _ffconcat_path(source)
    sample_window = max(0.08, float(static_sample_window_s))
    lines = ["ffconcat version 1.0"]
    coverage_start = float(timeline[0].start_in_file)
    coverage_end = float(timeline[-1].end_in_file)
    duration = coverage_end - coverage_start
    if duration <= 0.001:
        return VirtualConcatPlan("\n".join(lines) + "\n", 0, 0)
    midpoint = coverage_start + duration * 0.5
    half_window = min(duration * 0.5, max(5.0, sample_window * 0.5))
    _append_ffconcat_entry(lines, escaped, max(coverage_start, midpoint - half_window), min(coverage_end, midpoint + half_window), duration)
    return VirtualConcatPlan("\n".join(lines) + "\n", 1, 1)


def build_compact_virtual_concat_plan(
    timeline,
    static_sample_window_s: float = 10.0,
    source_override: str | Path | None = None,
    dynamic_coalesce_gap_s: float = 120.0,
    dynamic_window_max_s: float = 600.0,
) -> VirtualConcatPlan:
    """Build a compact mixed-file EDL and its virtual-to-source timeline map."""
    from copy import deepcopy

    files = {str(seg.filepath) for seg in timeline}
    if len(files) != 1:
        raise ValueError("compact virtual rendering requires exactly one source file")
    source = str(source_override) if source_override is not None else next(iter(files))
    escaped = _ffconcat_path(source)
    lines = ["ffconcat version 1.0"]
    mapped = []
    source_segments = []
    entries = 0
    static_entries = 0
    windows = _coalesce_ranges(
        [[float(seg.start_in_file), float(seg.end_in_file)] for seg in timeline if seg.state in ACTIVE_STATES],
        max(0.0, float(dynamic_coalesce_gap_s)),
        max(1.0, float(dynamic_window_max_s)),
    )

    def add_descriptor(start: float, end: float) -> None:
        nonlocal entries
        _append_ffconcat_entry(lines, escaped, start, end)
        entries += 1

    anchor_duration = 10.0
    add_descriptor(0.0, anchor_duration)
    virtual_cursor = anchor_duration

    def intersecting(start: float, end: float):
        for seg in timeline:
            a, b = max(start, float(seg.start_in_file)), min(end, float(seg.end_in_file))
            if b > a + 1e-4:
                yield seg, a, b

    def add_full_window(start: float, end: float) -> None:
        nonlocal virtual_cursor
        if end <= start + 1e-4:
            return
        add_descriptor(start, end)
        for seg, a, b in intersecting(start, end):
            src = deepcopy(seg)
            src.start_in_file, src.end_in_file, src.duration = a, b, b - a
            source_segments.append(src)
            mapped.append(_clone_segment(seg, start=virtual_cursor + (a - start), end=virtual_cursor + (b - start)))
        virtual_cursor += end - start

    def add_static_gap(start: float, end: float) -> None:
        nonlocal virtual_cursor, static_entries
        if end <= start + 1e-4:
            return
        covered = list(intersecting(start, end))
        if not covered:
            return
        midpoint = start + (end - start) * 0.5
        half = min((end - start) * 0.5, max(5.0, float(static_sample_window_s) * 0.5))
        sample_start, sample_end = max(start, midpoint - half), min(end, midpoint + half)
        sample_duration = max(0.04, sample_end - sample_start)
        add_descriptor(sample_start, sample_end)
        static_entries += 1
        total_source = sum(b - a for _, a, b in covered)
        local_cursor = virtual_cursor
        for seg, a, b in covered:
            share = sample_duration * ((b - a) / total_source)
            src = deepcopy(seg)
            src.start_in_file, src.end_in_file, src.duration = a, b, b - a
            source_segments.append(src)
            mapped.append(_clone_segment(seg, start=local_cursor, end=local_cursor + share))
            local_cursor += share
        virtual_cursor += sample_duration

    coverage_start, coverage_end = float(timeline[0].start_in_file), float(timeline[-1].end_in_file)
    cursor = coverage_start
    for start, end in windows:
        add_static_gap(cursor, start)
        add_full_window(start, end)
        cursor = end
    add_static_gap(cursor, coverage_end)

    return VirtualConcatPlan(
        "\n".join(lines) + "\n", entries, static_entries,
        tuple(mapped), tuple(source_segments),
        virtual_cursor, max(0.0, coverage_end - coverage_start),
    )


NIGHT_SPARSE_DUAL_MAX_SEGMENTS = 64
NIGHT_SPARSE_DUAL_MAX_SPANS = 12


@dataclass(frozen=True)
class NightSparsePlan:
    edl_text: str | None
    has_dense: bool
    sparse_input_index: int
    sparse_segments: int
    sparse_source_duration: float
    total_source_duration: float
    mapped_timeline: tuple = ()
    source_timeline: tuple = ()


def build_night_sparse_plan(
    timeline,
    min_night_duration_s: float = 16.0,
    source_override: str | Path | None = None,
    dynamic_coalesce_gap_s: float = 20.0,
    dynamic_window_max_s: float = 600.0,
) -> NightSparsePlan | None:
    """Build a dual-input plan separating dense clips from sparse 16x night keyframes.

    Long NIGHT_STATIONARY spans (>= min_night_duration_s, default 16s at 16x -> >= 1s display)
    only need keyframe decoding (`-discard nokey`), whereas all other segments retain full
    continuous frame decoding via a compact dense EDL (when mixed) or full sparse single-input
    keyframe decode (when sparse-only). Audio always reads from a continuous input stream.
    """
    from copy import deepcopy
    from src.stages.timeline import TimelineSegment

    if not timeline:
        return None
    files = {str(seg.filepath) for seg in timeline}
    if len(files) != 1:
        return None

    min_dur = max(4.0, float(min_night_duration_s))

    def _is_sparse(seg) -> bool:
        return (
            seg.state == SegmentState.NIGHT_STATIONARY
            and (float(seg.end_in_file) - float(seg.start_in_file)) >= min_dur
        )

    is_sparse_flags = [_is_sparse(seg) for seg in timeline]
    sparse_count = sum(1 for flag in is_sparse_flags if flag)
    if sparse_count == 0:
        return None

    total_dur = sum(max(0.0, float(seg.end_in_file) - float(seg.start_in_file)) for seg in timeline)
    sparse_dur = sum(
        max(0.0, float(seg.end_in_file) - float(seg.start_in_file))
        for seg, flag in zip(timeline, is_sparse_flags)
        if flag
    )
    has_dense = sparse_count < len(timeline)
    if has_dense:
        # High-fragmentation dual-EDL graphs disable single-pass video retiming
        # and can stall FFmpeg; fall back to continuous single-pass rendering.
        if (
            len(timeline) > NIGHT_SPARSE_DUAL_MAX_SEGMENTS
            or sparse_count > NIGHT_SPARSE_DUAL_MAX_SPANS
        ):
            return None
        # Require substantial sparse duration before paying dual-decoder overhead.
        if sparse_dur < max(min_dur, 30.0) or sparse_dur / max(0.001, total_dur) < 0.10:
            return None

    if not has_dense:
        mapped = tuple(_clone_segment(seg, input_index=0, start=float(seg.start_in_file), end=float(seg.end_in_file)) for seg in timeline)
        source_segments = tuple(deepcopy(seg) for seg in timeline)
        return NightSparsePlan(
            edl_text=None, has_dense=False, sparse_input_index=0,
            sparse_segments=sparse_count, sparse_source_duration=sparse_dur,
            total_source_duration=total_dur, mapped_timeline=mapped, source_timeline=source_segments,
        )

    source = str(source_override) if source_override is not None else next(iter(files))
    escaped = _ffconcat_path(source)
    gap_limit = max(0.0, float(dynamic_coalesce_gap_s))
    window_limit = max(1.0, float(dynamic_window_max_s))

    windows: list[list[float]] = []
    seg_window_idx: dict[int, int] = {}
    last_was_dense = False
    for idx_seg, (seg, is_sparse) in enumerate(zip(timeline, is_sparse_flags)):
        if is_sparse:
            last_was_dense = False
            continue
        s, e = max(0.0, float(seg.start_in_file)), max(max(0.0, float(seg.start_in_file)), float(seg.end_in_file))
        if last_was_dense and windows and s - windows[-1][1] <= gap_limit and max(e, windows[-1][1]) - windows[-1][0] <= window_limit:
            windows[-1][1] = max(windows[-1][1], e)
        else:
            windows.append([s, e])
        seg_window_idx[idx_seg] = len(windows) - 1
        last_was_dense = True

    lines = ["ffconcat version 1.0"]
    virtual_cursor = 0.0
    if windows and windows[0][0] > 1e-3:
        virtual_cursor += _append_ffconcat_entry(lines, escaped, 0.0, 10.0)

    window_cursors: list[tuple[float, float]] = []
    for w_start, w_end in windows:
        window_cursors.append((w_start, virtual_cursor))
        virtual_cursor += _append_ffconcat_entry(lines, escaped, w_start, w_end)

    mapped_list = []
    source_list = []
    for idx_seg, (seg, is_sparse) in enumerate(zip(timeline, is_sparse_flags)):
        source_list.append(deepcopy(seg))
        a = max(0.0, float(seg.start_in_file))
        b = max(a, float(seg.end_in_file))
        if is_sparse:
            mapped_list.append(_clone_segment(seg, input_index=1, start=a, end=b))
        else:
            w_start, w_cursor = window_cursors[seg_window_idx[idx_seg]]
            mapped_list.append(_clone_segment(seg, input_index=0, start=w_cursor + (a - w_start), end=w_cursor + (b - w_start)))

    return NightSparsePlan(
        edl_text="\n".join(lines) + "\n", has_dense=True, sparse_input_index=1,
        sparse_segments=sparse_count, sparse_source_duration=sparse_dur,
        total_source_duration=total_dur, mapped_timeline=tuple(mapped_list), source_timeline=tuple(source_list),
    )


def _build_night_sparse_input_args(
    encoder: str,
    has_dense: bool,
    descriptor_path: Path | None,
    video_source: str,
    has_audio: bool,
) -> list[str]:
    """Assemble FFmpeg per-input arguments for night-sparse batch rendering."""
    hw_args = _hw_decode_input_args(encoder)
    args: list[str] = []
    if has_dense and descriptor_path is not None:
        args += ["-fflags", "+genpts", "-segment_time_metadata", "1", "-f", "concat", "-safe", "0", *hw_args, "-i", str(descriptor_path)]
    args += ["-fflags", "+genpts", "-discard", "nokey", *hw_args, "-i", video_source]
    if has_audio:
        args += ["-i", video_source]
    return args


STAGING_MAX_CACHE_BYTES = 8 * 1024**3
_staging_locks: dict[str, threading.Lock] = {}
_staging_pins: dict[Path, int] = {}
_staging_reservations: dict[Path, int] = {}
_staging_registry_lock = threading.Lock()


def _staged_path(source: Path, stat) -> Path:
    identity = f"{source.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return TEMP_DIR / "staging" / f"{digest}{source.suffix}"


def _get_stage_lock(digest: str) -> threading.Lock:
    with _staging_registry_lock:
        if digest not in _staging_locks:
            _staging_locks[digest] = threading.Lock()
        return _staging_locks[digest]


def _reserve_staging(partial: Path, size: int) -> bool:
    """Caller holds registry lock. Count in-flight copies at their full reserved size."""
    limit = STAGING_MAX_CACHE_BYTES
    stage_dir = partial.parent
    outstanding = sum(n for path, n in _staging_reservations.items() if path.parent == stage_dir)
    if size + outstanding > limit or shutil.disk_usage(stage_dir).free < size + outstanding + 2 * 1024**3:
        return False
    total = size + outstanding
    candidates = []
    for path in stage_dir.iterdir():
        if path in _staging_reservations or not path.is_file():
            continue
        stat = path.stat()
        total += stat.st_size
        # Only evict a cache entry named by _staged_path, including abandoned partials.
        stem = path.with_suffix("").stem if path.suffix == ".part" else path.stem
        if len(stem) == 16 and all(ch in "0123456789abcdef" for ch in stem) and not _staging_pins.get(path):
            candidates.append((stat.st_mtime_ns, path, stat.st_size))
    if total - sum(item[2] for item in candidates) > limit:
        return False
    for _, path, length in sorted(candidates):
        if total <= limit:
            break
        path.unlink()
        total -= length
    _staging_reservations[partial] = size
    return True


def _cached_stage(staged: Path, expected_size: int, pin: bool) -> Path | None:
    """Caller holds registry lock so lookup and pin cannot race eviction."""
    try:
        if staged.stat().st_size != expected_size:
            return None
    except FileNotFoundError:
        return None
    if pin:
        _staging_pins[staged] = _staging_pins.get(staged, 0) + 1
    return staged


def release_staged_source(staged: Path | None, *, unlink_if_unpinned: bool = False) -> bool:
    """Release only a pin issued for a staged copy. Raw source paths never get unlinked."""
    with _staging_registry_lock:
        count = _staging_pins.get(staged, 0)
        if not count:
            return False
        if count > 1:
            _staging_pins[staged] = count - 1
            return False
        del _staging_pins[staged]
        if unlink_if_unpinned:
            try:
                staged.unlink(missing_ok=True)
                return True
            except OSError:
                logger.warning("Staged copy retained after release: %s", staged.name, exc_info=True)
        return False


def get_staged_source(source: str | Path, *, pin: bool = False) -> Path | None:
    """Look up only the current source generation."""
    path = Path(source)
    try:
        stat = path.stat()
        staged = _staged_path(path, stat)
        with _staging_registry_lock:
            return _cached_stage(staged, stat.st_size, pin)
    except OSError:
        return None


def _stage_source_for_render(
    source: str | Path, *, needed=None, pin: bool = False, stage_label: str = "render_stage",
) -> Path | None:
    """Keep admission and promotion atomic without serializing independent copies."""
    source_path = Path(source)
    try:
        stat = source_path.stat()
        staged = _staged_path(source_path, stat)
        staged.parent.mkdir(parents=True, exist_ok=True)
        partial = staged.with_suffix(staged.suffix + ".part")
        with _get_stage_lock(staged.stem):
            if needed is not None and not needed():
                return None
            with _staging_registry_lock:
                cached = _cached_stage(staged, stat.st_size, pin)
                if cached is not None:
                    return cached
                if not _reserve_staging(partial, stat.st_size):
                    return None
            try:
                from src.hardware.scheduler import get_disk_semaphore
                disk = get_disk_semaphore()
                if not acquire_with_retry(disk, timeout=30.0, retries=6):
                    logger.warning("Staging I/O admission failed for %s", source_path.name)
                    return None
                started = time.monotonic()
                try:
                    shutil.copyfile(source_path, partial)
                    after = source_path.stat()
                    if (after.st_mtime_ns != stat.st_mtime_ns or after.st_size != stat.st_size
                            or partial.stat().st_size != stat.st_size):
                        raise OSError("Source identity changed while staging")
                    with _staging_registry_lock:
                        partial.replace(staged)
                        del _staging_reservations[partial]
                        if pin:
                            _staging_pins[staged] = _staging_pins.get(staged, 0) + 1
                finally:
                    disk.release()
            finally:
                with _staging_registry_lock:
                    _staging_reservations.pop(partial, None)
                    partial.unlink(missing_ok=True)
        elapsed = max(0.001, time.monotonic() - started)
        size_mb = stat.st_size / 1024**2
        get_perf().add(PerfRecord(
            stage=stage_label, file=source_path.name, gpu="cpu", duration=elapsed,
            extra={"size_mb": size_mb, "speed_mb_s": round(size_mb / elapsed, 1)},
            start_time=round(started, 3), end_time=round(started + elapsed, 3),
        ))
        return staged
    except OSError as exc:
        raise_if_storage_unavailable(str(source_path), str(exc), cause=exc)
        logger.warning("Staging unavailable for %s: %s", source_path.name, exc)
        return None


def build_batch_render(batch_segs, bi, enc_for_batch, fps, width, height, seg_cfg, out_cfg, audio_cfg, date, cam_index, rows, *, config=None, inspect_only=False, cache_observer=None, inspect_fallback=False):
    from copy import deepcopy
    cfg = _safe_load_config(config)
    render_cfg = cfg.get("render", {})

    batch_copy = _normalize_file_timeline(deepcopy(batch_segs))
    files = list(dict.fromkeys(s.filepath for s in batch_copy))
    _reindex_timeline(batch_copy, files)

    scale_mode = "cuda_passthrough" if enc_for_batch == "nv" else ("qsv" if enc_for_batch == "qsv" else "cpu")
    has_dynamic = any(s.state in ACTIVE_STATES for s in batch_copy)
    all_dynamic = bool(batch_copy) and all(s.state in ACTIVE_STATES for s in batch_copy)
    has_file_audio = any(r.get("has_audio") for r in rows if r.get("filepath") in files)
    sample_window_s = render_cfg.get("static_sample_window_s", 10.0)
    coalesce_gap_s = render_cfg.get("dynamic_coalesce_gap_s", 20.0)
    window_max_s = render_cfg.get("dynamic_window_max_s", 600.0)

    tail = batch_copy[-1] if batch_copy else None
    needs_dense_tail = tail is not None and tail.state in ACTIVE_STATES and (
        tail.end_in_file - tail.start_in_file < (1 / fps) - 1e-9
    )
    virtual_enabled = (
        bool(render_cfg.get("virtual_concat_enabled", True))
        and render_cfg.get("static_mode") != "continuous"
        and len(files) == 1
        and not all_dynamic
        and not needs_dense_tail
        and (not has_dynamic or bool(render_cfg.get("virtual_concat_mixed_enabled", False)))
    )
    prebuilt_plan = None
    if virtual_enabled and has_dynamic:
        prebuilt_plan = build_compact_virtual_concat_plan(
            batch_copy, static_sample_window_s=sample_window_s,
            dynamic_coalesce_gap_s=coalesce_gap_s, dynamic_window_max_s=window_max_s,
        )
        effective_decoded = max(0.0, prebuilt_plan.decoded_duration - 10.0)
        decode_ratio = effective_decoded / max(0.001, prebuilt_plan.source_duration)
        max_ratio = float(render_cfg.get("virtual_concat_max_decode_ratio", 0.80))
        if decode_ratio > max_ratio:
            logger.info("virtual concat batch %d skipped: decode coverage %.1f%% exceeds %.1f%%",
                        bi, decode_ratio * 100.0, max_ratio * 100.0)
            virtual_enabled = False
            prebuilt_plan = None

    descriptor_path = None
    staged_source = None
    input_args = None
    plan = None
    night_sparse_plan = None
    prepare_input = None
    if virtual_enabled:
        plan_builder = build_compact_virtual_concat_plan if has_dynamic else build_virtual_concat_plan
        plan = prebuilt_plan or plan_builder(
            batch_copy, static_sample_window_s=sample_window_s,
            dynamic_coalesce_gap_s=coalesce_gap_s, dynamic_window_max_s=window_max_s,
        )
        descriptor_path = TEMP_DIR / "runtime" / f"_edl_batch{bi}_{date}_cam{cam_index}.ffconcat"

        def _prepare_virtual_input():
            nonlocal staged_source
            descriptor_path.parent.mkdir(parents=True, exist_ok=True)
            if render_cfg.get("local_staging_enabled", True):
                staged_source = _stage_source_for_render(files[0], pin=True)
            edl_text = (
                plan_builder(
                    batch_copy, static_sample_window_s=sample_window_s, source_override=staged_source,
                    dynamic_coalesce_gap_s=coalesce_gap_s, dynamic_window_max_s=window_max_s,
                ).text if staged_source is not None else plan.text
            )
            descriptor_path.write_text(edl_text, encoding="utf-8")
            if has_file_audio and len(input_args) >= 2 and input_args[-2] == "-i":
                input_args[-1] = str(staged_source) if staged_source is not None else files[0]
            return True

        prepare_input = _prepare_virtual_input
        input_args = [
            "-fflags", "+genpts", "-segment_time_metadata", "1", "-f", "concat", "-safe", "0",
            *_hw_decode_input_args(enc_for_batch), "-i", str(descriptor_path),
        ]
        if has_file_audio:
            input_args += ["-i", files[0]]
    elif (
        not needs_dense_tail and bool(render_cfg.get("night_sparse_enabled", True))
        and render_cfg.get("static_mode") != "continuous" and len(files) == 1
    ):
        night_min_dur = float(render_cfg.get("night_sparse_min_duration_s", 16.0))
        night_sparse_plan = build_night_sparse_plan(
            batch_copy, min_night_duration_s=night_min_dur,
            dynamic_coalesce_gap_s=float(coalesce_gap_s), dynamic_window_max_s=float(window_max_s),
        )
        if night_sparse_plan is not None:
            if night_sparse_plan.has_dense:
                descriptor_path = TEMP_DIR / "runtime" / f"_edl_dense_batch{bi}_{date}_cam{cam_index}.ffconcat"

            def _prepare_night_sparse_input():
                nonlocal staged_source
                if render_cfg.get("local_staging_enabled", True):
                    staged_source = _stage_source_for_render(files[0], pin=True)
                video_src = str(staged_source) if staged_source is not None else files[0]
                if night_sparse_plan.has_dense and descriptor_path is not None:
                    descriptor_path.parent.mkdir(parents=True, exist_ok=True)
                    edl_text = (
                        build_night_sparse_plan(
                            batch_copy, min_night_duration_s=night_min_dur, source_override=video_src,
                            dynamic_coalesce_gap_s=float(coalesce_gap_s), dynamic_window_max_s=float(window_max_s),
                        ).edl_text if staged_source is not None else night_sparse_plan.edl_text
                    )
                    descriptor_path.write_text(edl_text or "", encoding="utf-8")
                input_args[:] = _build_night_sparse_input_args(
                    enc_for_batch, night_sparse_plan.has_dense, descriptor_path,
                    video_src, has_file_audio,
                )
                return True

            prepare_input = _prepare_night_sparse_input
            input_args = _build_night_sparse_input_args(
                enc_for_batch, night_sparse_plan.has_dense, descriptor_path,
                files[0], has_file_audio,
            )

    if not virtual_enabled and night_sparse_plan is None and render_cfg.get("local_staging_enabled", True) and len(files) == 1:
        is_all_dynamic_direct = bool(
            batch_copy and all(s.state in (SegmentState.DYNAMIC, SegmentState.DYNAMIC_AUDIO) for s in batch_copy)
        )

        def _prepare_direct_input():
            nonlocal staged_source
            staged_source = (
                get_staged_source(files[0], pin=True) if is_all_dynamic_direct
                else _stage_source_for_render(files[0], pin=True)
            )
            return True

        prepare_input = _prepare_direct_input

    if night_sparse_plan is not None:
        filter_timeline = list(night_sparse_plan.mapped_timeline)
        source_timeline = list(night_sparse_plan.source_timeline)
        sparse_inputs = {night_sparse_plan.sparse_input_index}
        audio_input_idx_override = (2 if night_sparse_plan.has_dense else 1) if has_file_audio else None
    else:
        filter_timeline = list(plan.mapped_timeline) if plan and plan.mapped_timeline else batch_copy
        source_timeline = list(plan.source_timeline) if plan and plan.source_timeline else batch_copy
        sparse_inputs = None
        audio_input_idx_override = None

    common_filter_kwargs = dict(
        config=cfg, rows=rows, output_fps=fps, output_width=width, output_height=height,
        static_keyframe_interval=seg_cfg.get("static_keyframe_interval", 30.0),
        keyframe_display_duration=seg_cfg.get("keyframe_display_duration", 0.5),
        min_static_display_duration=seg_cfg.get("min_static_display_duration", 1.5),
        max_static_display_duration=seg_cfg.get("max_static_display_duration", 2.0),
        scale_mode=scale_mode,
        speed_ramping=render_cfg.get("speed_ramping_enabled", seg_cfg.get("speed_ramping_enabled", True)),
        ramp_duration_s=render_cfg.get("ramp_duration_s", seg_cfg.get("ramp_duration_s", 1.0)),
        audio_fade_duration_s=render_cfg.get("audio_fade_duration_s", seg_cfg.get("audio_fade_duration_s", 0.15)),
        timecode_osd=render_cfg.get("timecode_osd_enabled", False),
        base_date=date,
    )
    fc = build_concat_filter(
        filter_timeline,
        **common_filter_kwargs,
        preselected_static=virtual_enabled,
        simple_dynamic=(not virtual_enabled and len(batch_copy) == 1 and
                        batch_copy[0].state in ("DYNAMIC", "DYNAMIC_AUDIO")),
        audio_input_offset=1 if virtual_enabled and has_file_audio else 0,
        audio_input_index_override=audio_input_idx_override,
        sparse_inputs=sparse_inputs,
        source_timeline=source_timeline,
    )

    batch_path = TEMP_DIR / f"_batch{bi}_{date}_cam{cam_index}.mp4"
    files_with_dynamic = {s.filepath for s in batch_copy if s.state in ACTIVE_STATES}
    pure_static_files = {f for f in files if f not in files_with_dynamic}
    expected_duration = sum(d for d, _ in compute_display_plans(
        batch_copy, **display_plan_options(cfg, segment_config=seg_cfg, output_config=out_cfg),
    ))
    interval = seg_cfg.get("static_keyframe_interval", 30.0)
    pure_static_files = {f for f in pure_static_files if all(
        s.end_in_file - s.start_in_file >= 2 * interval for s in batch_copy if s.filepath == f)}
    if virtual_enabled:
        pure_static_files = set()
        logger.info("virtual concat batch %d: %d EDL ranges (%d static samples), one decoder context",
                    bi, plan.entries, plan.static_entries)
    elif night_sparse_plan is not None:
        pure_static_files = set()
        logger.info("night-sparse batch %d (%s): %d sparse >=%.0fs spans (%.1fs/%.1fs), mode=%s",
                    bi, enc_for_batch, night_sparse_plan.sparse_segments,
                    float(render_cfg.get("night_sparse_min_duration_s", 16.0)),
                    night_sparse_plan.sparse_source_duration, night_sparse_plan.total_source_duration,
                    "dual-edl" if night_sparse_plan.has_dense else "sparse-only")
    if render_cfg.get("static_mode") == "continuous":
        pure_static_files = set()
    fingerprint_salt = (
        plan.text if plan
        else (night_sparse_plan.edl_text or "night-sparse-only-v1" if night_sparse_plan is not None else "")
    )
    analysis_rows = [r for r in rows if r.get("filepath") in files and r.get("processing_fingerprint")]

    def run_fallback(probe_only, observer):
        fallback_fc = build_concat_filter(batch_copy, **common_filter_kwargs)
        return _run_batch_render(
            files, fallback_fc, batch_path, enc_for_batch, fps, out_cfg, audio_cfg,
            date, cam_index, config=cfg, batch_idx=bi, pure_static_files=set(),
            expected_duration=expected_duration, fingerprint_salt="virtual-fallback-v1",
            inspect_only=probe_only, cache_observer=observer, analysis_rows=analysis_rows,
        )

    def compatible_cached_batch():
        if virtual_enabled or night_sparse_plan is not None:
            probes = []
            run_fallback(True, probes.append)
            if any(probe["cache_hit"] for probe in probes):
                return True
        hardware_backends = ("nv", "qsv", "cpu_nvenc")
        policy = cfg.get("pipeline", {}).get("render_gpu_policy", "heterogeneous")
        if policy != "heterogeneous" or enc_for_batch not in hardware_backends:
            return False
        for backend in hardware_backends:
            if backend == enc_for_batch:
                continue
            probes = []
            build_batch_render(batch_segs, bi, backend, fps, width, height, seg_cfg, out_cfg, audio_cfg,
                               date, cam_index, rows, config=cfg, inspect_only=True, cache_observer=probes.append, inspect_fallback=True)
            if any(probe["cache_hit"] for probe in probes):
                return True
        return False

    retain_inputs = False
    try:
        primary_started = time.monotonic()
        result = _run_batch_render(
            files, fc, batch_path, enc_for_batch, fps, out_cfg, audio_cfg,
            date, cam_index, config=cfg, batch_idx=bi, pure_static_files=pure_static_files,
            expected_duration=expected_duration, input_args=input_args,
            fingerprint_salt=fingerprint_salt, prepare_input=prepare_input,
            inspect_only=inspect_only, cache_observer=cache_observer,
            alternate_cache=compatible_cached_batch, analysis_rows=analysis_rows,
        )
        if inspect_only and inspect_fallback and (virtual_enabled or night_sparse_plan is not None):
            run_fallback(True, cache_observer)
        if result is not None or (not virtual_enabled and night_sparse_plan is None) or FFmpegProcessRegistry.is_interrupted():
            return result

        raise_if_storage_unavailable(files[0])
        primary_path = "virtual concat" if virtual_enabled else "night-sparse"
        logger.warning(
            "%s batch %d failed validation; retrying continuous path", primary_path, bi,
            extra={"event": "batch_fallback", "reason": "RENDER_PATH_FALLBACK", "batch": bi, "date": date, "cam": cam_index,
                   "disposition": "continuous_render"},
        )
        if run := current_run.get():
            run.note(bi, "已切换连续渲染", new_attempt=True)
        fallback_started = time.monotonic()
        try:
            return run_fallback(False, cache_observer)
        finally:
            get_perf().add(PerfRecord(stage="render_fallback", file=batch_path.name, gpu=enc_for_batch,
                duration=time.monotonic() - fallback_started,
                extra={"primary_attempt_s": fallback_started - primary_started, "primary_path": primary_path}))
    except RenderTerminationUnconfirmed:
        retain_inputs = True
        raise
    finally:
        if descriptor_path is not None and not inspect_only and not retain_inputs:
            descriptor_path.unlink(missing_ok=True)
        if not inspect_only and not retain_inputs and staged_source is not None:
            release_staged_source(staged_source, unlink_if_unpinned=True)


def _run_batch_render(input_files, filter_complex, output_path, encoder, fps, out_cfg, audio_cfg, date, cam_index, batch_idx=0, pure_static_files=None, expected_duration=None, input_args=None, fingerprint_salt="", prepare_input=None, config=None, inspect_only=False, cache_observer=None, alternate_cache=None, analysis_rows=()) -> str | None:
    """Own the whole batch, including atomic publication."""
    from src.core.process_lock import exclusive_file_lock

    output = Path(output_path)
    identity = hashlib.sha256(os.path.normcase(str(output.resolve())).encode()).hexdigest()
    with ExitStack() as stack:
        if not inspect_only:
            try:
                with _batch_lock_guard:
                    previous = _retained_batch_locks.get(identity)
                    if previous is not None:
                        FFmpegProcessRegistry.reap_cleanups()
                        tmp_key = str(output.with_name(f"{output.stem}.tmp.mp4"))
                        if FFmpegProcessRegistry.is_owned(tmp_key):
                            raise RenderTerminationUnconfirmed(f"Batch output already owned or cleanup pending: {tmp_key}")
                        previous.close()
                        del _retained_batch_locks[identity]
                    stack.enter_context(exclusive_file_lock(
                        output.parent / ".task_locks" / ("batch-" + identity + ".lock"),
                        conflict=f"Batch output already owned: {output}"))
            except RuntimeError as error:
                raise RenderTerminationUnconfirmed(str(error)) from error
        try:
            return _run_batch_render_owned(
                input_files, filter_complex, output, encoder, fps, out_cfg, audio_cfg,
                date, cam_index, batch_idx=batch_idx, pure_static_files=pure_static_files,
                expected_duration=expected_duration, input_args=input_args,
                fingerprint_salt=fingerprint_salt, prepare_input=prepare_input, config=config,
                inspect_only=inspect_only, cache_observer=cache_observer,
                alternate_cache=alternate_cache, source_stack=stack, analysis_rows=analysis_rows)
        except MediaTerminationUnconfirmed as error:
            if not inspect_only:
                with _batch_lock_guard:
                    _retained_batch_locks[identity] = stack.pop_all()
            if isinstance(error, RenderTerminationUnconfirmed):
                raise
            raise RenderTerminationUnconfirmed(f"Batch cleanup unconfirmed: {output}") from error


def _run_batch_render_owned(input_files, filter_complex, output_path, encoder, fps, out_cfg, audio_cfg, date, cam_index, batch_idx=0, pure_static_files=None, expected_duration=None, input_args=None, fingerprint_salt="", prepare_input=None, config=None, inspect_only=False, cache_observer=None, alternate_cache=None, source_stack=None, analysis_rows=()) -> str | None:
    output_path = Path(output_path)
    tmp_output_path = output_path.with_name(f"{output_path.stem}.tmp.mp4")
    key = str(tmp_output_path)
    FFmpegProcessRegistry.reap_cleanups()
    if FFmpegProcessRegistry.is_owned(key):
        raise RenderTerminationUnconfirmed(f"Batch output already owned or cleanup pending: {key}")
    if FFmpegProcessRegistry.is_interrupted():
        logger.info("batch-render cam%d batch%d cancelled before launch", cam_index, batch_idx)
        return None

    cfg = _safe_load_config(config)
    render_cfg = cfg.get("render", {})
    from src.hardware.render_cache import render_fingerprint, reusable, valid_video, save_manifest
    graph_identity = filter_complex + fingerprint_salt

    def current_fingerprint():
        from src.core.identity import verify_analysis_inputs
        identity = render_fingerprint(input_files, graph_identity, encoder, fps, out_cfg, audio_cfg, cfg)
        verify_analysis_inputs(analysis_rows, cfg)
        return identity

    fingerprint = current_fingerprint()
    expected_frames = round(expected_duration * fps) if expected_duration is not None else None
    cache_hit = reusable(output_path, fingerprint, expected_duration, require_audio=True, expected_frames=expected_frames)
    if cache_observer is not None:
        cache_observer({"batch_index": batch_idx, "output_file": str(output_path),
                        "fingerprint": fingerprint, "cache_hit": cache_hit,
                        "encoder": encoder, "expected_duration_s": expected_duration,
                        "source_files": list(map(str, input_files)),
                        "path_kind": "fallback" if fingerprint_salt == "virtual-fallback-v1" else "primary"})
    if inspect_only:
        # Inspect the same graph and fingerprint without preparing/staging inputs
        # or launching an encoder. A miss is not a completed render artifact.
        return str(output_path)
    if cache_hit or (alternate_cache and Path(output_path).is_file() and alternate_cache()):
        if run := current_run.get():
            run.batch(batch_idx, "reused")
        logger.info("Reusing verified batch %s", output_path.name, extra={"event": "batch_reused"})
        return str(output_path)

    if prepare_input is not None:
        try:
            if not prepare_input():
                logger.warning("batch-render cam%d batch%d input preparation failed", cam_index, batch_idx)
                return None
        except InputStorageUnavailable:
            raise
        except Exception:
            logger.exception("batch-render cam%d batch%d input preparation failed", cam_index, batch_idx)
            return None

    read_paths = {}
    if input_args is None:
        for source in input_files:
            staged = get_staged_source(source, pin=True) if source_stack is not None else None
            if staged is not None:
                source_stack.callback(release_staged_source, staged)
            read_paths[source] = str(staged or source)

    hwaccel_args = []
    if input_args is not None:
        hwaccel_args = list(input_args)
    else:
        dec_args = _hw_decode_input_args(encoder)
        for fp in input_files:
            hwaccel_args += ["-fflags", "+genpts"]
            if pure_static_files and str(fp) in pure_static_files:
                hwaccel_args += ["-discard", "nokey", "-skip_frame", "nokey"]
            hwaccel_args += [*dec_args, "-i", read_paths[fp]]

    enc_args = _build_enc_args(encoder, out_cfg)
    audio_codec = audio_cfg.get("codec", "aac")
    audio_bitrate = audio_cfg.get("bitrate", "96k")
    audio_channels = audio_cfg.get("channels", 1)

    cmd = ["ffmpeg", "-hide_banner", "-y", "-nostdin"]
    if encoder == "nv":
        cmd += ["-init_hw_device", "cuda=gpu:0"]
    elif encoder == "qsv":
        cmd += ["-init_hw_device", "qsv=qsv"]
    cmd += hwaccel_args

    runtime_dir = runtime_temp_dir(TEMP_DIR)
    fc_script = runtime_dir / f"_fc_batch{batch_idx}_{date}_cam{cam_index}.txt"
    fc_script.write_text(filter_complex, encoding="utf-8")
    if encoder == "nv":
        cmd += ["-filter_hw_device", "gpu"]
    cmd += ["-/filter_complex", str(fc_script), "-map", "[v]", "-map", "[a]", "-r", str(fps)]
    cmd += enc_args
    tmp_output_path.unlink(missing_ok=True)
    cmd += ["-c:a", audio_codec, "-b:a", audio_bitrate, "-ac", str(audio_channels)]
    if encoder not in ("cpu", "software"):
        cmd += ["-tag:v", "hev1"]
    cmd += [str(tmp_output_path)]

    if encoder == "qsv":
        from src.hardware.scheduler import get_qsv_render_semaphore
        io_sem = VideoLease(get_qsv_render_semaphore(), 1 if input_args is not None else len(input_files))
    elif encoder in ("cpu", "software"):
        from src.hardware.scheduler import get_disk_semaphore

        class _CpuVideoLease:
            def __init__(self, inputs=1):
                self.disk = None
                self.inputs = max(1, inputs)
                self.resource_name = f"input I/O ({self.inputs} files)"

            def acquire(self, timeout=30.0):
                self.disk = get_disk_semaphore()
                return self.disk.acquire(timeout=timeout, weight=self.inputs)

            def release(self):
                if self.disk is not None:
                    d = self.disk
                    self.disk = None
                    d.release(weight=self.inputs)

        io_sem = _CpuVideoLease(1 if input_args is not None else len(input_files))
    else:
        from src.hardware.scheduler import get_nvenc_semaphore
        io_sem = VideoLease(get_nvenc_semaphore(), 1 if input_args is not None else len(input_files))
    err_log = runtime_dir / f"_stderr_batch{batch_idx}_{date}_cam{cam_index}.log"

    # AGENTS.md 铁律：acquire 必须带 timeout 并重试，禁止无限阻塞
    # 渲染是产出关键路径，预算放宽至 30s×10：等待解码租约释放远优于批次 abort
    if FFmpegProcessRegistry.is_interrupted():
        fc_script.unlink(missing_ok=True)
        return None
    lease_wait_t0 = time.monotonic()
    if not acquire_with_retry(io_sem, timeout=30.0, retries=10):
        if not FFmpegProcessRegistry.is_interrupted():
            logger.warning(
                "batch-render cam%d batch%d: io semaphore acquire timeout, aborting",
                cam_index, batch_idx,
            )
        fc_script.unlink(missing_ok=True)
        return None
    lease_wait = round(time.monotonic() - lease_wait_t0, 3)


    proc: subprocess.Popen | None = None
    retain_lease = False
    completed_process = False
    t0 = time.monotonic()
    try:
        with open(err_log, "wb") as f_err:
            proc = FFmpegProcessRegistry.start(str(tmp_output_path),cmd,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=f_err)
            if encoder == "qsv":
                base_timeout = max(render_cfg.get("qsv_timeout_s", 600), len(input_files) * 300)
                dur_timeout = int((expected_duration or 0) * 2.5) + 60
                render_timeout = max(base_timeout, dur_timeout)
            else:
                render_timeout = max(3600, len(input_files) * 600)
            inactivity_timeout = float(render_cfg.get("inactivity_timeout_s", 120.0))
            configured_startup_timeout = float(
                render_cfg.get("startup_inactivity_timeout_s", 600.0)
            )
            # Opening several remote 4K MP4 inputs is serial inside FFmpeg and
            # can legitimately take minutes while analysis is also reading the
            # NAS.  Do not apply the steady-state encoder timeout before the
            # first frame/output byte exists.
            startup_timeout = _startup_watchdog_timeout(
                len(input_files), inactivity_timeout,
                configured_startup_timeout, render_timeout,
            )
            last_active_time = time.monotonic()
            last_frame_count = -1
            last_output_size = 0
            last_stderr_size = 0
            encoding_started = False

            try:
                while True:
                    try:
                        proc.wait(timeout=2.0)
                        completed_process = True
                        break
                    except subprocess.TimeoutExpired:
                        pass

                    now = time.monotonic()
                    if now - t0 > render_timeout:
                        raise subprocess.TimeoutExpired(cmd, render_timeout)

                    # 动态心跳与停滞检测 (Inactivity Watchdog)
                    has_progress = False
                    try:
                        cur_output_size = tmp_output_path.stat().st_size
                        if cur_output_size > last_output_size:
                            has_progress = True
                            last_output_size = cur_output_size
                            if cur_output_size > 0:
                                encoding_started = True
                    except OSError:
                        pass

                    progress = _parse_ffmpeg_progress(err_log)
                    cur_frames = progress.get("enc_frames", -1)
                    if cur_frames > last_frame_count:
                        has_progress = True
                        last_frame_count = cur_frames
                        if run := current_run.get():
                            run.progress(batch_idx, cur_frames)
                        if cur_frames >= 0:
                            encoding_started = True

                    # Before encoding starts, FFmpeg emits input/container
                    # discovery to stderr.  Growth proves that startup is still
                    # advancing even though no encoded frame exists yet.
                    if not encoding_started:
                        try:
                            cur_stderr_size = err_log.stat().st_size
                            if cur_stderr_size > last_stderr_size:
                                has_progress = True
                                last_stderr_size = cur_stderr_size
                        except OSError:
                            pass

                    if has_progress:
                        last_active_time = now
                    active_timeout = inactivity_timeout if encoding_started else startup_timeout
                    if not has_progress and now - last_active_time > active_timeout:
                        if run := current_run.get():
                            run.note(batch_idx, "编码无进展，正在终止")
                        logger.warning(
                            "batch-render cam%d batch%d stalled on %s during %s "
                            "(no progress for %.1fs, frame=%d), terminating process",
                            cam_index, batch_idx, encoder,
                            "encoding" if encoding_started else "startup",
                            now - last_active_time, last_frame_count,
                            extra={"reason": "ENCODER_STALLED", "date": date, "cam": cam_index, "batch": batch_idx,
                                   "disposition": "terminate"},
                        )
                        return None
            except subprocess.TimeoutExpired:
                logger.warning("Render timeout expired on %s for %s, killing process", encoder, tmp_output_path)
                return None
            finally:
                termination_started = time.monotonic()
                try:
                    FFmpegProcessRegistry.terminate(key)
                    FFmpegProcessRegistry.wait_for_exit(proc, timeout=5)
                except BaseException as error:
                    retain_lease = True
                    FFmpegProcessRegistry.defer_cleanup(key, proc, io_sem)
                    logger.error("Batch termination unconfirmed; retained process, lease and temporary assets: %s", key)
                    raise RenderTerminationUnconfirmed(f"Batch termination unconfirmed; retained resources: {key}") from error
                if proc.returncode != 0:
                    logger.info("Batch %d encoder termination confirmed after %.3fs", batch_idx, time.monotonic() - termination_started,
                                extra={"reason": "ENCODER_TERMINATED", "date": date, "cam": cam_index, "batch": batch_idx})
                FFmpegProcessRegistry.deregister(key, proc)
    except MediaStartTerminationUnconfirmed as error:
        proc, key = error.process, error.process_key
        retain_lease = True
        FFmpegProcessRegistry.defer_cleanup(key, proc, io_sem)
        raise RenderTerminationUnconfirmed(f"Batch startup termination unconfirmed: {key}") from error
    except RenderTerminationUnconfirmed:
        raise
    except KeyboardInterrupt:
        tmp_output_path.unlink(missing_ok=True)
        raise
    except Exception:
        logger.exception("batch-render cam%d batch%d spawn/IO error", cam_index, batch_idx)
        tmp_output_path.unlink(missing_ok=True)
        return None
    finally:
        # 信号量释放单次原则 + 超时/失败路径统一清理临时脚本
        if not retain_lease:
            io_sem.release()
            fc_script.unlink(missing_ok=True)
            if not completed_process or proc is None or proc.returncode != 0:
                tmp_output_path.unlink(missing_ok=True)

    elapsed = time.monotonic() - t0

    if proc is not None and proc.returncode == 0 and tmp_output_path.exists():
        try:
            val_diag = {}
            if valid_video(tmp_output_path, expected_duration, require_audio=True, diagnostics=val_diag, expected_frames=expected_frames):
                # 原子重命名为正式批次成片，保证断点续传绝不复用半成品
                try:
                    publish_fingerprint = current_fingerprint()
                except Exception:
                    tmp_output_path.unlink(missing_ok=True)
                    raise
                if publish_fingerprint != fingerprint:
                    tmp_output_path.unlink(missing_ok=True)
                    raise RuntimeError(f"Input identity changed during batch {batch_idx}; render discarded")
                tmp_output_path.replace(output_path)
                save_manifest(output_path, fingerprint, duration=val_diag.get("duration", expected_duration))
                if run := current_run.get():
                    run.batch(batch_idx, "encoded")
                logger.info("Batch %d encoded", batch_idx, extra={"event": "batch_encoded"})
            else:
                logger.warning("batch-render cam%d batch%d output failed container/duration validation (%d bytes), discarding",
                               cam_index, batch_idx, tmp_output_path.stat().st_size)
                tmp_output_path.unlink(missing_ok=True)
                err_log.unlink(missing_ok=True)
                return None
        except OSError as e:
            logger.warning("batch-render atomic rename failed: %s", e)
            return None

        # 持久化编码吞吐指标
        enc_stats = _parse_ffmpeg_progress(err_log)
        size_mb = 0.0
        try:
            size_mb = round(output_path.stat().st_size / (1024 * 1024), 1)
        except OSError:
            pass
        get_perf().add(
            PerfRecord(
                stage="render_enc",
                file=output_path.name,
                gpu=encoder,
                duration=round(elapsed, 3),
                extra={**enc_stats, "size_mb": size_mb, "sem_wait": lease_wait},
                start_time=round(t0, 3),
                end_time=round(time.monotonic(), 3),
            )
        )
        err_log.unlink(missing_ok=True)
        return str(output_path)

    err_tail = ""
    if err_log.exists():
        try:
            err_tail = err_log.read_bytes()[-8192:].decode("utf-8", errors="replace")
        except Exception:
            pass
        err_log.unlink(missing_ok=True)
    # 删除残缺产物，防止断点续渲复用损坏批次（如 OOM -12 部分写出的 mp4）
    try:
        tmp_output_path.unlink(missing_ok=True)
    except OSError:
        pass

    clean_err = _clean_ffmpeg_error(err_tail)
    # STATUS_CONTROL_C_EXIT is conclusive even when stderr contains stream
    # headers or progress. The signal's sender is not necessarily the user.
    external_interruption = (
        "received signal 2" in err_tail
        or (proc is not None and proc.returncode in (3221225786, -1073741510))
    )
    is_interrupted = (
        FFmpegProcessRegistry.is_interrupted()
        or external_interruption
        or (proc is not None and proc.returncode in (255, -2, 130, -9, 15, 1) and not clean_err)
    )
    if is_interrupted:
        logger.info(
            "batch-render cam%d batch%d terminated by signal (code=%s)",
            cam_index, batch_idx, proc.returncode if proc is not None else "unknown",
        )
        if external_interruption:
            raise RenderInterrupted(
                f"cam{cam_index} batch{batch_idx}: FFmpeg interrupted (code={proc.returncode})"
            )
    else:
        logger.error(
            "batch-render cam%d batch%d failed after %.1fs (code=%s):\n%s",
            cam_index, batch_idx, elapsed,
            proc.returncode if proc is not None else "unknown",
            clean_err or "Process terminated abnormally without explicit error log.",
        )
    return None


def _preserve_concat_failure(output, temporary, concat_list, report, stderr):
    """Keep the first failure per output, within a bounded diagnostic budget."""
    import json
    root = output.parent / ".concat_failures"
    destination = root / output.stem
    try:
        root.mkdir(exist_ok=True)
        if destination.exists() or sum(p.is_dir() for p in root.iterdir()) >= 32:
            logger.warning("concat diagnostics already retained or report budget reached: %s", root)
            return
        destination.mkdir()
        retained_bytes = sum(p.stat().st_size for p in root.glob("*/failed.mp4"))
        if temporary.exists() and retained_bytes + temporary.stat().st_size <= 16 * 1024**3:
            temporary.replace(destination / "failed.mp4")
            report["retained_media"] = str(destination / "failed.mp4")
        elif temporary.exists():
            report["media_retention_skipped"] = "16 GiB diagnostic budget reached"
        if concat_list.exists():
            concat_list.replace(destination / "inputs.ffconcat")
        bounded_stderr = stderr.encode("utf-8")[-65536:].decode("utf-8", errors="ignore")
        (destination / "stderr.log").write_bytes(bounded_stderr.encode("utf-8"))
        (destination / "failure.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        logger.warning("concat failure diagnostics retained: %s", destination)
    except OSError:
        logger.exception("could not retain concat failure diagnostics for %s", output)


def _probe_batch_duration(p: Path) -> float | None:
    """Resolve authoritative video-clock duration for a rendered batch MP4."""
    try:
        from src.hardware.render_cache import _manifest_path, file_identity
        mp = _manifest_path(p)
        if mp.exists():
            import json
            manifest = json.loads(mp.read_text(encoding="utf-8"))
            if manifest.get("output") == file_identity(p) and manifest.get("duration"):
                d = float(manifest["duration"])
                if d > 0:
                    return d
    except Exception:
        pass
    try:
        import av
        with av.open(str(p), timeout=30.0) as container:
            # Video owns the frame clock. AAC padding must not move
            # the next video's start and create a visible gap.
            c_dur = float(container.duration or 0) / av.time_base if container.duration else 0.0
            v_dur = 0.0
            if container.streams.video:
                v = container.streams.video[0]
                v_dur = float(v.duration * v.time_base) if v.duration else 0.0
            d = v_dur or c_dur
            if d > 0:
                return d
    except Exception:
        pass
    return get_duration(str(p))


def concat_output_files(
    files: list[Path],
    output: Path,
    timeout: float = 300,
    faststart: bool = False,
    durations: list[float] | None = None,
    timings: dict | None = None,
    audio_cfg: dict | None = None,
    output_fps: float | None = None,
) -> bool:
    from src.hardware.render_cache import valid_video
    if timings is not None:
        timings.clear()
    report = timings if timings is not None else {}
    report.update(status="failed", failure_stage="inputs")
    if not files:
        return False
    FFmpegProcessRegistry.require_cleanups()
    concat_list = output.with_name(f".concat_{output.stem}.txt")
    temporary = output.with_name(output.stem + ".tmp.mp4")
    stderr = ""
    retain_inputs = False
    started = time.monotonic()
    try:
        report["failure_stage"] = "probe"
        probe_started = time.monotonic()
        if durations is None:
            from concurrent.futures import ThreadPoolExecutor

            max_w = min(16, max(1, len(files)))
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                durations = list(pool.map(_probe_batch_duration, files))

        report["probe_s"] = round(time.monotonic() - probe_started, 6)

        if len(durations) != len(files) or any(duration is None or duration <= 0 for duration in durations):
            return False
        from itertools import accumulate
        checkpoints = list(accumulate(durations))[:-1]

        if len(files) == 1 and faststart:
            cmd = ["-copyts", "-i", str(files[0]), "-map", "0", "-c", "copy", "-movflags", "+faststart", str(temporary)]
        else:
            concat_list.write_text("\n".join(
                f"file '{_ffconcat_path(f)}'\nduration {duration:.9f}"
                for f, duration in zip(files, durations)
            ) + "\n", encoding="utf-8")
            audio = audio_cfg if audio_cfg is not None else _safe_load_config(None).get("output", {}).get("audio", {})
            cmd = [
                "-f", "concat", "-safe", "0", "-i", str(concat_list),
                "-c:v", "copy", "-c:a", str(audio.get("codec", "aac")),
                "-b:a", audio.get("bitrate", "96k"),
                "-af", "aresample=48000:async=1:min_hard_comp=0:first_pts=0,"
                f"atrim=duration={sum(durations):.9f}",
            ]
            if faststart:
                reserve = (65536 + 32 * round(sum(durations) * (output_fps + 48000 / 1024)) if output_fps else 0)
                cmd.extend(["-moov_size", str(reserve)] if 0 < reserve < 2**31 else ["-movflags", "+faststart"])
            cmd.append(str(temporary))

        def _execute_and_validate(run_cmd: list[str]) -> tuple[bool, str, dict]:
            report["failure_stage"] = "ffmpeg"
            ffmpeg_started = time.monotonic()
            try:
                result = run_ffmpeg(run_cmd, timeout=timeout)
            finally:
                report["ffmpeg_s"] = round(report.get("ffmpeg_s", 0.0) + (time.monotonic() - ffmpeg_started), 6)
            err_text = result.stderr_text
            report.update(ffmpeg_returncode=result.returncode, ffmpeg_timed_out=result.timed_out)
            if result.returncode != 0 or result.timed_out:
                logger.error("final concat FFmpeg failed (%s): %s", result.returncode, err_text[-4096:])
                return False, err_text, {}
            report["failure_stage"] = "validation"
            validation_started = time.monotonic()
            val: dict = {}
            try:
                ok_val = valid_video(temporary, sum(durations), checkpoints=checkpoints, require_audio=True,
                                     diagnostics=val)
            finally:
                report["validation_s"] = round(report.get("validation_s", 0.0) + (time.monotonic() - validation_started), 6)
                report["checkpoints"] = len(checkpoints)
                report["validation"] = val
            if not ok_val:
                if val:
                    report["failure_stage"] = f"validation_{val['stage']}"
                return False, err_text, val
            return True, err_text, val

        ok_attempt, stderr, _ = _execute_and_validate(cmd)
        if not ok_attempt and "-moov_size" in cmd and "reserved_moov_size is too small" in stderr:
            logger.warning("MP4 index exceeded reserved space; relocating index with faststart")
            temporary.unlink(missing_ok=True)
            pos = cmd.index("-moov_size")
            cmd[pos:pos + 2] = ["-movflags", "+faststart"]
            ok_attempt, stderr, _ = _execute_and_validate(cmd)
        if not ok_attempt:
            return False
        report["failure_stage"] = "promote"
        promote_started = time.monotonic()
        temporary.replace(output)
        report["promote_s"] = round(time.monotonic() - promote_started, 6)
        report.update(status="completed", failure_stage=None)
        return True
    except MediaTerminationUnconfirmed as exc:
        retain_inputs = True
        report.update(status="termination_unconfirmed", error=f"{type(exc).__name__}: {exc}",
                      retained_temporary=str(temporary))
        if len(files) == 1 and faststart:
            report["retained_input"] = str(files[0])
        else:
            report["retained_concat_list"] = str(concat_list)
        logger.error("Concat cleanup unconfirmed; preserving inputs and temporary output: %s", temporary)
        raise
    except (KeyboardInterrupt, SystemExit):
        report["status"] = "cancelled"
        raise
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["total_s"] = round(time.monotonic() - started, 6)
        if report["failure_stage"] == "probe" and "probe_s" not in report:
            report["probe_s"] = round(time.monotonic() - probe_started, 6)
        if not retain_inputs and report["status"] != "completed":
            _preserve_concat_failure(output, temporary, concat_list, report, stderr)
        if not retain_inputs:
            concat_list.unlink(missing_ok=True)
            temporary.unlink(missing_ok=True)

def _build_enc_args(encoder, out_cfg):
    if encoder in ("cpu", "software"):
        return [
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "26",
            "-g", str(out_cfg.get("gop", 60)),
            "-pix_fmt", "yuv420p",
        ]
    elif encoder == "qsv":
        qsv = out_cfg.get("qsv", {})
        if qsv.get("maxrate") or qsv.get("bufsize"):
            raise ValueError("QSV ICQ uses global_quality; remove maxrate/bufsize to avoid CQP fallback")
        gop = str(qsv.get("gop", out_cfg.get("gop", 60)))
        args = [
            "-c:v", qsv.get("codec", "hevc_qsv"),
            "-preset", qsv.get("preset", "fast"),
            "-global_quality", str(qsv.get("global_quality", 28)),
            "-g", gop,
            "-bf", str(qsv.get("bf", 0)),
            "-forced_idr", "1",
            "-pix_fmt", qsv.get("pix_fmt", "nv12"),
            "-bsf:v", "dump_extra",
        ]
        if "look_ahead_depth" in qsv:
            args.extend(["-look_ahead_depth", str(qsv["look_ahead_depth"])])
        return args
    else:
        nv = out_cfg.get("nv", {})
        gop = str(nv.get("gop", out_cfg.get("gop", 60)))
        args = [
            "-c:v", nv.get("codec", "hevc_nvenc"),
            "-preset", nv.get("preset", "p3"),
            "-cq", str(nv.get("cq", 28)),
            "-maxrate", nv.get("maxrate", "4M"),
            "-bufsize", nv.get("bufsize", "8M"),
            "-g", gop,
            "-forced-idr", "1",
            "-strict_gop", "1",
            "-no-scenecut", "1",
            "-pix_fmt", nv.get("pix_fmt", "nv12"),
            "-bsf:v", "dump_extra",
        ]
        if nv.get("bf") is not None or nv.get("b_ref_mode") is None:
            args.extend(["-bf", str(nv.get("bf", 0))])
        if nv.get("tune"):
            args.extend(["-tune", str(nv["tune"])])
        if nv.get("rc_lookahead") is not None:
            args.extend(["-rc-lookahead", str(nv["rc_lookahead"])])
        if nv.get("spatial_aq") is not None:
            args.extend(["-spatial-aq", str(nv["spatial_aq"])])
        if nv.get("temporal_aq") is not None:
            args.extend(["-temporal-aq", str(nv["temporal_aq"])])
        if nv.get("aq_strength") is not None:
            args.extend(["-aq-strength", str(nv["aq_strength"])])
        if nv.get("b_ref_mode") is not None:
            args.extend(["-b_ref_mode", str(nv["b_ref_mode"])])
        return args
