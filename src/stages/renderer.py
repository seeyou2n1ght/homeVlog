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


def _ffconcat_path(path: str | Path) -> str:
    return str(Path(path).resolve()).replace("\\", "/").replace("'", r"'\''")


def build_virtual_concat_plan(
    timeline,
    static_sample_window_s: float = 0.25,
    source_override: str | Path | None = None,
    dynamic_coalesce_gap_s: float = 120.0,
    dynamic_window_max_s: float = 600.0,
) -> VirtualConcatPlan:
    """Build a concat-demuxer EDL for a single source file.

    The EDL is intentionally text-only.  No candidate frames are written to
    disk.  Declared durations make the virtual input PTS match the original
    per-file PTS even though static source windows contain only a few frames.
    """
    files = {str(seg.filepath) for seg in timeline}
    if len(files) != 1:
        raise ValueError("virtual concat rendering requires exactly one source file")
    source = str(source_override) if source_override is not None else next(iter(files))
    escaped = _ffconcat_path(source)
    sample_window = max(0.08, float(static_sample_window_s))
    lines = ["ffconcat version 1.0"]
    entries = 0
    static_entries = 0

    def add_entry(start: float, end: float, duration: float) -> None:
        nonlocal entries
        start = max(0.0, start)
        end = max(start + 0.04, end)
        lines.extend([
            f"file '{escaped}'",
            f"inpoint {start:.6f}",
            f"outpoint {end:.6f}",
            f"duration {max(0.04, duration):.6f}",
        ])
        entries += 1

    # Reopening a remote camera file for every small motion island is slower
    # than decoding a short static gap.  Merge nearby motion ranges into a
    # bounded full-frame window; uncovered static spans need one visual sample
    # because their final display duration is at most two seconds.
    dynamic_ranges = [
        [float(seg.start_in_file), float(seg.end_in_file)]
        for seg in timeline
        if seg.state in ACTIVE_STATES
    ]

    windows: list[list[float]] = []
    gap_limit = max(0.0, float(dynamic_coalesce_gap_s))
    window_limit = max(1.0, float(dynamic_window_max_s))
    for start, end in dynamic_ranges:
        if (
            windows
            and start - windows[-1][1] <= gap_limit
            and end - windows[-1][0] <= window_limit
        ):
            windows[-1][1] = end
        else:
            windows.append([start, end])

    coverage_start = float(timeline[0].start_in_file)
    coverage_end = float(timeline[-1].end_in_file)
    cursor = coverage_start

    def add_static(start: float, end: float) -> None:
        nonlocal static_entries
        duration = end - start
        if duration <= 0.001:
            return
        # Seek around the midpoint so the decoder has a keyframe on either
        # side of the requested interval.  The declared duration retains the
        # whole static wall-clock interval; only this small source window is
        # actually decoded.  Starting exactly at a segment boundary can land
        # after the first packet's DTS and make concatdec_select discard it.
        midpoint = start + duration * 0.5
        # Camera GOPs can exceed four seconds.  A ten-second representative
        # window guarantees an in-range decoded frame after hardware seek;
        # shorter windows intermittently produced empty static branches.
        half_window = min(duration * 0.5, max(5.0, sample_window * 0.5))
        source_start = max(start, midpoint - half_window)
        source_end = min(end, midpoint + half_window)
        add_entry(source_start, max(source_start + 0.04, source_end), duration)
        static_entries += 1

    for start, end in windows:
        add_static(cursor, start)
        add_entry(start, end, end - start)
        cursor = end
    add_static(cursor, coverage_end)

    return VirtualConcatPlan("\n".join(lines) + "\n", entries, static_entries)


def build_compact_virtual_concat_plan(
    timeline,
    static_sample_window_s: float = 10.0,
    source_override: str | Path | None = None,
    dynamic_coalesce_gap_s: float = 120.0,
    dynamic_window_max_s: float = 600.0,
) -> VirtualConcatPlan:
    """Build a compact mixed-file EDL and its virtual-to-source timeline map.

    Unlike ``build_virtual_concat_plan``, static gaps do not create artificial
    timestamp jumps.  The demuxer timeline contains only decoded media; the
    paired source timeline remains the authority for display duration, audio
    trims and wall-clock mapping.
    """
    from copy import deepcopy
    from src.stages.timeline import TimelineSegment

    files = {str(seg.filepath) for seg in timeline}
    if len(files) != 1:
        raise ValueError("compact virtual rendering requires exactly one source file")
    source = str(source_override) if source_override is not None else next(iter(files))
    escaped = _ffconcat_path(source)
    lines = ["ffconcat version 1.0"]
    mapped: list[TimelineSegment] = []
    source_segments: list[TimelineSegment] = []
    entries = 0
    static_entries = 0
    virtual_cursor = 0.0

    dynamic_ranges = [
        [float(seg.start_in_file), float(seg.end_in_file)]
        for seg in timeline
        if seg.state in ACTIVE_STATES
    ]

    windows: list[list[float]] = []
    gap_limit = max(0.0, float(dynamic_coalesce_gap_s))
    window_limit = max(1.0, float(dynamic_window_max_s))
    for start, end in dynamic_ranges:
        if windows and start - windows[-1][1] <= gap_limit and end - windows[-1][0] <= window_limit:
            windows[-1][1] = end
        else:
            windows.append([start, end])

    def add_descriptor(start: float, end: float) -> None:
        nonlocal entries
        duration = max(0.04, end - start)
        lines.extend([
            f"file '{escaped}'",
            f"inpoint {start:.6f}",
            f"outpoint {end:.6f}",
            f"duration {duration:.6f}",
        ])
        entries += 1

    # Some camera MP4s keep the first repeated-file entry on the source PTS
    # axis when its inpoint is far from zero.  A tiny zero-origin anchor makes
    # all following concat offsets deterministic; no output segment consumes
    # the anchor itself.
    anchor_duration = 10.0
    add_descriptor(0.0, anchor_duration)
    virtual_cursor = anchor_duration

    def intersecting(start: float, end: float):
        for seg in timeline:
            a = max(start, float(seg.start_in_file))
            b = min(end, float(seg.end_in_file))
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
            mapped.append(TimelineSegment(
                filepath=seg.filepath,
                input_index=seg.input_index,
                start_in_file=virtual_cursor + (a - start),
                end_in_file=virtual_cursor + (b - start),
                state=seg.state,
                duration=b - a,
                max_energy=seg.max_energy,
                avg_confidence=seg.avg_confidence,
            ))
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
        sample_start = max(start, midpoint - half)
        sample_end = min(end, midpoint + half)
        sample_duration = max(0.04, sample_end - sample_start)
        add_descriptor(sample_start, sample_end)
        static_entries += 1
        # Normalization merges adjacent equal states, so an uncovered gap is
        # normally one static segment.  Split the sample proportionally if a
        # historical row still contains multiple adjacent static fragments.
        total_source = sum(b - a for _, a, b in covered)
        local_cursor = virtual_cursor
        for seg, a, b in covered:
            share = sample_duration * ((b - a) / total_source)
            src = deepcopy(seg)
            src.start_in_file, src.end_in_file, src.duration = a, b, b - a
            source_segments.append(src)
            mapped.append(TimelineSegment(
                filepath=seg.filepath,
                input_index=seg.input_index,
                start_in_file=local_cursor,
                end_in_file=local_cursor + share,
                state=seg.state,
                duration=share,
                max_energy=seg.max_energy,
                avg_confidence=seg.avg_confidence,
            ))
            local_cursor += share
        virtual_cursor += sample_duration

    coverage_start = float(timeline[0].start_in_file)
    coverage_end = float(timeline[-1].end_in_file)
    cursor = coverage_start
    for start, end in windows:
        add_static_gap(cursor, start)
        add_full_window(start, end)
        cursor = end
    add_static_gap(cursor, coverage_end)

    return VirtualConcatPlan(
        "\n".join(lines) + "\n", entries, static_entries,
        tuple(mapped), tuple(source_segments),
        virtual_cursor,
        max(0.0, coverage_end - coverage_start),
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
        mapped = tuple(
            TimelineSegment(
                filepath=seg.filepath,
                input_index=0,
                start_in_file=float(seg.start_in_file),
                end_in_file=float(seg.end_in_file),
                state=seg.state,
                duration=float(seg.end_in_file) - float(seg.start_in_file),
                max_energy=seg.max_energy,
                avg_confidence=seg.avg_confidence,
            )
            for seg in timeline
        )
        source_segments = tuple(deepcopy(seg) for seg in timeline)
        return NightSparsePlan(
            edl_text=None,
            has_dense=False,
            sparse_input_index=0,
            sparse_segments=sparse_count,
            sparse_source_duration=sparse_dur,
            total_source_duration=total_dur,
            mapped_timeline=mapped,
            source_timeline=source_segments,
        )

    source = str(source_override) if source_override is not None else next(iter(files))
    escaped = _ffconcat_path(source)
    gap_limit = max(0.0, float(dynamic_coalesce_gap_s))
    window_limit = max(1.0, float(dynamic_window_max_s))

    # Coalesce contiguous dense segments into compact windows without crossing sparse spans.
    windows: list[list[float]] = []
    seg_window_idx: dict[int, int] = {}
    last_was_dense = False
    for idx_seg, (seg, is_sparse) in enumerate(zip(timeline, is_sparse_flags)):
        if is_sparse:
            last_was_dense = False
            continue
        s = max(0.0, float(seg.start_in_file))
        e = max(s, float(seg.end_in_file))
        if (
            last_was_dense
            and windows
            and s - windows[-1][1] <= gap_limit
            and max(e, windows[-1][1]) - windows[-1][0] <= window_limit
        ):
            windows[-1][1] = max(windows[-1][1], e)
        else:
            windows.append([s, e])
        seg_window_idx[idx_seg] = len(windows) - 1
        last_was_dense = True

    lines = ["ffconcat version 1.0"]
    virtual_cursor = 0.0

    def _add_desc(start: float, end: float) -> float:
        duration = max(0.04, end - start)
        end_adj = start + duration
        lines.extend([
            f"file '{escaped}'",
            f"inpoint {start:.6f}",
            f"outpoint {end_adj:.6f}",
            f"duration {duration:.6f}",
        ])
        return duration

    # Keep the deterministic zero-origin anchor when the first dense window is offset from 0.
    if windows and windows[0][0] > 1e-3:
        virtual_cursor += _add_desc(0.0, 10.0)

    window_cursors: list[tuple[float, float]] = []
    for w_start, w_end in windows:
        window_cursors.append((w_start, virtual_cursor))
        virtual_cursor += _add_desc(w_start, w_end)

    mapped_list: list[TimelineSegment] = []
    source_list: list[TimelineSegment] = []
    for idx_seg, (seg, is_sparse) in enumerate(zip(timeline, is_sparse_flags)):
        source_list.append(deepcopy(seg))
        a = max(0.0, float(seg.start_in_file))
        b = max(a, float(seg.end_in_file))
        if is_sparse:
            mapped_list.append(TimelineSegment(
                filepath=seg.filepath,
                input_index=1,
                start_in_file=a,
                end_in_file=b,
                state=seg.state,
                duration=b - a,
                max_energy=seg.max_energy,
                avg_confidence=seg.avg_confidence,
            ))
        else:
            w_start, w_cursor = window_cursors[seg_window_idx[idx_seg]]
            mapped_list.append(TimelineSegment(
                filepath=seg.filepath,
                input_index=0,
                start_in_file=w_cursor + (a - w_start),
                end_in_file=w_cursor + (b - w_start),
                state=seg.state,
                duration=b - a,
                max_energy=seg.max_energy,
                avg_confidence=seg.avg_confidence,
            ))

    return NightSparsePlan(
        edl_text="\n".join(lines) + "\n",
        has_dense=True,
        sparse_input_index=1,
        sparse_segments=sparse_count,
        sparse_source_duration=sparse_dur,
        total_source_duration=total_dur,
        mapped_timeline=tuple(mapped_list),
        source_timeline=tuple(source_list),
    )


def _build_night_sparse_input_args(
    encoder: str,
    has_dense: bool,
    descriptor_path: Path | None,
    video_source: str,
    has_audio: bool,
    cpu_decode_threads: int = 0,
) -> list[str]:
    """Assemble FFmpeg per-input arguments for night-sparse batch rendering."""
    args: list[str] = []
    if has_dense and descriptor_path is not None:
        args += ["-fflags", "+genpts", "-segment_time_metadata", "1", "-f", "concat", "-safe", "0"]
        if encoder == "nv":
            args += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        elif encoder == "qsv":
            args += ["-hwaccel", "qsv", "-hwaccel_output_format", "qsv"]
        elif encoder == "cpu_nvenc" and cpu_decode_threads > 0:
            args += ["-threads", str(cpu_decode_threads)]
        args += ["-i", str(descriptor_path)]

    args += ["-fflags", "+genpts", "-discard", "nokey"]
    if encoder == "nv":
        args += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    elif encoder == "qsv":
        args += ["-hwaccel", "qsv", "-hwaccel_output_format", "qsv"]
    elif encoder == "cpu_nvenc" and cpu_decode_threads > 0:
        args += ["-threads", str(cpu_decode_threads)]
    args += ["-i", video_source]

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


def build_batch_render(batch_segs, bi, enc_for_batch, fps, width, height, seg_cfg, out_cfg, audio_cfg, date, cam_index, rows, *, config=None, inspect_only=False, cache_observer=None, cpu_decode=False, inspect_fallback=False):
    from copy import deepcopy
    from src.core.config import load_config
    cfg = config
    if cfg is None:
        try:
            cfg = load_config()
        except Exception:
            cfg = {}
    render_cfg = cfg.get("render", {})
    if enc_for_batch == "nv" and cpu_decode:
        enc_for_batch = "cpu_nvenc"

    batch_copy = deepcopy(batch_segs)
    # A few historical DB rows contain a tiny leading interval overlapping the
    # following full static interval.  Rendering those twice shifts the EDL
    # PTS and causes duration validation failures; clipping is lossless for the
    # covered source axis and keeps the final frame closed.
    batch_copy = _normalize_file_timeline(batch_copy)
    files = list(dict.fromkeys(s.filepath for s in batch_copy))
    _reindex_timeline(batch_copy, files)

    if enc_for_batch == "nv":
        scale_mode = "cuda_passthrough"
    elif enc_for_batch == "qsv":
        scale_mode = "qsv"
    else:
        scale_mode = "cpu"

    has_dynamic = any(s.state in ACTIVE_STATES for s in batch_copy)
    all_dynamic = bool(batch_copy) and all(s.state in ACTIVE_STATES for s in batch_copy)

    # Mixed EDL stays behind its own rollout switch.  The continuous sparse
    # filter remains the conservative fallback when a platform cannot preserve
    # concat-demuxer timestamps accurately.
    # A sub-frame active tail may contain no frame on the virtual input clock.
    # The continuous graph extends the trim by one tick on its padded input.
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
    virtual_mixed = virtual_enabled and has_dynamic
    prebuilt_plan = None
    if virtual_mixed:
        prebuilt_plan = build_compact_virtual_concat_plan(
            batch_copy,
            static_sample_window_s=render_cfg.get("static_sample_window_s", 10.0),
            dynamic_coalesce_gap_s=render_cfg.get("dynamic_coalesce_gap_s", 20.0),
            dynamic_window_max_s=render_cfg.get("dynamic_window_max_s", 600.0),
        )
        # 排除仅用于在 EDL 首部保持绝对时间轴对齐的 10.0s anchor 开销，真实评估有效解码覆盖率
        anchor_overhead = 10.0
        effective_decoded = max(0.0, prebuilt_plan.decoded_duration - anchor_overhead)
        decode_ratio = effective_decoded / max(0.001, prebuilt_plan.source_duration)
        max_ratio = float(render_cfg.get("virtual_concat_max_decode_ratio", 0.80))
        if decode_ratio > max_ratio:
            logger.info(
                "virtual concat batch %d skipped: decode coverage %.1f%% exceeds %.1f%%",
                bi, decode_ratio * 100.0, max_ratio * 100.0,
            )
            virtual_enabled = False
            virtual_mixed = False
            prebuilt_plan = None
    if virtual_mixed:
        if enc_for_batch == "nv":
            scale_mode = "cuda_passthrough"
        elif enc_for_batch == "qsv":
            scale_mode = "qsv"
        else:
            scale_mode = "cpu"
    descriptor_path = None
    staged_source = None
    input_args = None
    plan = None
    night_sparse_plan = None
    prepare_input = None
    if virtual_enabled:
        plan_builder = build_compact_virtual_concat_plan if has_dynamic else build_virtual_concat_plan
        plan = prebuilt_plan or plan_builder(
            batch_copy,
            static_sample_window_s=render_cfg.get("static_sample_window_s", 0.25),
            dynamic_coalesce_gap_s=render_cfg.get("dynamic_coalesce_gap_s", 20.0),
            dynamic_window_max_s=render_cfg.get("dynamic_window_max_s", 600.0),
        )
        descriptor_path = TEMP_DIR / "runtime" / f"_edl_batch{bi}_{date}_cam{cam_index}.ffconcat"

        def _prepare_virtual_input():
            nonlocal staged_source
            descriptor_path.parent.mkdir(parents=True, exist_ok=True)
            if render_cfg.get("local_staging_enabled", True):
                staged_source = _stage_source_for_render(files[0], pin=True)
            execution_plan = plan_builder(
                batch_copy,
                static_sample_window_s=render_cfg.get("static_sample_window_s", 0.25),
                source_override=staged_source,
                dynamic_coalesce_gap_s=render_cfg.get("dynamic_coalesce_gap_s", 20.0),
                dynamic_window_max_s=render_cfg.get("dynamic_window_max_s", 600.0),
            )
            descriptor_path.write_text(execution_plan.text, encoding="utf-8")
            if any(r.get("has_audio") for r in rows if r.get("filepath") in files):
                audio_src = str(staged_source) if staged_source is not None else files[0]
                if len(input_args) >= 2 and input_args[-2] == "-i":
                    input_args[-1] = audio_src
            return True

        prepare_input = _prepare_virtual_input
        input_args = [
            "-fflags", "+genpts",
            "-segment_time_metadata", "1",
            "-f", "concat", "-safe", "0",
        ]
        if enc_for_batch == "nv":
            input_args += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        elif enc_for_batch == "qsv":
            input_args += ["-hwaccel", "qsv", "-hwaccel_output_format", "qsv"]
        elif enc_for_batch == "cpu_nvenc":
            cpu_nvenc_threads = int(render_cfg.get("cpu_nvenc_decode_threads", 6))
            if cpu_nvenc_threads > 0:
                input_args += ["-threads", str(cpu_nvenc_threads)]
        input_args += ["-i", str(descriptor_path)]
        if any(r.get("has_audio") for r in rows if r.get("filepath") in files):
            # Keep audio on the original continuous timeline. Repeated concat
            # inpoints can drop AAC priming packets and shorten short motion
            # islands even when video packet metadata is exact.
            input_args += ["-i", files[0]]
    elif (
        not needs_dense_tail and bool(render_cfg.get("night_sparse_enabled", True))
        and render_cfg.get("static_mode") != "continuous"
        and len(files) == 1
    ):
        night_min_dur = float(render_cfg.get("night_sparse_min_duration_s", 16.0))
        night_sparse_plan = build_night_sparse_plan(
            batch_copy,
            min_night_duration_s=night_min_dur,
            dynamic_coalesce_gap_s=float(render_cfg.get("dynamic_coalesce_gap_s", 20.0)),
            dynamic_window_max_s=float(render_cfg.get("dynamic_window_max_s", 600.0)),
        )
        if night_sparse_plan is not None:
            has_file_audio = any(r.get("has_audio") for r in rows if r.get("filepath") in files)
            cpu_nvenc_threads = int(render_cfg.get("cpu_nvenc_decode_threads", 6)) if enc_for_batch == "cpu_nvenc" else 0
            if night_sparse_plan.has_dense:
                descriptor_path = TEMP_DIR / "runtime" / f"_edl_dense_batch{bi}_{date}_cam{cam_index}.ffconcat"

            def _prepare_night_sparse_input():
                nonlocal staged_source
                if render_cfg.get("local_staging_enabled", True):
                    staged_source = _stage_source_for_render(files[0], pin=True)
                video_src = str(staged_source) if staged_source is not None else files[0]
                if night_sparse_plan.has_dense and descriptor_path is not None:
                    descriptor_path.parent.mkdir(parents=True, exist_ok=True)
                    execution_plan = build_night_sparse_plan(
                        batch_copy,
                        min_night_duration_s=night_min_dur,
                        source_override=video_src,
                        dynamic_coalesce_gap_s=float(render_cfg.get("dynamic_coalesce_gap_s", 20.0)),
                        dynamic_window_max_s=float(render_cfg.get("dynamic_window_max_s", 600.0)),
                    )
                    descriptor_path.write_text(execution_plan.edl_text or "", encoding="utf-8")
                input_args[:] = _build_night_sparse_input_args(
                    enc_for_batch, night_sparse_plan.has_dense, descriptor_path,
                    video_src, has_file_audio, cpu_decode_threads=cpu_nvenc_threads,
                )
                return True

            prepare_input = _prepare_night_sparse_input
            input_args = _build_night_sparse_input_args(
                enc_for_batch, night_sparse_plan.has_dense, descriptor_path,
                files[0], has_file_audio, cpu_decode_threads=cpu_nvenc_threads,
            )

    if not virtual_enabled and night_sparse_plan is None and render_cfg.get("local_staging_enabled", True) and len(files) == 1:
        is_all_dynamic_direct = bool(
            batch_copy and all(s.state in (SegmentState.DYNAMIC, SegmentState.DYNAMIC_AUDIO, "DYNAMIC", "DYNAMIC_AUDIO") for s in batch_copy)
        )

        def _prepare_direct_input():
            nonlocal staged_source
            if is_all_dynamic_direct:
                staged_source = get_staged_source(files[0], pin=True)
            else:
                staged_source = _stage_source_for_render(files[0], pin=True)
            return True

        prepare_input = _prepare_direct_input

    if night_sparse_plan is not None:
        filter_timeline = list(night_sparse_plan.mapped_timeline)
        source_timeline = list(night_sparse_plan.source_timeline)
        sparse_inputs = {night_sparse_plan.sparse_input_index}
        has_file_audio = any(r.get("has_audio") for r in rows if r.get("filepath") in files)
        audio_input_idx_override = (2 if night_sparse_plan.has_dense else 1) if has_file_audio else None
    else:
        filter_timeline = list(plan.mapped_timeline) if plan and plan.mapped_timeline else batch_copy
        source_timeline = list(plan.source_timeline) if plan and plan.source_timeline else batch_copy
        sparse_inputs = None
        audio_input_idx_override = None

    audio_plans = []
    fc = build_concat_filter(
        filter_timeline,
        config=cfg,
        rows=rows,
        output_fps=fps, output_width=width, output_height=height,
        static_keyframe_interval=seg_cfg.get("static_keyframe_interval", 30.0),
        keyframe_display_duration=seg_cfg.get("keyframe_display_duration", 0.5),
        min_static_display_duration=seg_cfg.get("min_static_display_duration", 1.5),
        max_static_display_duration=seg_cfg.get("max_static_display_duration", 2.0),
        gap_tolerance=seg_cfg.get("gap_tolerance", 0.5),
        scale_mode=scale_mode,
        speed_ramping=render_cfg.get("speed_ramping_enabled", seg_cfg.get("speed_ramping_enabled", True)),
        ramp_duration_s=render_cfg.get("ramp_duration_s", seg_cfg.get("ramp_duration_s", 1.0)),
        audio_fade_duration_s=render_cfg.get("audio_fade_duration_s", seg_cfg.get("audio_fade_duration_s", 0.15)),
        timecode_osd=render_cfg.get("timecode_osd_enabled", False),
        base_date=date,
        preselected_static=virtual_enabled,
        concat_demuxer=virtual_enabled,
        simple_dynamic=(not virtual_enabled and len(batch_copy) == 1 and
                        batch_copy[0].state in ("DYNAMIC", "DYNAMIC_AUDIO")),
        sparse_mixed=(not virtual_enabled and render_cfg.get("static_mode") != "continuous" and bool(render_cfg.get("mixed_sparse_enabled", True))),
        static_sample_window_s=render_cfg.get("static_sample_window_s", 0.25),
        audio_input_offset=1 if virtual_enabled and any(r.get("has_audio") for r in rows if r.get("filepath") in files) else 0,
        audio_input_index_override=audio_input_idx_override,
        sparse_inputs=sparse_inputs,
        source_timeline=source_timeline,
        audio_groups_out=audio_plans if enc_for_batch in ("nv", "cpu_nvenc") and night_sparse_plan is None and int(audio_cfg.get("channels", 1)) == 1 else None,
    )

    batch_path = TEMP_DIR / f"_batch{bi}_{date}_cam{cam_index}.mp4"

    # 识别批次内纯静态文件（没有任何动态段），在解复用阶段跳过所有非关键帧解码
    files_with_dynamic = {s.filepath for s in batch_copy if s.state in ACTIVE_STATES}
    pure_static_files = {f for f in files if f not in files_with_dynamic}
    expected_duration = sum(d for d, _ in compute_display_plans(
        batch_copy,
        **display_plan_options(cfg, segment_config=seg_cfg, output_config=out_cfg),
    ))
    # Match decoder skipping to the same long-static predicate used by the filter graph.
    interval = seg_cfg.get("static_keyframe_interval", 30.0)
    pure_static_files = {f for f in pure_static_files if all(
        s.end_in_file - s.start_in_file >= 2 * interval for s in batch_copy if s.filepath == f)}
    if virtual_enabled:
        pure_static_files = set()
        logger.info(
            "virtual concat batch %d: %d EDL ranges (%d static samples), one decoder context",
            bi, plan.entries, plan.static_entries,
        )
    elif night_sparse_plan is not None:
        pure_static_files = set()
        logger.info(
            "night-sparse batch %d (%s): %d sparse >=%.0fs spans (%.1fs/%.1fs), mode=%s",
            bi, enc_for_batch, night_sparse_plan.sparse_segments,
            float(render_cfg.get("night_sparse_min_duration_s", 16.0)),
            night_sparse_plan.sparse_source_duration,
            night_sparse_plan.total_source_duration,
            "dual-edl" if night_sparse_plan.has_dense else "sparse-only",
        )
    if render_cfg.get("static_mode") == "continuous":
        pure_static_files = set()
    fingerprint_salt = (
        plan.text if plan
        else (night_sparse_plan.edl_text or "night-sparse-only-v1" if night_sparse_plan is not None else "")
    )

    analysis_rows = [r for r in rows if r.get("filepath") in files and r.get("processing_fingerprint")]

    def run_fallback(probe_only, observer):
        fallback_scale = "cuda_passthrough" if enc_for_batch == "nv" else ("qsv" if enc_for_batch == "qsv" else "cpu")
        fallback_fc = build_concat_filter(
            batch_copy,
            config=cfg,
            rows=rows,
            output_fps=fps, output_width=width, output_height=height,
            static_keyframe_interval=seg_cfg.get("static_keyframe_interval", 30.0),
            keyframe_display_duration=seg_cfg.get("keyframe_display_duration", 0.5),
            min_static_display_duration=seg_cfg.get("min_static_display_duration", 1.5),
            max_static_display_duration=seg_cfg.get("max_static_display_duration", 2.0),
            gap_tolerance=seg_cfg.get("gap_tolerance", 0.5),
            scale_mode=fallback_scale,
            speed_ramping=render_cfg.get("speed_ramping_enabled", True),
            ramp_duration_s=render_cfg.get("ramp_duration_s", 1.0),
            audio_fade_duration_s=render_cfg.get("audio_fade_duration_s", 0.15),
            timecode_osd=render_cfg.get("timecode_osd_enabled", False),
            base_date=date,
            sparse_mixed=bool(render_cfg.get("mixed_sparse_enabled", True)),
            static_sample_window_s=render_cfg.get("static_sample_window_s", 10.0),
        )
        return _run_batch_render(
            files, fallback_fc, batch_path, enc_for_batch, fps, out_cfg, audio_cfg,
            date, cam_index, config=cfg, batch_idx=bi, pure_static_files=set(),
            expected_duration=expected_duration,
            fingerprint_salt="virtual-fallback-v1",
            inspect_only=probe_only, cache_observer=observer, analysis_rows=analysis_rows,
        )

    def compatible_cached_batch():
        # A resumed heterogeneous batch may be claimed by a different worker.
        # Compare complete alternate graph fingerprints while holding the output lock.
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
            audio_plan=audio_plans[0] if audio_plans else None, alternate_cache=compatible_cached_batch,
            analysis_rows=analysis_rows,
        )
        if inspect_only and inspect_fallback and (virtual_enabled or night_sparse_plan is not None):
            run_fallback(True, cache_observer)
        if result is not None or (not virtual_enabled and night_sparse_plan is None) or FFmpegProcessRegistry.is_interrupted():
            return result

        raise_if_storage_unavailable(files[0])
        primary_path = "virtual concat" if virtual_enabled else "night-sparse"
        logger.warning(
            "%s batch %d failed validation; retrying continuous path",
            primary_path, bi,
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
        if not inspect_only and not retain_inputs:
            if staged_source is not None:
                release_staged_source(staged_source, unlink_if_unpinned=True)


def _prepare_grouped_audio(input_file, plan, pcm_path, script_path):
    """Stream bounded PCM through existing managed FFmpeg and disk admission."""
    from src.stages.timeline import GROUPED_AUDIO_MAX_BYTES

    expected_bytes = plan.samples * 4
    if expected_bytes > GROUPED_AUDIO_MAX_BYTES:
        return False
    # The cap is per live NV worker. Low space preserves the original graph.
    if shutil.disk_usage(pcm_path.parent).free < expected_bytes + GROUPED_AUDIO_MAX_BYTES:
        logger.info("Grouped audio skipped: insufficient temporary disk headroom")
        return False
    # Plan is built only when audio stream is present; no blocking network probe
    deadline = time.monotonic() + 900
    with pcm_path.open("wb") as joined:
        for group_index, (graph, samples) in enumerate(plan.groups):
            if FFmpegProcessRegistry.is_interrupted():
                raise RenderInterrupted("Grouped audio cancelled before next group")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("Grouped audio preparation exceeded total execution budget")
            script_path.write_text(graph, encoding="utf-8")
            written = 0
            def consume(block):
                nonlocal written
                if written + len(block) > samples * 4:
                    raise RuntimeError("Grouped audio exceeded planned sample count")
                joined.write(block)
                written += len(block)
            result = run_ffmpeg([
                "-fflags", "+genpts", "-vn", "-i", str(input_file), "-/filter_complex", str(script_path),
                "-map", "[chunk]", "-c:a", "pcm_f32le", "-ar", str(plan.sample_rate),
                "-ac", "1", "-f", "f32le", "-",
            ], timeout=min(300, remaining), io_timeout=30, stdout_consumer=consume)
            if FFmpegProcessRegistry.is_interrupted():
                raise RenderInterrupted("Grouped audio cancelled during preparation")
            if result.returncode != 0 or result.timed_out or written != samples * 4:
                raise RuntimeError(
                    f"Grouped audio {group_index} failed: code={result.returncode}, "
                    f"timeout={result.timed_out}, bytes={written}/{samples*4}; {result.stderr_text[-2000:]}")
    if pcm_path.stat().st_size != expected_bytes:
        raise RuntimeError("Grouped audio final PCM length differs from display plan")
    return True


def _run_batch_render(input_files, filter_complex, output_path, encoder, fps, out_cfg, audio_cfg, date, cam_index, batch_idx=0, pure_static_files=None, expected_duration=None, input_args=None, fingerprint_salt="", prepare_input=None, config=None, inspect_only=False, cache_observer=None, audio_plan=None, alternate_cache=None, analysis_rows=()) -> str | None:
    """Own the whole batch, including audio preparation and atomic publication."""
    from src.core.process_lock import exclusive_file_lock

    output = Path(output_path)
    pcm = output.with_name(output.stem + ".audio.f32")
    script = output.with_name(output.stem + ".audio.filter.txt")
    identity = hashlib.sha256(os.path.normcase(str(output.resolve())).encode()).hexdigest()
    retain = False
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
            if not inspect_only and (pcm.exists() or script.exists()):
                # A prior unknown audio reader may still own these exact paths.
                FFmpegProcessRegistry.reap_cleanups()
                tmp_key = str(output.with_name(f"{output.stem}.tmp.mp4"))
                if FFmpegProcessRegistry.is_owned(tmp_key):
                    raise RenderTerminationUnconfirmed(f"Batch output already owned or cleanup pending: {tmp_key}")
            return _run_batch_render_owned(
                input_files, filter_complex, output, encoder, fps, out_cfg, audio_cfg,
                date, cam_index, batch_idx=batch_idx, pure_static_files=pure_static_files,
                expected_duration=expected_duration, input_args=input_args,
                fingerprint_salt=fingerprint_salt, prepare_input=prepare_input, config=config,
                inspect_only=inspect_only, cache_observer=cache_observer, audio_plan=audio_plan,
                alternate_cache=alternate_cache, source_stack=stack, analysis_rows=analysis_rows)
        except MediaTerminationUnconfirmed as error:
            retain = True
            if not inspect_only:
                with _batch_lock_guard:
                    _retained_batch_locks[identity] = stack.pop_all()
            if isinstance(error, RenderTerminationUnconfirmed):
                raise
            raise RenderTerminationUnconfirmed(f"Batch audio preparation cleanup unconfirmed: {output}") from error
        finally:
            if not inspect_only and not retain:
                pcm.unlink(missing_ok=True)
                script.unlink(missing_ok=True)


def _run_batch_render_owned(input_files, filter_complex, output_path, encoder, fps, out_cfg, audio_cfg, date, cam_index, batch_idx=0, pure_static_files=None, expected_duration=None, input_args=None, fingerprint_salt="", prepare_input=None, config=None, inspect_only=False, cache_observer=None, audio_plan=None, alternate_cache=None, source_stack=None, analysis_rows=()) -> str | None:
    output_path = Path(output_path)
    tmp_output_path = output_path.with_name(f"{output_path.stem}.tmp.mp4")
    key = str(tmp_output_path)
    FFmpegProcessRegistry.reap_cleanups()
    if FFmpegProcessRegistry.is_owned(key):
        raise RenderTerminationUnconfirmed(f"Batch output already owned or cleanup pending: {key}")
    if FFmpegProcessRegistry.is_interrupted():
        logger.info("batch-render cam%d batch%d cancelled before launch", cam_index, batch_idx)
        return None

    from src.core.config import load_config
    cfg = config
    if cfg is None:
        try:
            cfg = load_config()
        except Exception:
            cfg = {}
    render_cfg = cfg.get("render", {})
    from src.hardware.render_cache import render_fingerprint, reusable, valid_video, save_manifest
    graph_identity = filter_complex + fingerprint_salt + ("|grouped-audio-v1" if audio_plan else "")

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

    audio_prepare_s = 0.0
    audio_prepare_fallback = False
    grouped_audio = False
    pcm_path = output_path.with_name(output_path.stem + ".audio.f32")
    if audio_plan is not None and encoder in ("nv", "cpu_nvenc") and input_args is None and len(input_files) == 1 and int(audio_cfg.get("channels", 1)) == 1:
        started = time.monotonic()
        try:
            grouped_audio = _prepare_grouped_audio(
                read_paths[input_files[0]], audio_plan, pcm_path,
                output_path.with_name(output_path.stem + ".audio.filter.txt"))
        except (MediaTerminationUnconfirmed, RenderInterrupted):
            raise
        except Exception:
            logger.exception("batch-render cam%d batch%d grouped audio preparation failed; using original graph after confirmed cleanup", cam_index, batch_idx)
            pcm_path.unlink(missing_ok=True)
            output_path.with_name(output_path.stem + ".audio.filter.txt").unlink(missing_ok=True)
            audio_prepare_fallback = True
        audio_prepare_s = time.monotonic() - started
        if grouped_audio:
            filter_complex = audio_plan.video_filter + ";" + audio_plan.final_filter

    hwaccel_args = []
    if input_args is not None:
        hwaccel_args = list(input_args)
    else:
        for fp in input_files:
            hwaccel_args += ["-fflags", "+genpts"]
        # 对纯静态长文件跳过所有非关键帧解码，-discard nokey 让 QSV/CPU 同步丢弃 P/B 包
            if pure_static_files and str(fp) in pure_static_files:
                hwaccel_args += ["-discard", "nokey", "-skip_frame", "nokey"]
            if encoder == "nv":
                hwaccel_args += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
            elif encoder == "qsv":
                hwaccel_args += ["-hwaccel", "qsv", "-hwaccel_output_format", "qsv"]
            elif encoder == "cpu_nvenc":
                cpu_nvenc_threads = int(render_cfg.get("cpu_nvenc_decode_threads", 6))
                if cpu_nvenc_threads > 0:
                    hwaccel_args += ["-threads", str(cpu_nvenc_threads)]
            hwaccel_args += ["-i", read_paths[fp]]

    if grouped_audio:
        hwaccel_args += ["-f", "f32le", "-ar", str(audio_plan.sample_rate), "-ac", "1", "-i", str(pcm_path)]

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

        io_sem = _CpuVideoLease(1 if input_args is not None else len(input_files) + int(grouped_audio))
    else:
        from src.hardware.scheduler import get_nvenc_semaphore
        io_sem = VideoLease(get_nvenc_semaphore(), 1 if input_args is not None else len(input_files) + int(grouped_audio))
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
                extra={**enc_stats, "size_mb": size_mb, "sem_wait": lease_wait,
                       "audio_prepare_s": round(audio_prepare_s, 3),
                       "audio_prepare_fallback": audio_prepare_fallback,
                       "audio_groups": len(audio_plan.groups) if grouped_audio else 0},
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


_concat_audio_probe_lock = threading.Lock()
_aac_mf_available: bool | None = None


def _probe_aac_mf() -> bool:
    """Return True if Windows MediaFoundation aac_mf encoder works on this host."""
    global _aac_mf_available
    if os.name != "nt":
        return False
    with _concat_audio_probe_lock:
        if _aac_mf_available is not None:
            return _aac_mf_available
        ok = False
        try:
            proc = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=0.05",
                    "-c:a", "aac_mf", "-f", "null", "-",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            )
            ok = proc.returncode == 0
        except Exception:
            ok = False
        _aac_mf_available = ok
        return ok


def _resolve_concat_audio_codec(audio_cfg: dict | None = None) -> str:
    """Resolve the final_concat audio codec from output.audio config."""
    audio = audio_cfg or {}
    fallback = str(audio.get("codec", "aac"))
    configured = str(audio.get("concat_codec", "")).strip()
    if configured == "auto":
        return "aac_mf" if _probe_aac_mf() else fallback
    if configured:
        return configured
    return fallback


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


class StreamingAudioConcatEncoder:
    """Chronologically pre-encode completed batches into one continuous AAC track during render.

    Overlaps single-threaded AAC re-encoding with upstream analysis/render so final_concat can
    purely stream-copy (-c:v copy -c:a copy +faststart). Any mismatch or failure cleans up and
    returns None so concat_output_files transparently falls back to full re-encode.
    """

    def __init__(
        self,
        output_path: Path,
        audio_cfg: dict | None = None,
        *,
        sample_rate: int = 48000,
    ):
        self.output_path = Path(output_path)
        self.audio_cfg = dict(audio_cfg or {})
        self.sample_rate = int(sample_rate)
        self.channels = max(1, int(self.audio_cfg.get("channels", 1)))
        self.codec = _resolve_concat_audio_codec(self.audio_cfg)
        self.bitrate = str(self.audio_cfg.get("bitrate", "96k"))
        self._cond = threading.Condition()
        self._ready: dict[int, Path] = {}
        self._skipped: set[int] = set()
        self._next_idx = 0
        self._closed = False
        self._aborted = False
        self._failed_reason: str | None = None
        self._encoded_items: list[tuple[int, Path, float]] = []
        self._total_dur = 0.0
        self._samples_written = 0
        self._enc_proc: subprocess.Popen | None = None
        self._enc_key: str | None = None
        self._stderr_chunks: list[bytes] = []
        self._stderr_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._cleanup_error: BaseException | None = None

    def start(self) -> None:
        self._worker_thread = threading.Thread(target=self._run, daemon=True)
        self._worker_thread.start()

    def submit(self, batch_idx: int, batch_path: Path) -> None:
        with self._cond:
            if self._aborted or self._closed:
                return
            self._ready[int(batch_idx)] = Path(batch_path)
            self._cond.notify_all()

    def blocked_batch(self) -> int | None:
        """Identify the missing chronological batch after at least four later acceptances."""
        with self._cond:
            if self._closed or self._aborted or self._failed_reason or len(self._ready) < 4:
                return None
            if self._next_idx in self._ready or self._next_idx in self._skipped:
                return None
            return self._next_idx

    def mark_skipped(self, batch_idx: int) -> None:
        with self._cond:
            if self._aborted or self._closed:
                return
            self._skipped.add(int(batch_idx))
            self._cond.notify_all()

    def _start_encoder(self) -> None:
        if self._enc_proc is not None:
            return
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.unlink(missing_ok=True)
        self._enc_key = f"concat_audio_preenc:{self.output_path.name}:{time.monotonic()}"
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "f32le", "-ar", str(self.sample_rate), "-ac", str(self.channels),
            "-i", "pipe:0",
            "-c:a", self.codec, "-b:a", self.bitrate,
            "-vn", "-f", "mp4", str(self.output_path),
        ]
        try:
            proc = FFmpegProcessRegistry.start(
                self._enc_key,
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except MediaStartTerminationUnconfirmed as err:
            self._enc_proc = err.process
            self._enc_key = err.process_key
            raise
        self._enc_proc = proc

        def _drain_stderr():
            assert proc.stderr is not None
            while True:
                try:
                    chunk = proc.stderr.read(4096)
                except (OSError, ValueError):
                    break
                if not chunk:
                    break
                if len(self._stderr_chunks) < 64:
                    self._stderr_chunks.append(chunk)

        self._stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        self._stderr_thread.start()

    def _close_encoder(self, *, graceful: bool) -> bool:
        proc = self._enc_proc
        key = self._enc_key
        stderr_thread = self._stderr_thread
        self._enc_proc = None
        self._enc_key = None
        self._stderr_thread = None
        if proc is None or key is None:
            return False
        ok = False
        try:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if graceful and not self._aborted and not FFmpegProcessRegistry.is_interrupted():
                try:
                    FFmpegProcessRegistry.wait_for_exit(proc, timeout=30.0)
                    ok = proc.returncode == 0
                except subprocess.TimeoutExpired:
                    FFmpegProcessRegistry.terminate(key)
                    FFmpegProcessRegistry.wait_for_exit(proc, timeout=5.0)
                    ok = False
            else:
                FFmpegProcessRegistry.terminate(key)
                FFmpegProcessRegistry.wait_for_exit(proc, timeout=5.0)
            if stderr_thread is not None:
                stderr_thread.join(timeout=5.0)
                if stderr_thread.is_alive():
                    raise RuntimeError("Streaming audio pre-encoder stderr reader termination unconfirmed")
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
            FFmpegProcessRegistry.deregister(key, proc)
        except BaseException as err:
            readers = (stderr_thread,) if stderr_thread is not None else ()
            FFmpegProcessRegistry.defer_cleanup(key, proc, None, readers)
            self._cleanup_error = MediaTerminationUnconfirmed(
                f"Streaming audio pre-encoder cleanup unconfirmed: {key}"
            )
            self._cleanup_error.__cause__ = err
            return False
        return ok

    def _feed_batch(self, batch_idx: int, batch_path: Path) -> None:
        dur = _probe_batch_duration(batch_path)
        if dur is None or dur <= 0:
            raise RuntimeError(f"Invalid batch duration for {batch_path.name}")
        self._start_encoder()
        assert self._enc_proc is not None and self._enc_proc.stdin is not None
        self._total_dur += dur
        target_total_samples = round(self._total_dur * self.sample_rate)
        want_samples = max(0, target_total_samples - self._samples_written)
        bytes_per_sample = self.channels * 4
        want_bytes = want_samples * bytes_per_sample
        written = 0

        def _consume(data: bytes) -> None:
            nonlocal written
            if not data or written >= want_bytes or self._cancel_event.is_set():
                return
            remaining = want_bytes - written
            chunk = data if len(data) <= remaining else data[:remaining]
            self._enc_proc.stdin.write(chunk)
            written += len(chunk)

        if want_samples > 0:
            res = run_ffmpeg(
                [
                    "-vn", "-i", str(batch_path),
                    "-ac", str(self.channels), "-ar", str(self.sample_rate),
                    "-af", (
                        f"aresample={self.sample_rate}:async=1:min_hard_comp=0:first_pts=0,"
                        f"apad,atrim=end_sample={want_samples}"
                    ),
                    "-f", "f32le", "-",
                ],
                timeout=max(60.0, min(dur * 0.5 + 30.0, 600.0)),
                stdout_consumer=_consume,
                cancel_event=self._cancel_event,
            )
            if self._cancel_event.is_set():
                raise RuntimeError("Streaming audio pre-encode cancelled")
            if res.returncode != 0 or res.timed_out:
                raise RuntimeError(f"Batch audio decode failed ({res.returncode}): {res.stderr_text[-200:]}")
            if written < want_bytes:
                pad = want_bytes - written
                zero_chunk = b"\x00" * min(pad, 65536)
                while pad > 0:
                    n = min(pad, len(zero_chunk))
                    self._enc_proc.stdin.write(zero_chunk[:n])
                    pad -= n
        self._samples_written += want_samples
        self._encoded_items.append((batch_idx, batch_path, dur))

    def _run(self) -> None:
        try:
            while True:
                item: tuple[int, Path] | None = None
                with self._cond:
                    while True:
                        if self._aborted or FFmpegProcessRegistry.is_interrupted():
                            return
                        while self._next_idx in self._skipped and self._next_idx not in self._ready:
                            self._next_idx += 1
                        if self._next_idx in self._ready:
                            idx = self._next_idx
                            path = self._ready.pop(idx)
                            self._next_idx += 1
                            item = (idx, path)
                            break
                        if self._closed:
                            return
                        self._cond.wait(timeout=0.5)
                if item is not None:
                    self._feed_batch(item[0], item[1])
        except BaseException as exc:
            if isinstance(exc, MediaTerminationUnconfirmed):
                self._cleanup_error = exc
            self._failed_reason = f"{type(exc).__name__}: {exc}"
            logger.warning("Streaming audio pre-encoder degraded to fallback concat: %s", self._failed_reason)
        finally:
            graceful = (self._failed_reason is None and not self._aborted and self._closed)
            ok = self._close_encoder(graceful=graceful)
            if not ok and self._failed_reason is None and not self._aborted:
                err_txt = b"".join(self._stderr_chunks).decode("utf-8", errors="ignore")[-200:]
                self._failed_reason = f"encoder exited abnormally: {err_txt}"

    def abort(self) -> None:
        with self._cond:
            self._aborted = True
            self._closed = True
            self._cond.notify_all()
        self._cancel_event.set()
        if self._enc_key is not None:
            FFmpegProcessRegistry.terminate(self._enc_key)
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=15.0)
            if self._worker_thread.is_alive():
                FFmpegProcessRegistry.defer_worker(self._worker_thread)
                raise MediaTerminationUnconfirmed("Streaming audio pre-encoder worker termination unconfirmed")
        if self._cleanup_error is not None:
            raise self._cleanup_error
        self.output_path.unlink(missing_ok=True)

    def finish(
        self,
        expected_batches: list[tuple[int, Path]],
        timeout: float = 180.0,
    ) -> tuple[Path, list[float]] | None:
        if len(expected_batches) < 2:
            self.abort()
            return None
        ordered = [(int(bi), Path(p)) for bi, p in expected_batches]
        expected_indices = {bi for bi, _ in ordered}
        max_idx = max(expected_indices)
        with self._cond:
            if self._aborted or self._failed_reason is not None:
                pass
            else:
                encoded_ids = {bi for bi, _, _ in self._encoded_items}
                for bi, p in ordered:
                    if bi not in encoded_ids and bi not in self._ready:
                        self._ready[bi] = p
                for idx in range(self._next_idx, max_idx + 1):
                    if idx not in expected_indices and idx not in self._ready:
                        self._skipped.add(idx)
            self._closed = True
            self._cond.notify_all()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=timeout)
            if self._worker_thread.is_alive():
                logger.warning("Streaming audio pre-encoder timed out after %.1fs; falling back to full concat", timeout)
                self.abort()
                return None
        if self._cleanup_error is not None:
            raise self._cleanup_error
        if self._aborted or self._failed_reason is not None:
            self.output_path.unlink(missing_ok=True)
            return None
        encoded_pairs = [(bi, p) for bi, p, _ in self._encoded_items]
        if encoded_pairs != ordered or not self.output_path.is_file() or self.output_path.stat().st_size <= 0:
            logger.warning(
                "Streaming audio pre-encoder sequence mismatch (%d vs %d); falling back to full concat",
                len(encoded_pairs), len(ordered),
            )
            self.output_path.unlink(missing_ok=True)
            return None
        return self.output_path, [d for _, _, d in self._encoded_items]


def concat_output_files(
    files: list[Path],
    output: Path,
    timeout: float = 300,
    faststart: bool = False,
    durations: list[float] | None = None,
    timings: dict | None = None,
    audio_cfg: dict | None = None,
    preencoded_audio: Path | None = None,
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
    def _concat_path(path):
        return str(Path(path).resolve()).replace(chr(92), "/").replace("'", r"'\''")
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

        def _build_full_concat_cmd() -> list[str]:
            if audio_cfg is not None:
                audio = audio_cfg
            else:
                from src.core.config import load_config
                audio = load_config().get("output", {}).get("audio", {})
            concat_codec = _resolve_concat_audio_codec(audio)
            c = [
                "-f", "concat", "-safe", "0", "-i", str(concat_list),
                "-c:v", "copy", "-c:a", concat_codec,
                "-b:a", audio.get("bitrate", "96k"),
                "-af", "aresample=48000:async=1:min_hard_comp=0:first_pts=0,"
                f"atrim=duration={sum(durations):.9f}",
            ]
            if faststart:
                c.extend(["-movflags", "+faststart"])
            c.append(str(temporary))
            return c

        use_preencoded = (
            len(files) > 1
            and preencoded_audio is not None
            and Path(preencoded_audio).is_file()
            and Path(preencoded_audio).stat().st_size > 0
        )
        if len(files) == 1 and faststart:
            # No seams to repair. Preserve the batch's packet clocks and encoded audio.
            cmd = ["-copyts", "-i", str(files[0]), "-map", "0", "-c", "copy"]
            if faststart:
                cmd.extend(["-movflags", "+faststart"])
            cmd.append(str(temporary))
        else:
            concat_list.write_text("\n".join(
                f"file '{_concat_path(f)}'\nduration {duration:.9f}"
                for f, duration in zip(files, durations)
            ) + "\n", encoding="utf-8")
            if use_preencoded:
                cmd = [
                    "-f", "concat", "-safe", "0", "-i", str(concat_list),
                    "-i", str(preencoded_audio),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "copy",
                ]
                if faststart:
                    # The continuous AAC track is produced at 48 kHz (1024 samples per packet).
                    # Reserve its index alongside the video's to avoid relocating the whole mdat.
                    reserve = (65536 + 32 * round(sum(durations) * (output_fps + 48000 / 1024))
                               if output_fps else 0)
                    if 0 < reserve < 2**31:
                        cmd.extend(["-moov_size", str(reserve)])
                    else:
                        cmd.extend(["-movflags", "+faststart"])
                cmd.append(str(temporary))
            else:
                cmd = _build_full_concat_cmd()

        report["preencoded_audio_used"] = bool(use_preencoded)
        report["preencoded_audio_fallback"] = False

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
        if not ok_attempt and use_preencoded:
            logger.warning(
                "Pre-encoded audio concat failed at %s; retrying full audio re-encode concat",
                report.get("failure_stage"),
            )
            temporary.unlink(missing_ok=True)
            report["preencoded_audio_used"] = False
            report["preencoded_audio_fallback"] = True
            ok_attempt, stderr, _ = _execute_and_validate(_build_full_concat_cmd())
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
