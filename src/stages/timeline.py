import logging
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core.database import VlogDatabase, is_skipped_source
from src.algorithms.segment import (
    ACTIVE_STATES,
    Segment,
    SegmentState,
    merge_cross_file,
    split_segments_at_file_boundaries,
)
from src.core.config import load_config
from src.core.identity import ts_to_unix

logger = logging.getLogger("homevlog")


@dataclass
class TimelineSegment:
    filepath: str
    input_index: int
    start_in_file: float
    end_in_file: float
    state: str
    duration: float
    max_energy: float = 0.0
    avg_confidence: float = 0.0


@dataclass
class SpeedRampInfo:
    has_ramp_in: bool
    has_ramp_out: bool
    ramp_in_src_dur: float
    ramp_out_src_dur: float
    cruise_src_dur: float
    v_fast: float
    target_display_dur: float
    effective_speed: float
    pts_expr: str


def calculate_speed_ramping_curve(
    dur: float,
    v_fast: float,
    has_ramp_in: bool,
    has_ramp_out: bool,
    ramp_duration_s: float = 1.0,
    target_display_dur: float | None = None,
) -> SpeedRampInfo:
    """
    Compute non-linear PTS speed ramping and easing curve parameters with exact display duration conservation.
    
    Mathematical Model:
    - target_disp_dur: Desired duration in the resulting Vlog (default: dur / v_fast).
    - In the display timeline, ramp-in and ramp-out durations are budgeted as d_in and d_out:
      d_ramp = min(ramp_duration_s * 0.5, target_disp_dur * 0.25).
    - In FFmpeg setpts, PTS_out = d(s) where s = T - STARTT.
      Accelerating (ramp-in): d(s) = s * (1.0 - k_in * s) with k_in = (1 - 1/v_c) / (2 * s_in).
      At boundary s = s_in, d(s_in) = d_in = s_in * (v_c + 1) / (2 * v_c).
      Hence s_in = d_in * 2 * v_c / (v_c + 1).
    - Source conservation: dur = s_in + s_cruise + s_out = (d_in + d_out) * 2 * v_c / (v_c + 1) + d_c * v_c.
      This forms an exact quadratic equation for cruising speed v_c:
      d_c * v_c^2 + (d_c + 2 * d_ramp - dur) * v_c - dur = 0.
    - Solving for v_c ensures total output duration is 100.00% invariant, eliminating segment dilation.
    """
    v_fast = max(1.0, v_fast)
    if target_display_dur is None:
        target_display_dur = dur / v_fast if v_fast > 0 else dur
    target_disp_dur = max(0.05, min(target_display_dur, dur))

    if not has_ramp_in and not has_ramp_out:
        eff_speed = dur / target_disp_dur if target_disp_dur > 0 else 1.0
        return SpeedRampInfo(
            has_ramp_in=False,
            has_ramp_out=False,
            ramp_in_src_dur=0.0,
            ramp_out_src_dur=0.0,
            cruise_src_dur=dur,
            v_fast=eff_speed,
            target_display_dur=target_disp_dur,
            effective_speed=eff_speed,
            pts_expr=f"(PTS-STARTPTS)/{eff_speed:.4f}",
        )

    # 缓入/缓出在成片展示时间轴上的预算
    max_ramp_disp = min(ramp_duration_s * 0.5, target_disp_dur * 0.25)
    d_in = max_ramp_disp if has_ramp_in else 0.0
    d_out = max_ramp_disp if has_ramp_out else 0.0
    d_ramp = d_in + d_out
    d_c = max(0.0, target_disp_dur - d_ramp)

    if d_c <= 1e-6 or d_ramp <= 1e-6:
        v_c = max(1.0, dur / target_disp_dur)
    else:
        A = d_c
        B = d_c + 2.0 * d_ramp - dur
        C = -dur
        disc = B * B - 4.0 * A * C
        if disc < 0:
            v_c = max(1.0, dur / target_disp_dur)
        else:
            v_c = max(1.0, (-B + math.sqrt(disc)) / (2.0 * A))

    s_in = d_in * 2.0 * v_c / (v_c + 1.0) if d_in > 0 else 0.0
    s_out = d_out * 2.0 * v_c / (v_c + 1.0) if d_out > 0 else 0.0
    s_cruise = max(0.0, dur - s_in - s_out)

    inv_vc = 1.0 / v_c if v_c > 0 else 1.0
    k_in = (1.0 - inv_vc) / (2.0 * s_in) if s_in > 0 else 0.0
    k_out = (1.0 - inv_vc) / (2.0 * s_out) if s_out > 0 else 0.0
    s_mid = s_in + s_cruise
    p_in = d_in
    p_mid = d_in + (s_cruise / v_c if v_c > 0 else 0.0)
    actual_disp_dur = p_mid + d_out
    eff_speed = dur / actual_disp_dur if actual_disp_dur > 0 else 1.0

    if s_in > 0 and s_out > 0:
        pts_expr = (
            f"if(lt(T-STARTT,{s_in:.3f}),(T-STARTT)*(1.0-{k_in:.6f}*(T-STARTT)),"
            f"if(lt(T-STARTT,{s_mid:.3f}),{p_in:.4f}+(T-STARTT-{s_in:.3f})*{inv_vc:.6f},"
            f"{p_mid:.4f}+(T-STARTT-{s_mid:.3f})*({inv_vc:.6f}+{k_out:.6f}*(T-STARTT-{s_mid:.3f}))))/TB"
        )
    elif s_in > 0:
        pts_expr = (
            f"if(lt(T-STARTT,{s_in:.3f}),(T-STARTT)*(1.0-{k_in:.6f}*(T-STARTT)),"
            f"{p_in:.4f}+(T-STARTT-{s_in:.3f})*{inv_vc:.6f})/TB"
        )
    elif s_out > 0:
        pts_expr = (
            f"if(lt(T-STARTT,{s_mid:.3f}),(T-STARTT)*{inv_vc:.6f},"
            f"{p_mid:.4f}+(T-STARTT-{s_mid:.3f})*({inv_vc:.6f}+{k_out:.6f}*(T-STARTT-{s_mid:.3f})))/TB"
        )
    else:
        pts_expr = f"(PTS-STARTPTS)/{v_c:.4f}"

    return SpeedRampInfo(
        has_ramp_in=has_ramp_in,
        has_ramp_out=has_ramp_out,
        ramp_in_src_dur=s_in,
        ramp_out_src_dur=s_out,
        cruise_src_dur=s_cruise,
        v_fast=v_c,
        target_display_dur=actual_disp_dur,
        effective_speed=eff_speed,
        pts_expr=pts_expr,
    )


def _plan_speed_segment(
    dur: float,
    target: float,
    has_in: bool,
    has_out: bool,
    speed_ramping: bool,
    ramp_duration_s: float,
) -> tuple[float, SpeedRampInfo | None]:
    """Helper to calculate display duration and speed ramping curve for non-1x segments."""
    v_fast = dur / target if target > 0 else 1.0
    if speed_ramping and (has_in or has_out):
        info = calculate_speed_ramping_curve(
            dur=dur,
            v_fast=v_fast,
            has_ramp_in=has_in,
            has_ramp_out=has_out,
            ramp_duration_s=ramp_duration_s,
            target_display_dur=target,
        )
        return (info.target_display_dur, info)
    return (target, None)


def _condense_stationary_duration(
    dur: float,
    base_speed: float,
    knee_s: float,
    base_cap_s: float,
    reference_speed: float,
) -> float:
    """Piecewise logarithmic-capped condensation for long stationary stretches."""
    safe_speed = max(1.0, float(base_speed))
    if dur <= knee_s:
        return min(max(0.25, dur / safe_speed), dur)
    linear_tail = knee_s / safe_speed
    scaled_cap = max(linear_tail, base_cap_s * (reference_speed / safe_speed))
    headroom = max(0.0, scaled_cap - linear_tail)
    excess = dur - knee_s
    condensed = linear_tail + headroom * (1.0 - math.exp(-excess / max(1.0, knee_s * 3.0)))
    return min(max(0.25, condensed), dur)


def display_plan_options(
    config: dict,
    *,
    segment_config: dict | None = None,
    output_config: dict | None = None,
) -> dict[str, Any]:
    """Translate runtime settings to the shared display clock's parameters."""
    seg = config.get("segment", {}) if segment_config is None else segment_config
    out = config.get("output", {}) if output_config is None else output_config
    render = config.get("render", {})
    presence = config.get("presence", {})
    micro = config.get("micro_motion", {})
    return {
        "static_keyframe_interval": seg.get("static_keyframe_interval", 30.0),
        "keyframe_display_duration": seg.get("keyframe_display_duration", 0.5),
        "min_static_display_duration": seg.get("min_static_display_duration", 1.5),
        "max_static_display_duration": seg.get("max_static_display_duration", 2.0),
        "speed_ramping": render.get("speed_ramping_enabled", True),
        "ramp_duration_s": float(render.get("ramp_duration_s", 1.0)),
        "presence_speed_factor": float(presence.get("speed_factor", 4.0)),
        "night_stationary_speed_factor": float(presence.get("night_speed_factor", 16.0)),
        "micro_motion_cruise_speed": float(micro.get("cruise_speed", 16.0)),
        "adaptive_stationary_speed": bool(seg.get("adaptive_stationary_speed", False)),
        "output_fps": float(out.get("fps", 20)),
    }


def compute_display_plans(
    timeline: list[TimelineSegment],
    static_keyframe_interval: float = 12.0,
    keyframe_display_duration: float = 0.5,
    min_static_display_duration: float = 1.5,
    max_static_display_duration: float | None = None,
    speed_ramping: bool = True,
    ramp_duration_s: float = 1.0,
    presence_speed_factor: float = 4.0,
    night_stationary_speed_factor: float = 16.0,
    micro_motion_cruise_speed: float = 16.0,
    adaptive_stationary_speed: bool = False,
    output_fps: float = 20.0,
) -> list[tuple[float, SpeedRampInfo | None]]:
    """计算每个 TimelineSegment 的成片展示时长，与 build_concat_filter 严格同源。

    返回 [(display_dur, ramp_info_or_None), ...]：
    - DYNAMIC/DYNAMIC_AUDIO: 1x 常速，展示时长 == 源时长，ramp_info 为 None；
    - PRESENCE: 有人驻留静止陪伴，以 4x (presence_speed_factor) 平滑快进；
    - NIGHT_STATIONARY: 夜间熟睡或长时低能量静止，以 16x (night_stationary_speed_factor) 高倍平滑快进；
    - MICRO_MOTION: 微动巡航；显著动作已在分析阶段拆为独立常速片段；
    - STATIC: 纯静态抽帧压缩，受 min/max 双向边界约束；若相邻动态段且启用变速则返回 ramp_info。
    """
    if not math.isfinite(output_fps) or output_fps <= 0:
        raise ValueError("output_fps must be finite and positive")
    kf_interval = max(static_keyframe_interval, 1.0)
    display_dur = max(keyframe_display_duration, 0.1)
    global_speed_factor = kf_interval / display_dur

    plans: list[tuple[float, SpeedRampInfo | None]] = []
    n = len(timeline)
    for i, seg in enumerate(timeline):
        dur = seg.end_in_file - seg.start_in_file
        # File boundaries must behave identically in individual batches and companions.
        has_in = (i > 0 and timeline[i - 1].filepath == seg.filepath
                  and timeline[i - 1].state in ACTIVE_STATES)
        has_out = (i < n - 1 and timeline[i + 1].filepath == seg.filepath
                   and timeline[i + 1].state in ACTIVE_STATES)
        if seg.state in (SegmentState.DYNAMIC, SegmentState.DYNAMIC_AUDIO):
            plans.append((math.ceil(dur * output_fps - 1e-9) / output_fps, None))
            continue
        elif seg.state == SegmentState.PRESENCE:
            target = (
                _condense_stationary_duration(dur, presence_speed_factor, 30.0, 15.0, 4.0)
                if adaptive_stationary_speed
                else min(max(0.25, dur / max(1.0, presence_speed_factor)), dur)
            )
        elif seg.state == SegmentState.NIGHT_STATIONARY:
            target = (
                _condense_stationary_duration(dur, night_stationary_speed_factor, 60.0, 10.0, 16.0)
                if adaptive_stationary_speed
                else min(max(0.25, dur / max(1.0, night_stationary_speed_factor)), dur)
            )
        elif seg.state == SegmentState.MICRO_MOTION:
            target = (
                _condense_stationary_duration(dur, micro_motion_cruise_speed, 40.0, 8.0, 16.0)
                if adaptive_stationary_speed
                else min(max(0.25, dur / max(1.0, micro_motion_cruise_speed)), dur)
            )
        else:
            target = min(max(dur / global_speed_factor, min_static_display_duration), dur)
            if max_static_display_duration is not None and max_static_display_duration > 0:
                target = min(target, max_static_display_duration)

        # Each concat segment must have the same integer-frame video/audio clock.
        # Round upward to retain the source tail; at most one display frame is added.
        target = math.ceil(target * output_fps - 1e-9) / output_fps
        plans.append(_plan_speed_segment(
            dur=dur,
            target=target,
            has_in=has_in,
            has_out=has_out,
            speed_ramping=speed_ramping and target < dur,
            ramp_duration_s=ramp_duration_s,
        ))
    return plans



def src_offset_at_display(
    d: float,
    src_dur: float,
    disp_dur: float,
    ramp_info: SpeedRampInfo | None = None,
) -> float:
    """将成片展示时间偏移 d 逆映射回源片段时间偏移（支持变速 ramping 曲线）。"""
    if disp_dur <= 0:
        return 0.0
    if ramp_info is None:
        return d * (src_dur / disp_dur)

    v_fast = max(1.0, ramp_info.v_fast)
    inv_v = 1.0 / v_fast
    s_in = ramp_info.ramp_in_src_dur
    s_out = ramp_info.ramp_out_src_dur
    s_mid = s_in + ramp_info.cruise_src_dur
    k_in = (1.0 - inv_v) / (2.0 * s_in) if s_in > 0 else 0.0
    k_out = (1.0 - inv_v) / (2.0 * s_out) if s_out > 0 else 0.0
    p_in = s_in * (1.0 + inv_v) / 2.0 if s_in > 0 else 0.0
    p_mid = p_in + (ramp_info.cruise_src_dur / v_fast if ramp_info.cruise_src_dur > 0 else 0.0)

    if s_in > 0 and d < p_in and k_in > 0:
        # d = s - k_in * s^2  →  求逆（小根）
        disc = max(0.0, 1.0 - 4.0 * k_in * d)
        return (1.0 - math.sqrt(disc)) / (2.0 * k_in)
    if d < p_mid:
        return s_in + (d - p_in) * v_fast
    # ramp-out: d - p_mid = u * inv_v + k_out * u^2
    dp = d - p_mid
    if k_out > 0:
        u = (-inv_v + math.sqrt(inv_v * inv_v + 4.0 * k_out * dp)) / (2.0 * k_out)
    else:
        u = dp * v_fast
    return s_mid + u


def _segment_audio_clock(source_start: float, sample_rate: int, fades: str = "") -> str:
    # A delayed first packet leaves leading silence on the video clock.
    return f"asetpts=PTS-{source_start:.6f}/TB{fades},aresample={sample_rate}:first_pts=0"


def build_retimed_audio(input_label, output_label, source_start, source_duration,
                        display_duration, ramp_info=None, sample_rate=48000):
    """Retain source audio on the shared display clock, with pitch-preserving tempo.

    Ramps use eight linear pieces per source ramp (at most ~2 ms mapping error
    for the default one-second ramp); the cruise is one continuous audio span.
    """
    if min(source_duration, display_duration) <= 0:
        raise ValueError("Audio source and display durations must be positive")
    cuts = [0.0, display_duration]
    if ramp_info is not None:
        inv_v = 1.0 / ramp_info.v_fast
        s_in, s_out = ramp_info.ramp_in_src_dur, ramp_info.ramp_out_src_dur
        p_in = s_in * (1 + inv_v) / 2
        p_mid = p_in + ramp_info.cruise_src_dur * inv_v
        # ponytail: bounded piecewise tempo; continuous DSP only if ramp listening tests require it.
        cuts = sorted(set([0.0, display_duration] +
                          [s_in * (j / 8 - (1-inv_v) * (j/8)**2 / 2) for j in range(1, 9)] +
                          [p_mid + s_out * (inv_v * j/8 + (1-inv_v) * (j/8)**2 / 2) for j in range(9)]))
    parts, outputs = [], []
    for j, (d0, d1) in enumerate(zip(cuts, cuts[1:])):
        if d1 - d0 < 1e-6:
            continue
        s0 = src_offset_at_display(d0, source_duration, display_duration, ramp_info)
        s1 = src_offset_at_display(d1, source_duration, display_duration, ramp_info)
        speed = (s1 - s0) / (d1 - d0)
        label = f"{output_label}_tempo{j}"
        if speed > 16.0:
            # Audible tempo envelope: beyond 16x audio is unintelligible noise/screech.
            # Mute cleanly and bound decode duration while preserving exact display sync.
            src_dur = min(d1 - d0, s1 - s0)
            parts.append(
                f"[{input_label}]atrim=start={source_start+s0:.6f}:end={source_start+s0+src_dur:.6f},"
                f"asetpts=PTS-STARTPTS,volume=0,"
                f"aformat=sample_rates={sample_rate},apad,atrim=end_sample={round((d1-d0)*sample_rate)},"
                f"asetpts=N/SR/TB[{label}]"
            )
        else:
            tempo = []
            # atempo keeps the first input PTS. Scale only the missing lead-in
            # onto the display clock, then pad it at the output sample rate.
            # This keeps tempo processing at the original sample rate.
            start_pts = f"PTS-STARTPTS+(STARTPTS-{source_start+s0:.6f}/TB)/{speed:.9f}"
            # Each atempo stays <= 2 so FFmpeg blends rather than skips samples.
            while speed > 2.0:
                tempo.append("atempo=2")
                speed /= 2.0
            while speed < 0.5:
                tempo.append("atempo=0.5")
                speed /= 0.5
            tempo.append(f"atempo={speed:.9f}")
            parts.append(
                f"[{input_label}]atrim=start={source_start+s0:.6f}:end={source_start+s1:.6f},"
                f"asetpts={start_pts},{','.join(tempo)},aresample={sample_rate}:first_pts=0,"
                f"apad,atrim=end_sample={round((d1-d0)*sample_rate)},"
                f"asetpts=N/SR/TB[{label}]"
            )
        outputs.append(f"[{label}]")
    parts.append(
        f"{''.join(outputs)}concat=n={len(outputs)}:v=0:a=1,apad,"
        f"atrim=end_sample={round(display_duration*sample_rate)},asetpts=N/SR/TB[{output_label}]"
    )
    return ";".join(parts)


def build_timecode_drawtext_filter(
    start_unix: float,
    speed_factor: float = 1.0,
    font_size: int = 24,
    font_color: str = "white",
    font_file: str | None = None,
    x: str = "w-tw-30",
    y: str = "30",
    box: bool = True,
    box_color: str = "black@0.5",
    box_border_w: int = 5,
) -> str:
    """
    Build an FFmpeg drawtext filter string to burn surveillance wall-clock timecode into video.
    """
    base_ts = f"{start_unix:.6f}"
    box_flag = 1 if box else 0
    font_opt = ""
    if font_file:
        escaped_font = str(font_file).replace("\\", "/").replace(":", "\\:")
        font_opt = f"fontfile='{escaped_font}':"

    return (
        f"drawtext={font_opt}text='%{{pts\\:localtime\\:{base_ts}\\:%Y-%m-%d %H\\\\\\:%M\\\\\\:%S}}':"
        f"x={x}:y={y}:fontsize={font_size}:fontcolor={font_color}:"
        f"box={box_flag}:boxcolor={box_color}:boxborderw={box_border_w}"
    )


def _format_srt_timestamp(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    hrs = total_ms // 3600000
    total_ms %= 3600000
    mins = total_ms // 60000
    total_ms %= 60000
    secs = total_ms // 1000
    ms = total_ms % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _format_ass_timestamp(seconds: float) -> str:
    total_cs = int(round(seconds * 100))
    hrs = total_cs // 360000
    total_cs %= 360000
    mins = total_cs // 6000
    total_cs %= 6000
    secs = total_cs // 100
    cs = total_cs % 100
    return f"{hrs:d}:{mins:02d}:{secs:02d}.{cs:02d}"


def generate_timecode_subtitles(
    timeline: list[TimelineSegment],
    rows: list[dict] | None = None,
    base_date: str = "20260901",
    step_s: float = 1.0,
    format_type: str = "srt",
    config: dict | None = None,
) -> str:
    """
    Generate an SRT/ASS subtitle string mapping presentation timestamps
    to real-world surveillance wall-clock timestamps (YYYY-MM-DD HH:MM:SS).
    """
    if not timeline:
        return ""

    import re
    rows_dict = {r["filepath"]: r for r in (rows or [])}
    day_start_unix = ts_to_unix(base_date + "000000")

    # 展示时长计划与渲染滤镜图严格同源，含 speed ramping 非线性映射
    plans = compute_display_plans(timeline, **display_plan_options(load_config() if config is None else config))

    is_ass = format_type.lower() in ("ass", "ssa")
    entries = []
    entry_idx = 1
    cur_out_time = 0.0

    if is_ass:
        entries.extend([
            "[Script Info]",
            "ScriptType: v4.00+",
            "PlayResX: 1920",
            "PlayResY: 1080",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            "Style: Default,Arial,32,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2,1,9,30,30,30,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ])

    for seg, (seg_disp_dur, ramp_info) in zip(timeline, plans):
        row = rows_dict.get(seg.filepath)
        if row and row.get("file_start_time"):
            file_start_unix = ts_to_unix(row["file_start_time"])
        else:
            m = re.search(r"\d{2}_(\d{14})_\d{14}", seg.filepath)
            if m:
                file_start_unix = ts_to_unix(m.group(1))
            else:
                file_start_unix = day_start_unix

        seg_wall_start = file_start_unix + seg.start_in_file
        seg_src_dur = seg.end_in_file - seg.start_in_file

        n_steps = max(1, int(math.ceil(seg_disp_dur / step_s)))
        for k in range(n_steps):
            d0 = k * step_s
            t0 = cur_out_time + d0
            t1 = min(cur_out_time + (k + 1) * step_s, cur_out_time + seg_disp_dur)
            if t1 <= t0:
                continue

            src_offset = src_offset_at_display(d0, seg_src_dur, seg_disp_dur, ramp_info)
            wall_unix = seg_wall_start + src_offset
            wall_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(wall_unix))

            if is_ass:
                t0_str = _format_ass_timestamp(t0)
                t1_str = _format_ass_timestamp(t1)
                entries.append(f"Dialogue: 0,{t0_str},{t1_str},Default,,0,0,0,,{wall_str}")
            else:
                t0_str = _format_srt_timestamp(t0)
                t1_str = _format_srt_timestamp(t1)
                entries.append(f"{entry_idx}\n{t0_str} --> {t1_str}\n{wall_str}\n")
                entry_idx += 1

        cur_out_time += seg_disp_dur

    return "\n".join(entries)


def save_timecode_subtitles(
    timeline: list[TimelineSegment] | str,
    output_path: Path | str,
    rows: list[dict] | None = None,
    base_date: str = "20260901",
    step_s: float = 1.0,
    format_type: str = "srt",
    config: dict | None = None,
) -> Path:
    """Save generated real-world timecode subtitles to a file."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(timeline, str):
        content = timeline
    else:
        content = generate_timecode_subtitles(
            timeline=timeline, rows=rows, base_date=base_date, step_s=step_s, format_type=format_type, config=config,
        )
    out_p.write_text(content, encoding="utf-8")
    return out_p


def partition_timeline_by_batches(
    timeline: list[TimelineSegment] | list[Segment],
    batch_max_files: int = 8,
) -> list[list[Any]]:
    """
    Partition timeline segments into sequential batches, ensuring no batch
    exceeds batch_max_files distinct source files.
    """
    if not timeline:
        return []

    batches: list[list[Any]] = []
    cur_batch: list[Any] = []
    cur_files: set[str] = set()

    for seg in timeline:
        fp = seg.filepath if hasattr(seg, "filepath") else seg.source_file
        if fp not in cur_files and len(cur_files) >= batch_max_files and cur_batch:
            batches.append(cur_batch)
            cur_batch = []
            cur_files = set()
        cur_batch.append(seg)
        cur_files.add(fp)

    if cur_batch:
        batches.append(cur_batch)

    for batch in batches:
        batch_files = list(dict.fromkeys(
            s.filepath if hasattr(s, "filepath") else getattr(s, "source_file", "")
            for s in batch
        ))
        f_to_idx = {f: i for i, f in enumerate(batch_files)}
        for s in batch:
            fp = s.filepath if hasattr(s, "filepath") else getattr(s, "source_file", "")
            if hasattr(s, "input_index"):
                s.input_index = f_to_idx.get(fp, 0)

    return batches


def _parse_row_segments(row: dict, default_offset: float) -> tuple[list[Segment], bool]:
    """从数据库行记录中解析片段。返回 (segments, should_emit_static_if_empty)。"""
    if row.get("prescreen_status") == "STATIC":
        return [], True
    if row.get("segments"):
        return [
            Segment(
                start_time=float(s_rec["start_time"]),
                end_time=float(s_rec["end_time"]),
                state=s_rec.get("state", "STATIC"),
                source_file=row["filepath"],
                file_start_offset=float(s_rec.get("file_start_offset", default_offset)),
                max_energy=float(s_rec.get("max_energy", 0.0) or 0.0),
                avg_confidence=float(s_rec.get("avg_confidence", 0.0) or 0.0),
            )
            for s_rec in row["segments"]
        ], True
    return [], row.get("analysis_status") == "ANALYZED"


def normalize_file_timeline(timeline):
    """Clip overlapping DB intervals before constructing the virtual EDL."""
    normalized = []
    cursor = 0.0
    file_order = {fp: i for i, fp in enumerate(dict.fromkeys(s.filepath for s in timeline))}
    for seg in sorted(timeline, key=lambda item: (file_order[item.filepath], item.start_in_file, item.end_in_file)):
        if normalized and normalized[-1].filepath != seg.filepath:
            cursor = 0.0
        start = max(cursor, float(seg.start_in_file))
        end = float(seg.end_in_file)
        if end <= start + 1e-4:
            continue
        seg.start_in_file = start
        seg.end_in_file = end
        seg.duration = end - start
        if (
            normalized
            and normalized[-1].filepath == seg.filepath
            and normalized[-1].state == seg.state
            and abs(normalized[-1].end_in_file - start) <= 1e-3
        ):
            previous = normalized[-1]
            weight = previous.duration + seg.duration
            previous.avg_confidence = (
                previous.avg_confidence * previous.duration
                + seg.avg_confidence * seg.duration
            ) / weight
            previous.max_energy = max(previous.max_energy, seg.max_energy)
            normalized[-1].end_in_file = end
            normalized[-1].duration = normalized[-1].end_in_file - normalized[-1].start_in_file
        else:
            normalized.append(seg)
        cursor = end
    return normalized


def build_timeline_from_rows(
    rows: list[dict],
    date: str,
    target_files: set[str] | list[str] | None = None,
    config: dict | None = None,
    resolve_presence: bool = True,
) -> list[TimelineSegment]:
    """
    基于给定的数据库任务行集合构建时间轴片段，支持按 target_files 精准局部过滤。
    """
    rows = [
        row for row in rows
        if not is_skipped_source(row)
    ]
    if config is None:
        config = load_config()

    if not resolve_presence and target_files is not None:
        targets = set(target_files)
        rows = [row for row in rows if row["filepath"] in targets]
    if not resolve_presence and len(rows) > 1:
        timeline = []
        for row in sorted(rows, key=lambda r: r["file_start_time"]):
            timeline.extend(build_timeline_from_rows([row], date, config=config, resolve_presence=False))
        indices = {fp: i for i, fp in enumerate(dict.fromkeys(s.filepath for s in timeline))}
        for segment in timeline:
            segment.input_index = indices[segment.filepath]
        return timeline
    day_start = ts_to_unix(date + "000000")

    all_segments: list[Segment] = []
    files_meta: list[dict] = []
    for row in rows:
        file_start_unix = ts_to_unix(row["file_start_time"])
        file_end_unix = ts_to_unix(row["file_end_time"])
        day_offset = max(file_start_unix - day_start, 0.0)
        file_dur = (
            float(row["file_duration"])
            if (row.get("file_duration") is not None and float(row["file_duration"]) > 0)
            else max(file_end_unix - file_start_unix, 0.0)
        )
        file_offset = day_offset

        segs, should_emit_static = _parse_row_segments(row, file_offset)
        if not segs:
            file_end_offset = file_offset + file_dur
            files_meta.append({
                "filepath": row["filepath"],
                "file_start_offset": file_offset,
                "file_end_offset": file_end_offset,
                "duration": file_dur,
            })
            if should_emit_static:
                all_segments.append(Segment(
                    start_time=file_offset, end_time=file_end_offset,
                    state="STATIC",
                    source_file=row["filepath"],
                    file_start_offset=file_offset,
                ))
        else:
            if segs[0].file_start_offset is not None and segs[0].file_start_offset >= 0:
                file_offset = segs[0].file_start_offset
            if file_dur <= 0:
                file_dur = max(s.end_time for s in segs) - file_offset
            file_end_offset = file_offset + file_dur
            files_meta.append({
                "filepath": row["filepath"],
                "file_start_offset": file_offset,
                "file_end_offset": file_end_offset,
                "duration": file_dur,
            })
            for s in segs:
                s.source_file = row["filepath"]
            all_segments.extend(segs)

    all_segments.sort(key=lambda s: s.start_time)
    seg_cfg = config.get("segment", {})
    gap_tolerance = seg_cfg.get("gap_tolerance", 1.5)
    # Analysis owns event boundaries. A second duration filter here can erase
    # protected short actions/audio at file edges after temporal refinement.
    filtered = merge_cross_file(all_segments, gap_tolerance) if resolve_presence else all_segments

    from src.algorithms.segment import resolve_presence_segments
    presence_cfg = config.get("presence", {})
    presence_gap = float(presence_cfg.get("max_presence_gap_s", 180.0))
    presence_conf = float(presence_cfg.get("person_conf_threshold", 0.25))
    night_enabled = bool(presence_cfg.get("night_stationary_enabled", True))
    night_hours = tuple(presence_cfg.get("night_hours", [23, 7]))
    stationary_energy_max = float(presence_cfg.get("stationary_energy_max", 2.5))
    min_stationary_duration_s = float(presence_cfg.get("min_stationary_duration_s", 180.0))
    if resolve_presence and presence_cfg.get("enabled", True):
        filtered = resolve_presence_segments(
            filtered,
            max_presence_gap_s=presence_gap,
            person_conf_threshold=presence_conf,
            night_stationary_enabled=night_enabled,
            night_hours=night_hours,
            stationary_energy_max=stationary_energy_max,
            min_stationary_duration_s=min_stationary_duration_s,
        )

    # 长静止段宏观折叠（Macro-collapsing）：夜间/长时间无人静止段下采样，避免生成无意义长视频
    macro_collapse_enabled = seg_cfg.get("macro_collapse_static", True)
    if macro_collapse_enabled:
        collapsed_filtered = []
        for s in filtered:
            if s.state == "STATIC":
                overlapping = [
                    fm for fm in files_meta 
                    if fm["file_end_offset"] > s.start_time and fm["file_start_offset"] < s.end_time
                ]
                if len(overlapping) > 3:
                    step = max(2, len(overlapping) // 4)
                    selected_indices = set([0, len(overlapping) - 1] + list(range(0, len(overlapping), step)))
                    for idx, fm in enumerate(overlapping):
                        if idx in selected_indices:
                            st = max(s.start_time, fm["file_start_offset"])
                            et = min(s.end_time, fm["file_end_offset"])
                            if et > st:
                                collapsed_filtered.append(Segment(
                                    start_time=st, end_time=et, state="STATIC",
                                    source_file=fm["filepath"], file_start_offset=fm["file_start_offset"]
                                ))
                    continue
            collapsed_filtered.append(s)
        filtered = collapsed_filtered

    # 严格按物理文件边界切分，防止跨文件批次渲染时超出物理文件时长
    split_segs = split_segments_at_file_boundaries(filtered, files_meta)

    # 若指定 target_files，则快速局部过滤出目标文件的切片
    target_set = set(target_files) if target_files is not None else None
    if target_set is not None:
        split_segs = [s for s in split_segs if s.source_file in target_set]

    unique_files = list(dict.fromkeys(s.source_file for s in split_segs))
    file_to_idx = {f: i for i, f in enumerate(unique_files)}

    timeline: list[TimelineSegment] = []
    for s in split_segs:
        idx = file_to_idx[s.source_file]
        file_start = s.file_start_offset
        start_in_file = max(s.start_time - file_start, 0.0)
        end_in_file = s.end_time - file_start
        if end_in_file <= start_in_file:
            continue
        timeline.append(TimelineSegment(
            filepath=s.source_file,
            input_index=idx,
            start_in_file=start_in_file,
            end_in_file=end_in_file,
            state=s.state,
            duration=end_in_file - start_in_file,
            max_energy=s.max_energy,
            avg_confidence=s.avg_confidence,
        ))

    return normalize_file_timeline(timeline) if not resolve_presence else timeline


def build_timeline(db: VlogDatabase, date: str, cam_index: int) -> list[TimelineSegment]:
    config = load_config()
    rows = db.get_all_file_tasks_for_date(date, cam_index)
    try:
        segments_list = db.get_all_segments_for_date(date, cam_index)
        segs_by_file_id: dict[int, list[dict]] = {}
        for s in segments_list:
            segs_by_file_id.setdefault(s["file_id"], []).append(s)
        for r in rows:
            if r["id"] in segs_by_file_id:
                r["segments"] = segs_by_file_id[r["id"]]
    except Exception as e:
        logger.debug(f"Could not load relational segments: {e}")

    timeline = build_timeline_from_rows(rows, date, config=config)
    try:
        if hasattr(db, "sync_timeline_segments"):
            db.sync_timeline_segments(date, cam_index, timeline)
    except Exception as e:
        logger.debug("Could not sync timeline segments to DB: %s", e)
    logger.debug(
        "timeline for %s cam%d: %d segments",
        date, cam_index, len(timeline),
    )
    return timeline



def _single_pass_dense_video(timeline, source_timeline, display_plans, scale_parts,
                             output_fps, planned_frames, *, scale_mode, preselected_static,
                             timecode_osd, sparse_inputs=None):
    """Retiming on one dense frame clock avoids one video branch per segment.

    Keep the existing spatial filter and audio chains. The balanced lookup
    reproduces trim's nearest-tick boundaries, segment-local integer PTS and
    the shared plan's exact frame slots. Unsupported slices retain the legacy
    graph, including sparse inputs, ramps, OSD and overlapping/sub-frame cuts.
    """
    if (len(timeline) < 2 or preselected_static or sparse_inputs or timecode_osd
            or scale_mode not in ("cpu", "cuda_passthrough")
            or len({seg.input_index for seg in timeline}) != 1
            or len({seg.filepath for seg in timeline}) != 1
            or any(seg.state not in ACTIVE_STATES for seg in timeline)
            or any(ramp is not None for _, ramp in display_plans)
            or not any(seg.state not in ("DYNAMIC", "DYNAMIC_AUDIO") for seg in timeline)):
        return None
    rules, cursor, previous_end = [], 0, None
    for seg, source, (duration, _) in zip(timeline, source_timeline, display_plans):
        if (seg.start_in_file != source.start_in_file or seg.end_in_file != source.end_in_file
                or seg.end_in_file - seg.start_in_file < 1 / output_fps):
            return None
        start_tick = math.floor(float(f"{seg.start_in_file:.3f}") * output_fps + .5)
        end_tick = math.floor(float(f"{seg.end_in_file:.3f}") * output_fps + .5)
        if end_tick <= start_tick or (previous_end is not None and start_tick < previous_end):
            return None
        frames = round(duration * output_fps)
        speed = ("1.0000" if seg.state in ("DYNAMIC", "DYNAMIC_AUDIO")
                 else f"{(source.end_in_file-source.start_in_file)/duration:.4f}")
        select = (f"gte(pts,{start_tick})*lt(pts,{end_tick})*"
                  f"lt((pts-max({start_tick},start_t*{output_fps}))/{speed},{frames})")
        pts = f"{cursor}+(PTS-max({start_tick},STARTPTS))/{speed}"
        rules.append((end_tick, select, pts))
        cursor += frames
        previous_end = end_tick
    if cursor != planned_frames:
        return None

    def lookup(items, field, variable):
        if len(items) == 1:
            return items[0][field]
        middle = len(items) // 2
        return (f"if(lt({variable},{items[middle-1][0]}),"
                f"{lookup(items[:middle], field, variable)},"
                f"{lookup(items[middle:], field, variable)})")

    idx = timeline[0].input_index
    video = (f"[padded_{idx}]select='{lookup(rules, 1, 'pts')}',"
             f"setpts='{lookup(rules, 2, 'PTS')}',fps={output_fps},"
             f"tpad=stop_mode=clone:stop_duration={planned_frames/output_fps:.3f},"
             f"trim=end_frame={planned_frames},setpts=PTS-STARTPTS[v]")
    return scale_parts[:2] + [video]


@dataclass(frozen=True)
class GroupedAudioPlan:
    """Original per-segment DSP, bounded groups, and one terminal sample clock."""
    video_filter: str
    groups: tuple[tuple[str, int], ...]
    final_filter: str
    sample_rate: int
    samples: int


# Deliberately narrower than a general break-even rule: only the high-complexity
# cohort, with a hard mono PCM ceiling. Smaller graphs keep the ordinary path.
GROUPED_AUDIO_MIN_SEGMENTS = 180
GROUPED_AUDIO_SEGMENTS = 48
GROUPED_AUDIO_MAX_BYTES = 256 * 1024**2
HIERARCHICAL_AUDIO_GROUP_SIZE = 24


def _window_audio_group(
    group_parts: list[str],
    group_source_segments: list[TimelineSegment],
    audio_token: str,
    prefix: str,
    out_label: str,
    first_index: int,
) -> tuple[str, bool]:
    """Window one audio group to its source time range before splitting.

    Preserves exact original PTS (no asetpts) so every inner atrim produces
    bit-identical samples while avoiding cloning the full source audio stream.
    """
    body = ";".join(group_parts)
    group_labels = "".join(f"[a{i}]" for i in range(first_index, first_index + len(group_parts)))
    concat_part = f"{group_labels}concat=n={len(group_parts)}:v=0:a=1[{out_label}]"
    refs = body.count(audio_token)
    if refs == 0:
        return f"{body};{concat_part}", False
    min_start = min(seg.start_in_file for seg in group_source_segments)
    win_end = max(seg.end_in_file for seg in group_source_segments) + 0.05
    trim_expr = (
        f"atrim=end={win_end:.3f}"
        if min_start <= 0.05
        else f"atrim=start={min_start - 0.05:.3f}:end={win_end:.3f}"
    )
    if refs == 1:
        header = f"{audio_token}{trim_expr}[{prefix}_0]"
    else:
        split_labels = "".join(f"[{prefix}_{k}]" for k in range(refs))
        header = f"{audio_token}{trim_expr},asplit={refs}{split_labels}"
    next_idx = 0

    def _replace(_match):
        nonlocal next_idx
        label = f"[{prefix}_{next_idx}]"
        next_idx += 1
        return label

    rewritten = re.sub(re.escape(audio_token), _replace, body)
    return f"{header};{rewritten};{concat_part}", True


def _build_hierarchical_audio(
    parts_a: list[str],
    source_timeline: list[TimelineSegment],
    audio_token: str,
    *,
    group_size: int = HIERARCHICAL_AUDIO_GROUP_SIZE,
) -> list[str]:
    """Build a two-level windowed audio tree ending in [a_tmp]."""
    seg_count = len(parts_a)
    if seg_count <= group_size:
        audio_labels = "".join(f"[a{i}]" for i in range(seg_count))
        return list(parts_a) + [f"{audio_labels}concat=n={seg_count}:v=0:a=1[a_tmp]"]
    groups: list[tuple[str, bool]] = []
    for gi, first in enumerate(range(0, seg_count, group_size)):
        last = min(seg_count, first + group_size)
        groups.append(
            _window_audio_group(
                parts_a[first:last],
                source_timeline[first:last],
                audio_token,
                prefix=f"ag{gi}",
                out_label=f"achunk_{gi}",
                first_index=first,
            )
        )
    audio_group_indices = [gi for gi, (_, uses_audio) in enumerate(groups) if uses_audio]
    tree: list[str] = []
    if len(audio_group_indices) > 1:
        top_labels = "".join(f"[agt_{gi}]" for gi in audio_group_indices)
        tree.append(f"{audio_token}asplit={len(audio_group_indices)}{top_labels}")
    for gi, (group_graph, uses_audio) in enumerate(groups):
        if uses_audio and len(audio_group_indices) > 1:
            group_graph = group_graph.replace(audio_token, f"[agt_{gi}]", 1)
        tree.append(group_graph)
    top_concat = "".join(f"[achunk_{gi}]" for gi in range(len(groups)))
    tree.append(f"{top_concat}concat=n={len(groups)}:v=0:a=1[a_tmp]")
    return tree


def build_concat_filter(
    timeline: list[TimelineSegment],
    rows: list[dict],
    output_fps: int = 20,
    output_width: int = 1920,
    output_height: int = 1080,
    static_keyframe_interval: float = 30.0,
    keyframe_display_duration: float = 0.5,
    min_static_display_duration: float = 1.5,
    max_static_display_duration: float | None = None,
    audio_sample_rate: int = 48000,
    gap_tolerance: float = 0.5,
    scale_mode: str = "cpu",
    speed_ramping: bool | None = None,
    ramp_duration_s: float | None = None,
    audio_fade_duration_s: float | None = None,
    timecode_osd: bool | None = None,
    timecode_font_size: int = 24,
    timecode_font_color: str = "white",
    base_date: str | None = None,
    preselected_static: bool = False,
    concat_demuxer: bool = False,
    simple_dynamic: bool = False,
    sparse_mixed: bool = False,
    static_sample_window_s: float = 0.25,
    audio_input_offset: int = 0,
    audio_input_index_override: int | None = None,
    sparse_inputs: set[int] | None = None,
    source_timeline: list[TimelineSegment] | None = None,
    config: dict | None = None,
    audio_groups_out: list[GroupedAudioPlan] | None = None,
) -> str:
    """
    Build a complex FFmpeg filtergraph string for the entire timeline.
    Supports:
    - Non-linear speed ramping across static/dynamic transition zones.
    - Audio linear cross-fading (afade in/out) on dynamic boundaries.
    - Real-world surveillance wall-clock timecode OSD overlay (drawtext).
    """
    kf_interval = max(static_keyframe_interval, 1.0)

    tmp_cfg = config
    if tmp_cfg is None:
        try:
            tmp_cfg = load_config()
        except Exception:
            tmp_cfg = {}

    render_cfg = tmp_cfg.get("render", {})
    seg_cfg = tmp_cfg.get("segment", {})

    if speed_ramping is None:
        speed_ramping = False
    if ramp_duration_s is None:
        ramp_duration_s = float(render_cfg.get("ramp_duration_s", seg_cfg.get("ramp_duration_s", 1.0)))
    if audio_fade_duration_s is None:
        audio_fade_duration_s = float(render_cfg.get("audio_fade_duration_s", seg_cfg.get("audio_fade_duration_s", 0.15)))
    if timecode_osd is None:
        timecode_osd = False

    if scale_mode == "cuda":
        scale_core = f"hwupload_cuda,scale_cuda={output_width}:{output_height},hwdownload,format=nv12"
    elif scale_mode == "cuda_passthrough":
        scale_core = f"scale_cuda={output_width}:{output_height},hwdownload,format=nv12"
    elif scale_mode == "qsv":
        scale_core = f"scale_qsv=w={output_width}:h={output_height},hwdownload,format=nv12"
    elif scale_mode == "skip":
        scale_core = "null"
    else:
        scale_core = f"scale={output_width}:{output_height}"
    # A virtual concat input already contains only the source ranges that must
    # be rendered.  Keep its sparse static timestamps intact until the
    # per-segment speed transform; an early fps filter would expand the gaps
    # back to full-frame video and erase the decode saving.
    scale_filter = scale_core if preselected_static else f"{scale_core},fps={output_fps}"

    if simple_dynamic and not timecode_osd and len(timeline) == 1 and timeline[0].state in ("DYNAMIC", "DYNAMIC_AUDIO"):
        seg = timeline[0]
        dur = compute_display_plans(timeline, output_fps=output_fps)[0][0]
        row = next((r for r in rows if r.get("filepath") == seg.filepath), None)
        has_audio = bool(row and row.get("has_audio"))
        video = (
            f"[0:v]trim=start={seg.start_in_file:.3f}:end={seg.end_in_file:.3f},"
            f"setpts=PTS-STARTPTS,{scale_core},"
            f"tpad=stop_mode=clone:stop_duration={dur:.3f},fps={output_fps},"
            f"trim=end_frame={round(dur * output_fps)},setpts=PTS-STARTPTS[v]"
        )
        if has_audio:
            audio = (
                f"[0:a]atrim=start={seg.start_in_file:.3f}:end={seg.end_in_file:.3f},"
                f"{_segment_audio_clock(seg.start_in_file, audio_sample_rate)},"
                f"apad,atrim=end_sample={round(dur*audio_sample_rate)},"
                f"asettb=1/{audio_sample_rate},asetpts=N[a]"
            )
        else:
            audio = f"anullsrc=r={audio_sample_rate}:cl=mono:d={dur:.9f}[a]"
        return f"{video};{audio}"


    # --- Step 1: Count segments per input file ---
    segs_per_file: dict[int, int] = {}
    input_files: dict[int, str] = {}
    for seg in timeline:
        segs_per_file[seg.input_index] = segs_per_file.get(seg.input_index, 0) + 1
        input_files[seg.input_index] = seg.filepath

    input_has_audio: dict[int, bool] = {}
    for idx, filepath in input_files.items():
        row = next((r for r in rows if r["filepath"] == filepath), None)
        if row and row.get("has_audio") is not None:
            input_has_audio[idx] = bool(row["has_audio"])
        else:
            input_has_audio[idx] = False

    # --- Step 2: Per-file scale (once per input) ---
    # 静态段关键帧抽取快路径 (hybrid_keyframe 的真实含义):
    # 当某输入文件在本批次内全部为 STATIC 段且各段时长 >= 2*kf_interval 时，
    # 在解码侧以 select 按 kf_interval 抽帧，置于 scale/hwdownload 之前——
    # 仅被选中的帧进入缩放与显存回下载，消除静态段全帧解码的渲染瓶颈。
    # 混合文件按区间分支；短静态段维持全帧链，保证 trim 区间必有帧可用。
    segs_by_file: dict[int, list[TimelineSegment]] = {}
    for seg in timeline:
        segs_by_file.setdefault(seg.input_index, []).append(seg)

    scale_parts: list[str] = []
    file_split_labels: dict[int, list[str]] = {}
    file_split_counter: dict[int, int] = {}
    n_keyframe_fast = 0

    sparse_input_set = set(sparse_inputs or ())

    for idx in sorted(segs_per_file):
        n_segs = segs_per_file[idx]
        file_segs = segs_by_file.get(idx, [])
        all_static = all(s.state == "STATIC" for s in file_segs)
        min_src_dur = min((s.end_in_file - s.start_in_file) for s in file_segs) if file_segs else 0.0
        is_sparse_input = idx in sparse_input_set
        use_kf_fastpath = (
            not preselected_static
            and not is_sparse_input
            and render_cfg.get("static_mode") != "continuous"
            and all_static
            and min_src_dur >= 2.0 * kf_interval
        )
        has_dynamic = any(s.state in ACTIVE_STATES for s in file_segs)
        has_static = any(s.state == "STATIC" for s in file_segs)
        use_sparse_mixed = sparse_mixed and not is_sparse_input and has_dynamic and has_static

        input_v = f"[{idx}:v]"

        if use_sparse_mixed:
            sample_half = max(0.04, float(static_sample_window_s) * 0.5)
            raw_intervals: list[tuple[float, float]] = []
            for file_seg in file_segs:
                if file_seg.state in ACTIVE_STATES:
                    s = max(0.0, file_seg.start_in_file - 0.05)
                    e = file_seg.end_in_file + 0.05
                else:
                    midpoint = (file_seg.start_in_file + file_seg.end_in_file) * 0.5

                    s = max(file_seg.start_in_file, midpoint - sample_half)
                    e = min(file_seg.end_in_file, midpoint + sample_half)
                if e > s:
                    raw_intervals.append((s, e))
            raw_intervals.sort(key=lambda x: x[0])

            merged_intervals: list[tuple[float, float]] = []
            for s, e in raw_intervals:
                if merged_intervals and s <= merged_intervals[-1][1] + 1.0:
                    merged_intervals[-1] = (merged_intervals[-1][0], max(merged_intervals[-1][1], e))
                else:
                    merged_intervals.append((s, e))

            # 当碎片区间过多时(>30)，跳帧开销超越线性解码且易导致 FFmpeg 表达式解析爆栈，安全降级为常规全帧解码
            if len(merged_intervals) > 30:
                logger.info(
                    "sparse_mixed: %d intervals on file %d exceeds safety limit, fallback to continuous decode",
                    len(merged_intervals), idx,
                )
                if scale_filter is not None:
                    scale_parts.append(f"{input_v}{scale_filter}[scaled_{idx}]")
                else:
                    scale_parts.append(f"{input_v}null[skip_{idx}]")
            else:
                keep_terms = [f"between(t\\,{s:.3f}\\,{e:.3f})" for s, e in merged_intervals]
                def _balance_add(terms: list[str]) -> str:
                    if len(terms) == 1:
                        return terms[0]
                    mid = len(terms) // 2
                    return f"({_balance_add(terms[:mid])}+{_balance_add(terms[mid:])})"
                select_expr = _balance_add(keep_terms)
                scale_parts.append(f"{input_v}select='{select_expr}',{scale_core}[scaled_{idx}]")
        elif use_kf_fastpath:
            # 快路径剥离文件链尾部 fps：稀疏关键帧直接进入段级 trim/setpts，
            # 段级 fps 过滤器负责将每帧铺陈为 keyframe_display_duration 时长
            sel = f"select='isnan(prev_selected_t)+gte(t-prev_selected_t\\,{kf_interval:.1f})'"
            scale_parts.append(f"{input_v}{sel},{scale_core}[scaled_{idx}]")
            n_keyframe_fast += 1
        elif is_sparse_input:
            # Night-sparse keyframe stream: preserve sparse PTS until per-segment retiming and fps expansion.
            scale_parts.append(f"{input_v}{scale_core}[scaled_{idx}]")
        elif scale_filter is not None:
            scale_parts.append(f"{input_v}{scale_filter}[scaled_{idx}]")
        else:
            scale_parts.append(f"{input_v}null[skip_{idx}]")
        base_label = f"scaled_{idx}" if (scale_filter is not None or use_kf_fastpath or is_sparse_input) else f"skip_{idx}"
        # A final trim can be empty when the camera stops just before its nominal end.
        # Pad before splitting so every planned slice can still see the last frame.
        source_end = max(seg.end_in_file for seg in file_segs)
        scale_parts.append(
            f"[{base_label}]tpad=stop_mode=clone:stop_duration={source_end:.3f}[padded_{idx}]"
        )
        base_label = f"padded_{idx}"

        if n_segs > 1:
            out_labels = [f"[s{idx}_{k}]" for k in range(n_segs)]
            scale_parts.append(f"[{base_label}]split={n_segs}{''.join(out_labels)}")
            file_split_labels[idx] = [lbl.strip("[]") for lbl in out_labels]
        else:
            file_split_labels[idx] = [base_label]

        file_split_counter[idx] = 0

    if n_keyframe_fast:
        logger.info(
            "keyframe fast-path: %d/%d input files use select-based static extraction (kf=%.0fs)",
            n_keyframe_fast, len(segs_per_file), kf_interval,
        )

    # --- Step 3: Per-segment trim from scaled/split stream ---
    # 展示时长计划与字幕墙钟映射共用同一来源，杜绝两套时长计算漂移
    source_timeline = source_timeline or timeline
    if len(source_timeline) != len(timeline):
        raise ValueError("source_timeline must align one-to-one with render timeline")
    presence_cfg = tmp_cfg.get("presence", {})
    micro_cfg = tmp_cfg.get("micro_motion", {})
    display_plans = compute_display_plans(
        source_timeline,
        static_keyframe_interval=static_keyframe_interval,
        keyframe_display_duration=keyframe_display_duration,
        min_static_display_duration=min_static_display_duration,
        max_static_display_duration=max_static_display_duration,
        speed_ramping=bool(speed_ramping),
        ramp_duration_s=ramp_duration_s,
        presence_speed_factor=float(presence_cfg.get("speed_factor", 4.0)),
        night_stationary_speed_factor=float(presence_cfg.get("night_speed_factor", 16.0)),
        micro_motion_cruise_speed=float(micro_cfg.get("cruise_speed", 16.0)),
        adaptive_stationary_speed=bool(seg_cfg.get("adaptive_stationary_speed", False)),
        output_fps=output_fps,
    )


    parts_v: list[str] = []
    parts_a: list[str] = []
    used_audio_indices: set[int] = set()
    seg_count = 0

    rows_dict = {r["filepath"]: r for r in (rows or [])}

    for i, seg in enumerate(timeline):
        idx = seg.input_index
        audio_idx = audio_input_index_override if audio_input_index_override is not None else (idx + audio_input_offset)
        if input_has_audio.get(idx, False):
            used_audio_indices.add(audio_idx)
        s = seg.start_in_file
        e = seg.end_in_file
        # Dense input has already been resampled to output_fps. FFmpeg rounds
        # trim endpoints onto that clock: a sub-frame span can round to an empty
        # interval (e.g. 325.700..325.724 at 20 fps). Keep one source frame for
        # the display plan's minimum one-frame slot; audio/source mapping stays
        # on the original interval. Padding before split covers physical EOF.
        video_end = (
            max(e, s + 1 / output_fps)
            if (not preselected_static and idx not in sparse_input_set and seg.state in ACTIVE_STATES)
            else e
        )
        source_seg = source_timeline[i]
        source_s = source_seg.start_in_file
        source_e = source_seg.end_in_file
        dur = source_e - source_s

        is_dynamic = seg.state in ("DYNAMIC", "DYNAMIC_AUDIO")

        src_k = file_split_counter[idx]
        src_label = file_split_labels[idx][src_k]
        file_split_counter[idx] = src_k + 1

        # Timecode OSD filter if enabled
        osd_filter_str = ""
        if timecode_osd:
            row = rows_dict.get(seg.filepath)
            file_start_unix = 0.0
            if row and row.get("file_start_time"):
                file_start_unix = ts_to_unix(row["file_start_time"])
            elif base_date:
                file_start_unix = ts_to_unix(base_date + "000000")
            # drawtext sees the input PTS before segment retiming, including
            # the trim start on both native and virtual input clocks.
            input_origin_unix = file_start_unix + source_s - s
            default_font = "C:/Windows/Fonts/arial.ttf" if (os.name == "nt" and Path("C:/Windows/Fonts/arial.ttf").exists()) else None
            osd_filter = build_timecode_drawtext_filter(
                start_unix=input_origin_unix,
                font_size=timecode_font_size,
                font_color=timecode_font_color,
                font_file=default_font,
            )
            osd_filter_str = f",{osd_filter}"

        if is_dynamic:
            display_dur = display_plans[i][0]
            # Clone a prematurely-ended source tail to the planned duration;
            # the display plan, audio, and video must close on the same clock.
            parts_v.append(
                f"[{src_label}]trim=start={s:.3f}:end={video_end:.3f}{osd_filter_str},"
                f"setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={display_dur:.9f},"
                f"fps=fps={output_fps},trim=end_frame={round(display_dur * output_fps)},setpts=PTS-STARTPTS[v{seg_count}]"
            )

            # Audio: Linear cross-fade on cut boundaries
            if input_has_audio.get(idx, False):
                fade_d = min(audio_fade_duration_s, dur / 2.0) if audio_fade_duration_s > 0 else 0.0
                if fade_d > 0:
                    fade_out_st = max(0.0, dur - fade_d)
                    afade_str = f",afade=t=in:ss=0:d={fade_d:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}"
                else:
                    afade_str = ""
                parts_a.append(
                    f"[{audio_idx}:a]atrim=start={source_s:.3f}:end={source_e:.3f},"
                    f"{_segment_audio_clock(source_s, audio_sample_rate, afade_str)},apad,"
                    f"atrim=end_sample={round(display_dur*audio_sample_rate)},asetpts=N/SR/TB[a{seg_count}]"
                )
            else:
                parts_a.append(f"anullsrc=r={audio_sample_rate}:cl=mono:d={display_dur:.9f}[a{seg_count}]")
        else:
            # Static segment speed scaling and speed ramping (与字幕映射同源)
            actual_display_dur, ramp_info = display_plans[i]
            is_pure_static = seg.state == "STATIC"
            if preselected_static and is_pure_static:
                # Sparse representatives no longer span the source duration;
                # normalize their compact PTS and let tpad own the exact
                # display duration from the source timeline plan.
                pts_filter = "PTS-STARTPTS"
            elif ramp_info is not None:
                pts_filter = ramp_info.pts_expr.replace(",", "\\,")
            else:
                v_fast = dur / actual_display_dur if actual_display_dur > 0 else 1.0
                pts_filter = f"(PTS-STARTPTS)/{v_fast:.4f}"

            # 无论是纯静态稀疏帧还是变速快进段（PRESENCE、NIGHT_STATIONARY、MICRO_MOTION等），
            # 监控切片末尾常因物理录像提前断流短缺数秒，导致视频提前 EOF，而音频已被 apad 补齐至 actual_display_dur。
            # 统一通过 tpad=stop_mode=clone 补齐末帧，并用 trim=duration 精确截断，
            # 确保视频轨与音频轨在源素材提前断流时依然保持 100% 毫秒级等长，杜绝 Concat 拼接时出现视频 PTS 空洞与断流。
            fps_filter = (
                f",tpad=stop_mode=clone:stop_duration={actual_display_dur:.3f}"
                f",fps=fps={output_fps},trim=end_frame={round(actual_display_dur * output_fps)}"
                ",setpts=PTS-STARTPTS"
            )
            parts_v.append(
                f"[{src_label}]trim=start={s:.3f}:end={video_end:.3f}{osd_filter_str},"
                f"setpts={pts_filter}"
                f"{fps_filter}[v{seg_count}]"
            )
            if input_has_audio.get(idx, False):
                parts_a.append(build_retimed_audio(
                    f"{audio_idx}:a", f"a{seg_count}", source_s, dur,
                    actual_display_dur, ramp_info, audio_sample_rate,
                ))
            else:
                parts_a.append(f"anullsrc=r={audio_sample_rate}:cl=mono:d={actual_display_dur:.9f}[a{seg_count}]")

        seg_count += 1

    labels = "".join(f"[v{i}][a{i}]" for i in range(seg_count))
    all_parts = scale_parts + parts_v + parts_a
    planned_frames = sum(round(duration * output_fps) for duration, _ in display_plans)
    planned_samples = round(planned_frames * audio_sample_rate / output_fps)
    single_audio_token = f"[{next(iter(used_audio_indices))}:a]" if len(used_audio_indices) == 1 else None
    single_pass = _single_pass_dense_video(
        timeline, source_timeline, display_plans, scale_parts, output_fps, planned_frames,
        scale_mode=scale_mode, preselected_static=preselected_static, timecode_osd=timecode_osd,
        sparse_inputs=sparse_input_set)
    if single_pass is not None:
        audio_labels = "".join(f"[a{i}]" for i in range(seg_count))
        final_audio = (
            f"aresample={audio_sample_rate}:async=1000:first_pts=0,"
            f"apad,atrim=end_sample={planned_samples},asettb=1/{audio_sample_rate},asetpts=N[a]"
        )
        if (audio_groups_out is not None and seg_count >= GROUPED_AUDIO_MIN_SEGMENTS
                and audio_input_offset == 0 and audio_input_index_override is None
                and not sparse_input_set and input_has_audio.get(0, False)
                and timeline[0].input_index == 0 and audio_sample_rate == 48000
                and output_fps > 0 and int(output_fps) == output_fps
                and audio_sample_rate % int(output_fps) == 0
                and planned_samples * 4 <= GROUPED_AUDIO_MAX_BYTES):
            groups = []
            for gi, first in enumerate(range(0, seg_count, GROUPED_AUDIO_SEGMENTS)):
                last = min(seg_count, first + GROUPED_AUDIO_SEGMENTS)
                group_filter, _ = _window_audio_group(
                    parts_a[first:last],
                    source_timeline[first:last],
                    "[0:a]",
                    prefix=f"ag{gi}",
                    out_label="chunk",
                    first_index=first,
                )
                samples = sum(round(duration * audio_sample_rate)
                              for duration, _ in display_plans[first:last])
                groups.append((group_filter, samples))
            assert sum(samples for _, samples in groups) == planned_samples
            audio_groups_out.append(GroupedAudioPlan(
                ";".join(single_pass), tuple(groups), "[1:a]" + final_audio,
                audio_sample_rate, planned_samples))
        if single_audio_token is not None and seg_count > HIERARCHICAL_AUDIO_GROUP_SIZE:
            audio_graph = _build_hierarchical_audio(parts_a, source_timeline, single_audio_token)
        else:
            audio_graph = parts_a + [f"{audio_labels}concat=n={seg_count}:v=0:a=1[a_tmp]"]
        return ";".join(single_pass + audio_graph + ["[a_tmp]" + final_audio])
    if single_audio_token is not None and seg_count > HIERARCHICAL_AUDIO_GROUP_SIZE:
        v_labels = "".join(f"[v{i}]" for i in range(seg_count))
        audio_graph = _build_hierarchical_audio(parts_a, source_timeline, single_audio_token)
        return ";".join(
            scale_parts
            + parts_v
            + [f"{v_labels}concat=n={seg_count}:v=1:a=0[v_tmp]"]
            + audio_graph
            + [
                f"[v_tmp]tpad=stop_mode=clone:stop_duration={planned_frames/output_fps:.3f},"
                f"fps={output_fps},trim=end_frame={planned_frames},setpts=PTS-STARTPTS[v]",
                f"[a_tmp]aresample={audio_sample_rate}:async=1000:first_pts=0,"
                f"apad,atrim=end_sample={planned_samples},asettb=1/{audio_sample_rate},asetpts=N[a]",
            ]
        )
    concat = (
        f"{';'.join(all_parts)};{labels}concat=n={seg_count}:v=1:a=1[v_tmp][a_tmp];"
        f"[v_tmp]tpad=stop_mode=clone:stop_duration={planned_frames/output_fps:.3f},"
        f"fps={output_fps},trim=end_frame={planned_frames},setpts=PTS-STARTPTS[v];"
        f"[a_tmp]aresample={audio_sample_rate}:async=1000:first_pts=0,"
        f"apad,atrim=end_sample={planned_samples},asettb=1/{audio_sample_rate},asetpts=N[a]"
    )

    return concat

