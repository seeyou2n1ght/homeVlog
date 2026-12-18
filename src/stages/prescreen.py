from dataclasses import dataclass
from collections.abc import Callable
import json
import logging
import time
from itertools import chain
from pathlib import Path

import numpy as np

from src.hardware.ffmpeg import run_ffmpeg, get_duration, build_hw_decode_args, MediaTerminationUnconfirmed
from src.hardware.scheduler import acquire_with_retry, VideoLease
from src.core.utils import InputStorageUnavailable, raise_if_storage_unavailable, parse_res
from src.algorithms.filters import video_frame_to_gray

logger = logging.getLogger("homevlog")


def _calc_sample_timestamps(duration: float, segments: int, margin: float = 0.5) -> list[float]:
    if duration <= 1.0:
        return [0.0]
    ts = []
    step = duration / segments
    for i in range(segments + 1):
        t = min(i * step, duration - margin)
        ts.append(max(t, 0.0))
    return ts


def _extract_frame(filepath: str, timestamp: float, width: int, height: int, timeout: float = 30.0, gpu: str = "qsv") -> np.ndarray | None:
    """在指定时间点抽取单帧 RGB 图像。"""
    args = build_hw_decode_args(
        input_path=str(filepath),
        width=width,
        height=height,
        start_time=timestamp,
        vframes=1,
        gpu=gpu,
    )
    from src.hardware.scheduler import get_qsv_semaphore, get_nvdec_semaphore
    if gpu == "cpu":
        lease = None  # run_ffmpeg owns the shared disk permit.
    else:
        hardware = get_qsv_semaphore() if gpu == "qsv" else get_nvdec_semaphore()
        lease = VideoLease(hardware)
    expected = width * height * 3
    for attempt in range(2):
        result = run_ffmpeg(args, timeout=timeout, io_lease=lease)
        if result.returncode == 0 and len(result.stdout) >= expected:
            frame = np.frombuffer(result.stdout[:expected], dtype=np.uint8).reshape((height, width, 3))
            return frame
        if attempt == 0:
            time.sleep(0.1)

    if result.returncode != 0:
        logger.warning("FFmpeg extract_frame failed for %s at %.1f: %s", filepath, timestamp, result.stderr_text[-500:])
    elif len(result.stdout) < expected:
        logger.warning("FFmpeg extract_frame too small for %s at %.1f: got %d, expected %d", filepath, timestamp, len(result.stdout), expected)
    return None


def _calc_dynamic_threshold(base_threshold: float, mean_luma: float, is_prior_active: bool = False) -> float:
    """计算综合光照（暗光/强光）与时间邻域先验保护后的自适应判定阈值。"""
    if mean_luma < 50.0:
        # 暗光 / 红外夜视低动态范围场景: 提升灵敏度以捕捉微弱动态
        dyn = max(2.0, base_threshold * 0.40)
    elif mean_luma > 180.0:
        # 逆光 / 强光噪点密集场景: 适当抑制噪点上浮
        dyn = base_threshold * 1.25
    else:
        dyn = base_threshold

    if is_prior_active:
        # 时间邻域弹性保护：前段包含明确动态时，本段门槛下调 35% 防止因暂歇漏切
        dyn = max(1.8, dyn * 0.65)
    return round(float(dyn), 2)


@dataclass(frozen=True)
class MotionDecision:
    """运动初筛单帧判定结果与抑制原因。"""
    is_motion: bool
    suppressed: bool = False
    reason: str = ""


def _calc_spatial_metrics(diff_map: np.ndarray) -> tuple[float, float]:
    """计算 8x8（极小图回退 4x4）空间网格的能量集中度与最大单格能量峰值。

    返回: (concentration, max_cell_energy)
    - concentration: 最大网格均值 / 全图均值（反映能量是否局域聚集）
    - max_cell_energy: 空间网格中局部均值的最大值（用于局部小目标剧烈运动唤醒）
    """
    if diff_map.size == 0:
        return 1.0, 0.0
    h, w = diff_map.shape[:2]
    grid_n = 8 if min(h, w) >= 32 else 4
    gh, gw = max(1, h // grid_n), max(1, w // grid_n)
    grid_means = [
        float(np.mean(diff_map[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]))
        for r in range(grid_n) for c in range(grid_n)
    ]
    if not grid_means:
        return 1.0, 0.0
    max_cell_energy = max(grid_means)
    mean_val = float(np.mean(diff_map))
    if max_cell_energy == 0.0 or mean_val == 0.0:
        return 1.0, 0.0
    concentration = float(max_cell_energy / (mean_val + 1e-4))
    return concentration, max_cell_energy


def _evaluate_prescreen_motion(
    d: float,
    current_threshold: float,
    mean_luma: float,
    concentration: float,
    max_cell_energy: float,
    is_prior_active: bool = False,
) -> MotionDecision:
    """评估单帧差分是否达到可疑运动 (SUSPICIOUS) 判定门槛。

    规则：
    1. 均值突破阈值 (d > current_threshold)：
       a. 暗光/红外环境 (mean_luma < 50.0)：严格剔除弥漫型噪点，必须具备局部能量聚集或显著局部运动。
       b. 正常光照环境：满足集中度门限、绝对差分极大或局部峰值突破门限。
    2. 双轨防漏检保护：当局部网格能量单点爆发 (max_cell_energy >= max(14.0, current_threshold * 2.2))，
       即使全图均值 d 被大背景稀释，依然强制唤醒判定为运动。
    """
    conc_thresh = 1.15 if is_prior_active else 1.35

    if d > current_threshold:
        if mean_luma < 50.0:
            if (concentration >= 1.25 and max_cell_energy >= 6.5) or max_cell_energy >= 12.0:
                return MotionDecision(is_motion=True, reason="night_motion_confirmed")
            return MotionDecision(is_motion=False, suppressed=True, reason="night diffuse noise")
        else:
            if (
                concentration >= conc_thresh
                or d >= current_threshold * 1.5
                or max_cell_energy >= current_threshold * 1.8
            ):
                return MotionDecision(is_motion=True, reason="normal_motion_confirmed")
            return MotionDecision(is_motion=False, suppressed=True, reason="diffuse motion")

    if max_cell_energy >= max(14.0, current_threshold * 2.2):
        return MotionDecision(is_motion=True, reason="dual_track_burst_motion")

    return MotionDecision(is_motion=False, reason="below_threshold")


def _iter_sparse_keyframes(
    container,
    stream,
    duration: float,
    target_samples: int,
    *,
    seek_min_duration_s: float = 30.0,
):
    """Yield representative keyframes using container seek on long indexed clips.

    For duration >= seek_min_duration_s, sample evenly across [0, duration - 2s] via
    backward keyframe seeks (covering the tail window per ADR 0025), avoiding decoding
    intermediate keyframes over SMB. Falls back to sequential strided decoding cleanly
    whenever seek is unavailable, raises, or produces fewer than 2 distinct frames.
    """
    last_pts = None
    yielded = 0
    time_base = getattr(stream, "time_base", None)
    can_seek = (
        duration >= seek_min_duration_s
        and time_base is not None
        and float(time_base) > 0
        and hasattr(container, "seek")
    )

    if can_seek:
        n_targets = max(2, target_samples)
        tail_target = max(0.0, duration - 2.0)
        targets = [0.0] + [
            min(tail_target, (duration * i) / (n_targets - 1))
            for i in range(1, n_targets)
        ]
        seek_failed = False
        tb_val = float(time_base)
        for target_s in targets:
            try:
                offset = int(round(target_s / tb_val))
                container.seek(offset, stream=stream, backward=True, any_frame=False)
                frame = next(container.decode(stream), None)
            except Exception as exc:
                logger.debug("Keyframe seek at %.1fs failed (%s); falling back to sequential decode", target_s, exc)
                seek_failed = True
                break
            if frame is None:
                continue
            f_pts = getattr(frame, "pts", None)
            if f_pts is not None and last_pts is not None and f_pts <= last_pts:
                continue
            if f_pts is not None:
                last_pts = f_pts
            yielded += 1
            yield frame
        if not seek_failed and yielded >= 2:
            return
        if not seek_failed and yielded == 1:
            # Single-frame result may mean seek landed past EOF or an unindexed stream;
            # rewind and let sequential strided decoding verify from the last yielded PTS.
            logger.debug("Keyframe seek yielded only %d frame(s); falling back to sequential decode", yielded)
        try:
            container.seek(0, stream=stream)
        except Exception:
            pass

    est_keyframes = max(1, int(duration / 2.5))
    kf_step = max(1, est_keyframes // target_samples)
    k = 0
    last_skipped_frame = None
    # The stride can omit the last keyframe even though decode reaches EOF.
    for frame in chain(container.decode(stream), (None,)):
        if frame is None:
            if last_skipped_frame is None:
                break
            frame = last_skipped_frame
        else:
            f_pts = getattr(frame, "pts", None)
            if f_pts is not None and last_pts is not None and f_pts <= last_pts:
                continue
            k += 1
            if k > 1 and (k - 1) % kf_step != 0:
                last_skipped_frame = frame
                continue
            last_skipped_frame = None
        f_pts = getattr(frame, "pts", None)
        if f_pts is not None:
            last_pts = f_pts
        yield frame


def _prescreen_keyframes(
    filepath: str,
    duration: float,
    max_keyframes: int,
    threshold: float,
    gpu: str = "qsv",
    is_prior_active: bool = False,
    width: int = 320, height: int = 180, timeout: float = 120.0,
    collect_prior_result: bool = False,
) -> dict:
    """基于 PyAV 仅解码 I-Frame (Keyframe) 进行毫秒级粗筛，带自适应动态阈值与空间集中度早停机制。"""
    import av
    import cv2
    diffs: list[float] = []
    sample_ts: list[float] = []
    has_audio = 0
    prior_result = None
    base_result = None

    def motion_result(current_threshold, mean_luma, concentration):
        return {
            "status": "SUSPICIOUS", "has_audio": has_audio,
            "media_duration": media_duration,
            "result_json": json.dumps({
                "mode": "keyframes", "sample_ts": sample_ts, "diffs": diffs,
                "max_diff": max(diffs), "threshold": current_threshold,
                "mean_luma": mean_luma, "concentration": round(concentration, 2),
                "early_stop": True, "checked_pairs": len(diffs), "sem_wait": sem_wait,
            }),
        }

    from src.hardware.scheduler import get_disk_semaphore
    io_sem = get_disk_semaphore()

    _t_sem = time.monotonic()
    _sem_ok = acquire_with_retry(io_sem, timeout=30.0, retries=6)
    sem_wait = round(time.monotonic() - _t_sem, 2)
    if not _sem_ok:
        logger.warning("prescreen keyframes: io semaphore acquire timeout for %s", filepath)
        return {"status": "FAILED", "error": "io semaphore acquire timeout", "has_audio": 0}

    effective_threshold = threshold
    first_frame: np.ndarray | None = None
    media_duration = duration
    try:
        with av.open(str(filepath), options={"buffer_size": "2097152"}, timeout=30.0) as container:
            if not container.streams.video:
                return {"status": "FAILED", "error": "No video stream", "has_audio": 0}
            has_audio = 1 if len(container.streams.audio) > 0 else 0
            stream = container.streams.video[0]
            media_duration = (float(stream.duration * stream.time_base) if stream.duration
                              else float(container.duration or 0) / av.time_base)
            if media_duration > 0:
                duration = media_duration
            stream.codec_context.skip_frame = "NONKEY"

            prev_frame: np.ndarray | None = None
            concentrations: list[float] = []
            mean_lumas: list[float] = []
            base_samples = max(10, max_keyframes) if max_keyframes > 0 else 20
            target_samples = min(48, max(base_samples, int(round(duration / 30.0)))) if duration >= 180.0 else base_samples

            for k, frame in enumerate(_iter_sparse_keyframes(container, stream, duration, target_samples), start=1):
                y_raw = video_frame_to_gray(frame)
                curr_frame = cv2.resize(y_raw, (width, height), interpolation=cv2.INTER_LINEAR)
                if time.monotonic() - _t_sem > timeout:
                    return {"status": "SUSPICIOUS", "has_audio": has_audio,
                            "media_duration": media_duration, "error": "prescreen coverage timeout"}

                t_frame = float(frame.pts * stream.time_base) if (frame.pts is not None and stream.time_base) else float(k)
                sample_ts.append(t_frame)

                if first_frame is None:
                    first_frame = curr_frame
                    prev_frame = curr_frame
                    continue

                # 动态环境光自适应与先验保护
                mean_luma = float(np.mean(curr_frame))
                mean_lumas.append(mean_luma)
                current_threshold = _calc_dynamic_threshold(threshold, mean_luma, is_prior_active=is_prior_active)
                effective_threshold = current_threshold

                diff_prev_map = cv2.absdiff(curr_frame, prev_frame)
                diff_first_map = cv2.absdiff(curr_frame, first_frame)

                diff_prev = float(np.mean(diff_prev_map))
                diff_first = float(np.mean(diff_first_map))
                d = max(diff_prev, diff_first)
                diffs.append(d)

                active_map = diff_prev_map if diff_prev >= diff_first else diff_first_map
                concentration, max_cell_energy = _calc_spatial_metrics(active_map)
                concentrations.append(concentration)

                # Retain only the first sensitive positive, from this same decode.
                # Resolve the predecessor after returning and releasing the I/O lease.
                if collect_prior_result and prior_result is None:
                    prior_threshold = _calc_dynamic_threshold(threshold, mean_luma, True)
                    prior_decision = _evaluate_prescreen_motion(
                        d, prior_threshold, mean_luma, concentration, max_cell_energy, True,
                    )
                    if prior_decision.is_motion:
                        prior_result = motion_result(prior_threshold, mean_luma, concentration)

                decision = _evaluate_prescreen_motion(
                    d=d,
                    current_threshold=current_threshold,
                    mean_luma=mean_luma,
                    concentration=concentration,
                    max_cell_energy=max_cell_energy,
                    is_prior_active=is_prior_active,
                )
                if decision.suppressed:
                    logger.debug(
                        "Prescreen %s suppressed for %s: d=%.2f, th=%.2f, conc=%.2f, max_cell=%.2f",
                        decision.reason,
                        Path(filepath).name,
                        d,
                        current_threshold,
                        concentration,
                        max_cell_energy,
                    )

                is_motion = decision.is_motion

                if is_motion:
                    if base_result is None:
                        base_result = motion_result(current_threshold, mean_luma, concentration)
                    if not collect_prior_result:
                        return base_result
                if collect_prior_result and base_result is not None and prior_result is not None:
                    base_result['_prior_active_result'] = prior_result
                    return base_result

                prev_frame = curr_frame
                # A negative decision requires reaching EOF, never just the first N keyframes.
    except (MediaTerminationUnconfirmed, InputStorageUnavailable):
        raise
    except Exception as e:
        logger.debug("PyAV keyframes prescreen failed for %s: %s", filepath, e)
        if first_frame is not None or sample_ts:
            logger.info(
                "Prescreen keyframes encountered error after reading %d samples for %s (%s); routing to analysis as SUSPICIOUS",
                len(sample_ts), Path(filepath).name, e,
            )
            return {
                "status": "SUSPICIOUS",
                "has_audio": has_audio,
                "media_duration": media_duration,
                "result_json": json.dumps({
                    "mode": "keyframes",
                    "reason": f"stream_error_after_{len(sample_ts)}_samples: {e}",
                    "sample_ts": sample_ts,
                    "diffs": diffs,
                    "truncated": True,
                }),
            }
        raise_if_storage_unavailable(filepath, str(e), cause=e)
        return {"status": "FALLBACK", "error": str(e), "has_audio": has_audio}
    finally:
        io_sem.release()

    if not diffs:
        return {"status": "SUSPICIOUS", "has_audio": has_audio,
                "media_duration": media_duration,
                "result_json": json.dumps({"mode": "keyframes", "reason": "insufficient_samples", "diffs": [], "sem_wait": sem_wait})}

    max_diff = max(diffs)
    # 所有检查帧均未满足局部动作条件（弥散光影已在循环中成功抑制），判定为静止
    result = {
        "status": "STATIC",
        "has_audio": has_audio,
        "media_duration": media_duration,
        "result_json": json.dumps({
            "mode": "keyframes",
            "sample_ts": sample_ts,
            "diffs": diffs,
            "max_diff": max_diff,
            "threshold": effective_threshold,
            "mean_luma": round(float(np.mean(mean_lumas)), 2) if mean_lumas else 100.0,
            "concentration": round(max(concentrations), 2) if concentrations else 1.0,
            "early_stop": False,
            "checked_pairs": len(diffs),
            "sem_wait": sem_wait,
        }),
    }
    if collect_prior_result:
        if prior_result is None:
            prior_result = dict(result)
            details = json.loads(result['result_json'])
            details['threshold'] = _calc_dynamic_threshold(threshold, mean_lumas[-1], True)
            prior_result['result_json'] = json.dumps(details)
        result = base_result or result
        result['_prior_active_result'] = prior_result
    return result


def prescreen_file(
    filepath: str,
    duration: float,
    config: dict,
    gpu: str = "qsv",
    is_prior_active: bool = False,
    prior_active_resolver: Callable[[], bool] | None = None,
    *,
    resolve_prior_only_on_status_diff: bool = False,
) -> dict:
    """按需逐帧提取 + 即时早停 diff: 只要发现一次动静即终止提取，极速抛弃。"""
    det_cfg = config.get("detection", {})
    mode = det_cfg.get("prescreen_mode", "keyframes")
    segments = det_cfg.get("prescreen_segments", 5)
    width, height = parse_res(
        det_cfg.get("prescreen_resolution", "320x180")
    )
    threshold = det_cfg.get("prescreen_diff_threshold", 12)
    timestamp_margin = det_cfg.get("timestamp_margin", 0.5)

    if duration <= 0:
        actual_dur = get_duration(filepath)
        if actual_dur is not None and actual_dur > 0:
            duration = actual_dur
    fallback_error: str | None = None
    if mode in ("keyframes", "auto"):
        kf_res = _prescreen_keyframes(
            filepath=filepath,
            duration=duration,
            max_keyframes=segments,
            width=width, height=height, timeout=det_cfg.get("prescreen_extract_timeout", 120.0),
            threshold=threshold,
            gpu=gpu,
            is_prior_active=False if prior_active_resolver is not None else is_prior_active,
            collect_prior_result=prior_active_resolver is not None,
        )
        if kf_res.get("status") != "FALLBACK":
            prior_result = kf_res.pop('_prior_active_result', None)
            if prior_active_resolver is not None:
                needs_prior = (
                    not resolve_prior_only_on_status_diff
                    or (prior_result is not None and kf_res.get("status") != prior_result.get("status"))
                )
                if needs_prior:
                    is_prior_active = prior_active_resolver()
                    if is_prior_active and prior_result is not None:
                        kf_res = prior_result
            return kf_res
        fallback_error = kf_res.get("error")
    # Less common seek/fallback modes resolve first, before acquiring any lease.
    if prior_active_resolver is not None:
        is_prior_active = prior_active_resolver()
    ts_list = _calc_sample_timestamps(duration, segments, timestamp_margin)

    diffs: list[float] = []

    # 提取第 0 帧
    first_frame = _extract_frame(filepath, ts_list[0], width, height, gpu=gpu)
    if first_frame is None:
        raise_if_storage_unavailable(filepath, fallback_error or "")
        detail = f" ({fallback_error})" if fallback_error else ""
        return {"status": "FAILED", "error": f"failed to extract first frame at t={ts_list[0]:.1f}s{detail}"}
    
    prev_frame = first_frame
    effective_threshold = threshold

    for i in range(1, len(ts_list)):
        curr_frame = _extract_frame(filepath, ts_list[i], width, height, gpu=gpu)
        if curr_frame is None:
            logger.warning(
                "Prescreen: failed to extract frame at t=%.1fs for %s (possible truncated media); routing to analysis as SUSPICIOUS",
                ts_list[i], Path(filepath).name,
            )
            return {
                "status": "SUSPICIOUS",
                "result_json": json.dumps({
                    "mode": "legacy_seek",
                    "reason": f"seek_past_eof_at_t_{ts_list[i]:.1f}s",
                    "sample_ts": ts_list[:i],
                    "diffs": diffs,
                    "truncated": True,
                }),
            }

        # 动态环境光自适应与先验保护
        mean_luma = float(np.mean(curr_frame))
        current_threshold = _calc_dynamic_threshold(threshold, mean_luma, is_prior_active=is_prior_active)
        effective_threshold = current_threshold

        # 双重比对防盲区：与上一帧比（抓取瞬间动作），与首帧比（抓取长时间停留或场景改变）
        diff_prev = float(np.mean(np.abs(curr_frame.astype(np.float32) - prev_frame.astype(np.float32))))
        diff_first = float(np.mean(np.abs(curr_frame.astype(np.float32) - first_frame.astype(np.float32))))
        d = max(diff_prev, diff_first)
        
        diffs.append(d)

        # 【核心优化】动态判定早停：只要大于阈值，证明有人移动，立刻中止文件处理！
        if d > current_threshold:
            return {
                "status": "SUSPICIOUS",
                "result_json": json.dumps({
                    "mode": "legacy_seek",
                    "sample_ts": ts_list[:i + 1],
                    "diffs": diffs,
                    "max_diff": max(diffs),
                    "threshold": current_threshold,
                    "mean_luma": mean_luma,
                    "early_stop": True,
                    "checked_pairs": len(diffs),
                    "ffmpeg_calls": i + 1,
                }),
            }

        prev_frame = curr_frame

    if not diffs:
        return {"status": "FAILED", "error": "no frame pairs to compare"}

    max_diff = max(diffs)
    status = "SUSPICIOUS" if max_diff > effective_threshold else "STATIC"

    return {
        "status": status,
        "result_json": json.dumps({
            "mode": "legacy_seek",
            "sample_ts": ts_list,
            "diffs": diffs,
            "max_diff": max_diff,
            "threshold": effective_threshold,
            "early_stop": False,
            "checked_pairs": len(diffs),
            "ffmpeg_calls": len(ts_list),
        }),
    }
