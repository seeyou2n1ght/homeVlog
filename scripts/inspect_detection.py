"""Inspect motion detection accuracy on a single file.

Usage:
  uv run python scripts/inspect_detection.py <filepath> [--extract-frames] [--csv]
  uv run python scripts/inspect_detection.py <filepath> --extract-frames --open-dir

Outputs:
  - Per-frame labels to CSV (if --csv)
  - Transition boundary frames as PNG (if --extract-frames)
  - Summary: segment list, motion ratio, threshold metrics
"""

import argparse
import csv
import os
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.stages.detector import MotionDetector
from src.algorithms.segment import finalize_analysis_segments
from src.algorithms.yolo_verifier import YoloVerifier
from src.core.config import uses_software_pipeline
from src.core.identity import parse_filename, ts_to_unix
from src.core.profiles import resolve_camera_config
from src.hardware.autotune import apply_auto_tune
from src.hardware.ffmpeg import get_duration, run_ffmpeg
from src.core.utils import load_config


def extract_frame(filepath: str, timestamp: float, output: Path, width: int = 640, height: int = 360) -> bool:
    """Extract a single frame at timestamp as PNG for visual inspection."""
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "-loglevel", "error",
        "-ss", str(timestamp),
        "-i", str(filepath),
        "-vframes", "1",
        "-q:v", "2",
        str(output),
    ]
    result = run_ffmpeg(cmd, timeout=15, io_timeout=3)
    if result.returncode != 0 or result.timed_out:
        logging.getLogger("homevlog").warning("Diagnostic frame extraction failed: %s", result.stderr_text[-2000:])
        return False
    return output.is_file() and output.stat().st_size > 0


def main():
    parser = argparse.ArgumentParser(description="Inspect motion detection accuracy")
    parser.add_argument("filepath", type=str, help="Path to MP4 file to analyze")
    parser.add_argument("--extract-frames", action="store_true", help="Extract PNG frames at transition boundaries")
    parser.add_argument("--csv", action="store_true", help="Write per-frame labels to CSV")
    parser.add_argument("--gpu", type=str, choices=["cuda", "qsv", "cpu"], help="Decode backend (default: configured software policy or CUDA)")
    parser.add_argument("--start-offset", type=float, help="Seconds since local midnight (for renamed clips)")
    parser.add_argument("--cam-index", type=int, help="Registered camera index for numeric profile overrides")
    parser.add_argument("--open-dir", action="store_true", help="Open output directory in Explorer")
    parser.add_argument("--outdir", type=str, default=None, help="Output directory (default: ./inspect_out)")
    args = parser.parse_args()

    filepath = Path(args.filepath)
    if not filepath.exists():
        print(f"ERROR: file not found: {filepath}")
        sys.exit(1)

    outdir = Path(args.outdir) if args.outdir else Path("./inspect_out")
    outdir.mkdir(parents=True, exist_ok=True)

    config = load_config(reload=True, prepare=apply_auto_tune)

    if config.get("cameras"):
        config = resolve_camera_config(config, filepath=str(filepath.absolute()), cam_index=args.cam_index)
    offset = args.start_offset
    if offset is None:
        source = parse_filename(filepath.name)
        offset = source["start_ts"] - ts_to_unix(source["date"] + "000000") if source else 0.0
        if not source:
            print("Capture time unknown; assuming midnight. Use --start-offset for day/night classification.")
    if not math.isfinite(offset) or offset < 0:
        parser.error("--start-offset must be finite and nonnegative")
    print(f"Source offset from local midnight: {offset:.1f}s")
    file_dur = get_duration(str(filepath))
    print(f"Analyzing: {filepath.name}")
    if not file_dur:
        raise SystemExit("Could not determine source duration")
    print(f"Duration: {file_dur:.1f}s")
    print()

    gpu = args.gpu or ("cpu" if uses_software_pipeline(config) else "cuda")
    detector = MotionDetector(config, decode_gpu=gpu)
    labels, yolo_buffer = detector.analyze(str(filepath), start_offset=offset, file_duration=file_dur)

    if not labels:
        print("ERROR: no frames analyzed")
        sys.exit(1)

    # Per-frame stats
    motion_frames = sum(1 for lbl in labels if lbl["is_motion"])
    total_frames = len(labels)
    print(f"Frames analyzed: {total_frames}")
    print(f"Motion frames:  {motion_frames} ({100 * motion_frames / total_frames:.1f}%)")
    print(f"Static frames:  {total_frames - motion_frames} ({100 * (total_frames - motion_frames) / total_frames:.1f}%)")
    print()

    def print_stage(title, segments):
        print(f"--- {title} ({len(segments)} segments, file-relative seconds) ---")
        for segment in segments:
            print(f"{segment.start_time-offset:9.2f}s {segment.end_time-offset:9.2f}s {segment.state}")

    verifier = None
    yolo = config.get("yolo", {})
    if yolo.get("enabled", False) and yolo.get("streaming_verify", True):
        device = "cpu" if gpu == "cpu" and uses_software_pipeline(config) else None
        try:
            verifier = YoloVerifier(config, device=device)
        except Exception as exc:
            logging.getLogger("homevlog").warning("YOLO initialization failed; retaining unverified motion: %s", exc)
    effective_fps = detector.last_perf.get("effective_fps") or detector.fps
    segments_final, _, _ = finalize_analysis_segments(
        labels, str(filepath), config, start_offset=offset, effective_fps=effective_fps,
        effective_gpu=detector.decode_gpu, yolo_verifier=verifier, yolo_buffer=yolo_buffer,
        show_stage=print_stage,
    )
    print_stage("Final detailed-analysis segments", segments_final)

    # Detect transition points (state changes in RAW labels, before smoothing)
    transitions = []
    for i in range(1, len(labels)):
        if labels[i]["is_motion"] != labels[i - 1]["is_motion"]:
            direction = "MOTION_START" if labels[i]["is_motion"] else "MOTION_END"
            transitions.append({
                "index": i,
                "time": labels[i]["time"] - offset,
                "direction": direction,
            })

    print(f"Raw transitions (before smoothing): {len(transitions)}")
    for t in transitions:
        print(f"  {t['direction']:>14s} at frame #{t['index']:>5d}  t={t['time']:.1f}s")

    # CSV output
    if args.csv:
        csv_path = outdir / f"{filepath.stem}_labels.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame_index", "time_sec", "is_motion", "formatted_time"])
            for i, label in enumerate(labels):
                t = label["time"] - offset
                mm = int(t // 60)
                ss = t % 60
                writer.writerow([i, f"{t:.2f}", int(bool(label["is_motion"])), f"{mm}:{ss:05.2f}"])
        print(f"\nCSV written: {csv_path}")

    # Extract frames at transition points
    if args.extract_frames:
        frame_dir = outdir / "frames"
        frame_dir.mkdir(parents=True, exist_ok=True)

        # Extract transition boundary frames (last static + first motion, and vice versa)
        for t in transitions[:40]:  # cap at 40 transitions
            t_sec = t["time"]
            # Frame just before transition
            t_before = max(labels[t["index"] - 1]["time"] - offset, 0)
            label_before = "static" if t["direction"] == "MOTION_START" else "motion"
            fn_before = frame_dir / f"T{t['index']:04d}_{t_before:.1f}s_{label_before}_before.png"
            if not fn_before.exists():
                extract_frame(str(filepath), t_before, fn_before)
            # Frame at transition
            label_after = "motion" if t["direction"] == "MOTION_START" else "static"
            fn_after = frame_dir / f"T{t['index']:04d}_{t_sec:.1f}s_{label_after}_after.png"
            if not fn_after.exists():
                extract_frame(str(filepath), t_sec, fn_after)

        # Extract random samples from long DYNAMIC and STATIC segments
        for i, s in enumerate(segments_final):
            dur = s.end_time - s.start_time
            if dur > 10:  # only for segments > 10s
                mid = (s.start_time + s.end_time) / 2 - offset
                tag = s.state.lower()
                fn = frame_dir / f"seg{i:02d}_{tag}_{mid:.1f}s.png"
                if not fn.exists():
                    extract_frame(str(filepath), mid, fn)

        print(f"Frames extracted to: {frame_dir} ({len(list(frame_dir.glob('*.png')))} PNGs)")

    print(f"\nOutput directory: {outdir}")

    if args.open_dir:
        os.startfile(str(outdir))


if __name__ == "__main__":
    main()
