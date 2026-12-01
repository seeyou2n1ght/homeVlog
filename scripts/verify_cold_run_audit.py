"""Standalone Cold-Run Acceptance Verifier for HomeVlog."""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import av
from src.hardware.render_cache import _window_is_continuous

def verify_delivery(meta_path: Path, video_path: Path) -> None:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mapping = meta.get("delivery_mapping", {})
    if mapping.get("status") != "AVAILABLE":
        raise ValueError("Delivery mapping unavailable")
    if meta.get("skipped_sources") != [] or meta.get("unavailable_source_ranges") != []:
        raise ValueError("Missing or incomplete source coverage")

    identity = mapping["media_identity"]
    stat = video_path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (identity["size"], identity["mtime_ns"]):
        raise ValueError("MP4 identity differs from delivery metadata")
    fps = mapping["fps"]
    if not math.isfinite(fps) or fps <= 0 or fps != identity["fps"]:
        raise ValueError("Invalid mapping frame rate")
    clock = mapping["clock_validation"]
    if clock.get("method") != "packet_pts" or not 0 <= clock["max_error_ticks"] <= 1:
        raise ValueError("Invalid delivery-time packet clock evidence")

    end = 0
    previous_batch = None
    seams = []
    for segment in mapping["segments"]:
        start, stop = segment["output_start_frame"], segment["output_end_frame"]
        batch = segment["batch_index"]
        if type(start) is not int or type(stop) is not int or start != end or stop <= start:
            raise ValueError(f"Invalid output frame range {start}..{stop} after {end}")
        if type(batch) is not int or batch < 0 or (previous_batch is not None and batch < previous_batch):
            raise ValueError(f"Invalid output batch order at frame {start}")
        if previous_batch is not None and batch != previous_batch:
            seams.append(start / fps)
        end, previous_batch = stop, batch

    if end <= 0 or not end == mapping["planned_frames"] == identity["frames"] == clock["packets"]:
        raise ValueError("Segment coverage, planned frames and packet count do not agree")

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        if stream.frames != end:
            raise ValueError("Current video stream frame count differs from mapping")
        duration = float(stream.duration * stream.time_base)
        for index, boundary in enumerate(seams):
            diagnostics = {}
            if not _window_is_continuous(container, stream, boundary, duration, diagnostics=diagnostics):
                raise ValueError(f"Seam {index} at {boundary:.2f}s failed continuity: {diagnostics}")

    after = video_path.stat()
    if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise ValueError("MP4 changed during audit")
    print(f"Delivery-time packet clock record: {end} packets within 1 tick")
    print(f"[PASS] Current MP4 identity, {end} mapped frames and {len(seams)} continuous seams")
    print(f"Timeline highlights reported by the pipeline: {len(meta.get('timeline_highlights', []))}")


def main():
    ap = argparse.ArgumentParser(description="Verify HomeVlog delivery clock drift and seam continuity")
    ap.add_argument("date", nargs="?", default="20260320", help="Delivery date YYYYMMDD (default: 20260320)")
    ap.add_argument("--mac", type=str, default=None, help="Optional camera MAC filter (e.g. B888805AA3CD)")
    args = ap.parse_args()

    output_dir = Path("output")
    if args.mac:
        meta_path = output_dir / f"DailyVlog_{args.date}_{args.mac}.meta.json"
        video_path = output_dir / f"DailyVlog_{args.date}_{args.mac}.mp4"
    else:
        candidates = sorted(output_dir.glob(f"DailyVlog_{args.date}_*.meta.json"))
        if len(candidates) == 1:
            meta_path = candidates[0]
            video_path = meta_path.with_name(meta_path.name[:-len(".meta.json")] + ".mp4")
        elif len(candidates) > 1:
            names = ", ".join(c.name for c in candidates)
            raise SystemExit(f"Multiple meta files matched {args.date}; pass --mac explicitly: {names}")
        else:
            meta_path = output_dir / f"DailyVlog_{args.date}_B888805AA3CD.meta.json"
            video_path = output_dir / f"DailyVlog_{args.date}_B888805AA3CD.mp4"

    try:
        verify_delivery(meta_path, video_path)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise SystemExit(f"Delivery audit failed: {exc}") from exc


if __name__ == "__main__":
    main()
