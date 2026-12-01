"""perf_*.json 性能产物聚合分析工具.

将每日 perf JSON 汇总为瓶颈评估视图：
1. 单日头条：处理倍速 (speedup_x)、浓缩率、产出体积；
2. 分阶段耗时分布与估算墙钟占比（识别当前瓶颈阶段）；
3. 分析阶段 decode/analysis 拆解、渲染 staging/编码与最终合并统计；
4. 信号量等待 (sem_wait) 汇总（饥饿探测）；
5. 各阶段 Top-N 最慢记录（长尾定位）。

用法:
    uv run python scripts/analyze_perf.py [--top 5] [--glob "logs/perf/perf_*.json"]
"""

import argparse
import glob
import json
import re
import statistics
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass


def _fmt_s(v: float) -> str:
    return f"{v:.1f}s" if v < 120 else f"{v/60:.1f}min"


def primary_worker_time(summary: dict) -> float:
    """Sum parent stages only; render_enc and staging are not additive parents."""
    return sum(summary.get(stage, {}).get("total", 0.0)
               for stage in ("prescreen", "analysis", "render", "final_concat"))


def analyze_file(path: Path, top_n: int) -> None:
    d = json.loads(path.read_text(encoding="utf-8-sig"))
    date = d.get("date", "?")
    wall = d.get("pipeline_duration", 0)
    headline = d.get("headline") or {}
    summary = d.get("perf_summary", {})
    records = d.get("records", [])
    # monitor stage 跨日累积：取与本文件日期匹配的阶段，兜底取最后一个
    stages = d.get("monitor_summary") or [{}]
    mon = next(
        (s for s in stages if s.get("name") == f"pipeline_{date}_cam{d.get('cam', 0)}"),
        stages[-1],
    )

    print("=" * 78)
    status = (d.get("run_context") or {}).get("status")
    delivered = status in ("completed", "delivered") or (status is None and bool(headline))
    state_label = {"cancelled": "已取消", "failed": "失败", "analysis_completed": "仅分析完成"}.get(status, status)
    if delivered:
        print(f"📅 {date}  已交付  流水线耗时 {_fmt_s(wall)}")
    else:
        print(f"📅 {date}  {state_label or '完成状态未知'}  本次记录耗时 {_fmt_s(wall)}")
    if delivered and headline:
        print(
            f"   输入 {_fmt_s(headline.get('input_dur_s', 0))}"
            f"  │  倍速 {headline.get('speedup_x', '?')}x"
            f"  │  浓缩 {headline.get('condensation_x', '?')}x"
            f"  │  产出 {headline.get('output_size_mb', '?')} MB"
        )
    gpu0 = mon.get("gpu0") or {}
    igpu = mon.get("igpu") or {}
    print(
        f"   硬件: CPU {mon.get('avg_cpu', 0):.0f}%  RAM {mon.get('avg_ram', 0):.0f}%"
        f"  │  dGPU load {gpu0.get('avg_load', 0):.0f}% enc {gpu0.get('avg_enc', 0):.0f}%"
        f" dec {gpu0.get('avg_dec', 0):.0f}% mem_peak {gpu0.get('peak_mem_mb', 0)}MB"
        + (f"  │  iGPU {igpu}" if igpu else "")
    )
    for prefix, label in (("upstream", "粗筛/分析与渲染重叠"), ("render_tail", "纯渲染尾段"),
                          ("final_concat", "最终拼接与校验")):
        phase = next((s for s in stages if s.get("name") == f"{prefix}_{date}_cam{d.get('cam', 0)}"), None)
        if phase:
            gpu = phase.get("gpu0") or {}
            print(f"   {label}: {_fmt_s(phase['duration'])} │ CPU {phase.get('avg_cpu', 0):.0f}%"
                  f" │ NVDEC {gpu.get('avg_dec', 0):.0f}% NVENC {gpu.get('avg_enc', 0):.0f}%")

    # 累计工时与并发度
    total_worker_time = primary_worker_time(summary)
    concurrency_x = total_worker_time / max(wall, 0.1)
    print(f"   ⏱ 工时汇总: 主阶段累计工时 {_fmt_s(total_worker_time)}  │  记录壁钟 {_fmt_s(wall)}  │  主阶段工时/壁钟 {concurrency_x:.2f}x")
    print("   口径: 仅累计 prescreen/analysis/render/final_concat；render_enc、render_stage 单列，不重复相加。比值不是硬件利用率。")

    # 分阶段统计 (注: 累计工时为各 Worker 并发总时长，由于多路并行，该和值大于端到端壁钟总耗时)
    print(f"   {'阶段 (Stage)':<16} {'数量(n)':>6} {'累计工时(Worker)':>16} {'均值(avg)':>10} {'P95':>10} {'最大(max)':>10}")
    for st in ("prescreen", "analysis", "render_stage", "render_enc", "render", "final_concat"):
        s = summary.get(st)
        if s:
            print(
                f"   {st:<16} {s['count']:>6} {_fmt_s(s['total']):>16}"
                f" {_fmt_s(s['avg']):>10} {_fmt_s(s['p95']):>10} {_fmt_s(s['max']):>10}"
            )

    # 分析阶段 decode / motion / yolo 细粒度拆解
    ana = [r for r in records if r.get("stage") == "analysis" and r.get("extra")]
    if ana:
        dec = [r["extra"].get("decode_time_s", r["extra"].get("decode_time", 0)) for r in ana]
        mot = [r["extra"].get("analysis_time_s", r["extra"].get("analysis_time", 0)) for r in ana]
        yolo_durs = [r["extra"].get("yolo_time_s", 0) for r in ana]
        overheads = [r["extra"].get("overhead_s", 0) for r in ana]
        total_dec = sum(dec)
        total_mot = sum(mot)
        total_yolo = sum(yolo_durs)
        total_ovh = sum(overheads)
        print(
            f"   分析工时拆解: 解码及同步逐帧处理 {_fmt_s(total_dec)} (均 {statistics.mean(dec):.1f}s)"
            f" │ 解码后分析 {_fmt_s(total_mot)} (均 {statistics.mean(mot):.2f}s)"
            f" │ YOLO验证 {_fmt_s(total_yolo)} (均 {statistics.mean(yolo_durs):.2f}s)"
            f" │ 拓扑/归档/DB {_fmt_s(total_ovh)}"
        )

    # YOLO 验证汇总
    yolo_sum = d.get("yolo_summary")
    if not yolo_sum:
        # 兼容从 records 动态回算
        yolo_recs = [r for r in ana if "yolo_frames" in r["extra"]]
        if yolo_recs:
            tf = sum(r["extra"].get("yolo_frames", 0) for r in yolo_recs)
            ti = sum(r["extra"].get("yolo_infer_time", 0.0) for r in yolo_recs)
            tw = sum(r["extra"].get("yolo_lock_wait", 0.0) for r in yolo_recs)
            td = sum(r["extra"].get("yolo_duration", 0.0) for r in yolo_recs)
            c_segs = sum(r["extra"].get("yolo_candidate_segments", 0) for r in yolo_recs)
            cf_segs = sum(r["extra"].get("yolo_confirmed_segments", 0) for r in yolo_recs)
            rj_segs = sum(r["extra"].get("yolo_rejected_segments", 0) for r in yolo_recs)
            yolo_sum = {
                "files_evaluated": len(yolo_recs),
                "total_duration_s": round(td, 2),
                "total_lock_wait_s": round(tw, 2),
                "total_infer_s": round(ti, 2),
                "total_frames": tf,
                "avg_infer_ms_per_frame": round((ti * 1000 / tf), 2) if tf > 0 else 0.0,
                "candidate_segments": c_segs,
                "confirmed_segments": cf_segs,
                "rejected_segments": rj_segs,
                "suppression_rate_pct": round(rj_segs / max(1, c_segs) * 100, 1),
            }
    if yolo_sum:
        print(
            f"   🎯 YOLO 细测: 验证文件 {yolo_sum['files_evaluated']}个"
            f" │ 帧数 {yolo_sum['total_frames']} (纯推理 {_fmt_s(yolo_sum['total_infer_s'])}, 均 {yolo_sum['avg_infer_ms_per_frame']}ms/帧)"
            f" │ 锁等待 {_fmt_s(yolo_sum['total_lock_wait_s'])}"
            f" │ 动作段 {yolo_sum['candidate_segments']} -> 确认 {yolo_sum['confirmed_segments']} / 误报压制 {yolo_sum['rejected_segments']}"
            f" (压制率 {yolo_sum['suppression_rate_pct']}%)"
        )

    # 渲染 Worker 繁忙度与工作窃取
    w_stats = d.get("worker_stats") or {}
    if w_stats:
        print("   ⚙️ 渲染编队利用率 (Worker Utilization):")
        for wid, ws in sorted(w_stats.items()):
            extra_info = ""
            if ws.get("qsv_stolen_batches") or ws.get("qsv_light_batches"):
                extra_info = f" (轻批次 {ws.get('qsv_light_batches', 0)} │ 逆向窃取 {ws.get('qsv_stolen_batches', 0)} │ 上游让渡 {ws.get('qsv_upstream_yields', 0)} │ 窃取拒收 {ws.get('qsv_steal_rejected', 0)})"
            print(
                f"      [{wid:<7}] 繁忙 {_fmt_s(ws['busy_time_s'])} / 空闲 {_fmt_s(ws['idle_time_s'])}"
                f" │ 利用率 {ws['utilization_pct']:>5.1f}%"
                f" │ 产出 {ws['batches_rendered']:>3} 批次"
                f" ({_fmt_s(ws['dynamic_sec_rendered'])} 动态素材){extra_info}"
            )

    # 渲染编码吞吐
    enc = [r for r in records if r.get("stage") == "render_enc" and r.get("extra", {}).get("encode_speed_x")]
    if enc:
        speeds = [r["extra"]["encode_speed_x"] for r in enc]
        print(
            f"   渲染 FFmpeg 链路 (解码/滤镜/编码): speed 均值 {statistics.mean(speeds):.2f}x"
            f"  最低 {min(speeds):.2f}x  最高 {max(speeds):.2f}x"
        )

    # 信号量等待汇总（饥饿探测）
    for record in records:
        if record.get("stage") == "final_concat":
            phases = record.get("extra", {})
            measured = {key: _fmt_s(phases[key]) for key in
                        ("probe_s", "ffmpeg_s", "validation_s", "promote_s") if key in phases}
            if measured:
                print(f"   最终拼接分项: {measured}；FFmpeg 含音频重编码与封装，不是纯复制。")

    sem = {}
    for r in records:
        w = (r.get("extra") or {}).get("sem_wait")
        if w:
            sem[r["stage"]] = sem.get(r["stage"], 0.0) + w
    if sem:
        print(f"   信号量等待总计: {dict((k, _fmt_s(v)) for k, v in sem.items())}")

    # 阶段流水线起止时间轴分析 (若包含时间戳)
    timed_recs = [r for r in records if r.get("start_time") and r.get("end_time")]
    if timed_recs:
        t_base = min(r["start_time"] for r in timed_recs)
        stages_spans = {}
        for r in timed_recs:
            st = r["stage"]
            stages_spans.setdefault(st, []).append((r["start_time"] - t_base, r["end_time"] - t_base))
        print("   📈 流水线重叠时间轴 (Timeline Spans):")
        for st in ("prescreen", "analysis", "render_stage", "render", "final_concat"):
            if st in stages_spans:
                s_min = min(s[0] for s in stages_spans[st])
                s_max = max(s[1] for s in stages_spans[st])
                print(f"      {st:<14} T+{_fmt_s(s_min):<8} -> T+{_fmt_s(s_max):<8} (跨度 {_fmt_s(s_max - s_min)})")

    # 瓶颈自动诊断与优化建议 (RCA)
    rca = []
    if w_stats:
        nv_idles = [ws["idle_time_s"] for wid, ws in w_stats.items() if ws.get("gpu") == "nv"]
        qsv_ws = [ws for wid, ws in w_stats.items() if ws.get("gpu") == "qsv"]
        if wall > 0 and nv_idles and statistics.mean(nv_idles) > wall * 0.25:
            rca.append(f"NVENC 渲染端存在明显等待饥饿 (平均空闲 {_fmt_s(statistics.mean(nv_idles))}, 占壁钟 {statistics.mean(nv_idles)/wall*100:.1f}%)，瓶颈在前期分析产出速度。")
        if qsv_ws:
            avg_qsv_util = statistics.mean(ws.get("utilization_pct", 0.0) for ws in qsv_ws)
            total_steal_rejected = sum(ws.get("qsv_steal_rejected", 0) for ws in qsv_ws)
            if avg_qsv_util < 45.0:
                rca.append(f"QSV 核显利用率偏低 ({avg_qsv_util:.1f}%)，建议评估调优工作窃取门限以分担更多渲染。")
            if total_steal_rejected > 15:
                rca.append(f"QSV 尝试窃取动态批次被拒收 {total_steal_rejected} 次，表明队列动态时长偏重或门限约束较紧。")
    if yolo_sum and yolo_sum.get("total_lock_wait_s", 0) > 30.0:
        rca.append(f"YOLO 推理锁争用严重 (累计排队 {_fmt_s(yolo_sum['total_lock_wait_s'])})，建议加大分析端帧批量或降低 YOLO 采样率。")
    if ana and total_worker_time > 0:
        total_dec = sum(r["extra"].get("decode_time_s", r["extra"].get("decode_time", 0)) for r in ana)
        if total_dec > total_worker_time * 0.40:
            rca.append(f"解码及同步逐帧处理占主阶段工时 {total_dec/total_worker_time*100:.1f}%；不能据此区分纯解码、I/O 和运动计算成本。")

    if rca:
        print("   🔍 瓶颈自动研判 (Bottleneck RCA):")
        for item in rca:
            print(f"      • {item}")

    finished_batches = [r for r in records if r.get("stage") == "render" and r.get("end_time")]
    if finished_batches:
        last = max(finished_batches, key=lambda r: r["end_time"])
        others = [r["end_time"] for r in finished_batches if r.get("worker") != last.get("worker")]
        gap = f" · 比其他渲染线程晚 {_fmt_s(last['end_time'] - max(others))} 完成" if others else ""
        queued = last.get("extra", {}).get("render_queue_wait_s")
        wait = f" · 领取前等待 {_fmt_s(queued)}" if queued is not None else ""
        print(f"   最后完成批次 {last['file']} ({last.get('worker', '?')}) · 执行 {_fmt_s(last['duration'])}{wait}{gap}")

    for attempt in sorted((r for r in records if r.get("stage") == "render_fallback"),
                          key=lambda r: r["duration"], reverse=True)[:top_n]:
        info = attempt["extra"]
        print(f"   {attempt['file']} · {info['primary_path']} 首次尝试 {_fmt_s(info['primary_attempt_s'])}"
              f" · 连续渲染 {_fmt_s(attempt['duration'])}")

    # Top-N 最慢
    for st in ("prescreen", "analysis", "render"):
        recs = sorted(
            (r for r in records if r.get("stage") == st),
            key=lambda r: r.get("duration", 0), reverse=True,
        )[:top_n]
        if recs:
            tops = ", ".join(f"{r['file'][:26]}({_fmt_s(r['duration'])})" for r in recs)
            print(f"   {st} Top{top_n}: {tops}")


def trace_runs(files, args):
    """Join exact run identities; historical perf remains usable without matching events."""
    selected = {}
    for file in files:
        path = Path(file)
        match = re.fullmatch(r"perf_(\d{8})_cam(\d+)_.+\.json", path.name)
        if match and ((args.date and args.date != match[1]) or (args.cam is not None and args.cam != int(match[2]))):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        run_id = data.get("run_context", {}).get("run_id")
        if ((args.run_id and args.run_id != run_id) or (args.date and args.date != data["date"])
                or (args.cam is not None and args.cam != data["cam"])):
            continue
        selected[run_id or str(path)] = (path, data)
    events = {}
    # A live run may not have written its perf yet. Read each rotated event file once.
    for path in sorted(Path(args.events_dir).glob("events_*.jsonl*")):
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    event = json.loads(line)
                except ValueError:
                    print(f"{path.name}:{number} 事件不完整", file=sys.stderr)
                    continue
                rid = event.get("run_id")
                if not rid or (args.run_id and args.run_id != rid):
                    continue
                if (args.date and event.get("date") != args.date) or (args.cam is not None and event.get("cam") != args.cam):
                    continue
                if args.batch is not None and event.get("batch") != args.batch and event.get("event") not in ("run_started", "run_finished"):
                    continue
                if event.get("event") or event.get("reason"):
                    events.setdefault(rid, []).append(event)
    found = False
    for rid in dict.fromkeys([*selected, *events]):
        path, data = selected.get(rid, (None, {}))
        entries = sorted(events.get(rid, []), key=lambda e: e["timestamp"])
        batch_records = []
        for rec in data.get("records", []):
            if rec["stage"] not in ("render", "render_enc", "render_fallback"):
                continue
            match = re.search(r"batch_?(\d+)", rec.get("file", ""))
            if match and (args.batch is None or int(match[1]) == args.batch):
                batch_records.append(rec)
        if args.batch is not None and not batch_records and not any(e.get("batch") == args.batch for e in entries):
            continue
        found = True
        identity = data or entries[0]
        print(f"{identity['date']} cam{identity['cam']}  run_id={rid if entries or data.get('run_context', {}).get('run_id') else '历史记录未提供'}")
        for e in entries:
            print(e["timestamp"], e.get("event") or e.get("reason"), e.get("worker", ""), e["message"],
                  e.get("reason", "") if e.get("event") else "",
                  f"领取前等待 {e['queue_wait_s']:.3f}s" if "queue_wait_s" in e else "")
        if not entries:
            print("没有可按 run_id 关联的事件，以下来自历史 perf")
        if path:
            ctx = data.get("run_context", {})
            print(path.name, ctx.get("status") or ("completed" if data.get("headline") else "unknown"))
        if args.batch is not None:
            for rec in batch_records:
                extra = rec.get("extra", {})
                print(rec["file"], rec["stage"], rec.get("worker") or rec.get("gpu"), _fmt_s(rec["duration"]),
                      f"排队 {_fmt_s(extra['render_queue_wait_s'])}" if "render_queue_wait_s" in extra else "",
                      f"首次尝试 {_fmt_s(extra['primary_attempt_s'])}" if "primary_attempt_s" in extra else "")
    if not found:
        print("没有匹配的运行或批次")


def main():
    ap = argparse.ArgumentParser(description="HomeVlog perf 聚合瓶颈分析")
    ap.add_argument("--top", type=int, default=5, help="各阶段展示最慢记录数")
    ap.add_argument("--glob", default="logs/**/perf_*.json", help="perf JSON 匹配模式")
    ap.add_argument("--date", help="素材日 YYYYMMDD")
    ap.add_argument("--cam", type=int, help="机位编号")
    ap.add_argument("--batch", type=int, help="批次编号")
    ap.add_argument("--run-id", help="精确运行标识")
    ap.add_argument("--events-dir", default="logs/events", help="结构化事件目录")
    args = ap.parse_args()

    files = sorted(glob.glob(args.glob, recursive=True))
    if args.date or args.cam is not None or args.batch is not None or args.run_id:
        trace_runs(files, args)
        return
    if not files:
        print(f"未找到 perf 文件: {args.glob}")
        return
    for f in files:
        try:
            analyze_file(Path(f), args.top)
        except Exception as e:
            print(f"{f}: 解析失败 {e}")
    print("=" * 78)


if __name__ == "__main__":
    main()
