"""HomeVlog 终端富文本呈现与实时仪表盘模块 (Rich Terminal UI & Dashboard).

包含：
- PipelineDashboard: 负责多阶段并发流水线的实时 Live 仪表盘，整合进度条、队列水位、调度状态、显存监测与活动追踪；
- PlainProgressTracker: 针对非 TTY / 无头环境 (--no-tui / CI) 的流式心跳进度汇报器；
- 启动面板 (Startup Banner / Batch Startup Banner) 与动态硬件感知；
- 完成总结看板 (Summary Card) 与多日全景汇总大表 (Batch Summary Table)；
- 数据库归档总览看板 (Status Table) 与扫描结果表格 (Scan Results Table)；
- 错误汇总卡片 (Error Summary)。
"""

import json
import logging
from datetime import datetime, timedelta
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.core.run_observation import current_run
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()


def _short_cam_name(camera_display_names: Optional[Dict[int, str]], cam: int) -> str:
    cam_text = camera_display_names.get(cam, f"Cam {cam}") if camera_display_names else f"Cam {cam}"
    return cam_text.split(" (")[0] if " (" in cam_text else cam_text


def _kv_grid() -> Table:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan", justify="right")
    grid.add_column(style="white")
    return grid


def empty_status_report(
    *, dates: Optional[List[str]] = None, cam_index: Optional[int] = None,
    only_failed: bool = False, show_all: bool = False, recent_days: int = 14,
) -> Dict[str, Any]:
    return {
        "summary": {
            "total_groups": 0, "completed": 0, "failed": 0, "rendering": 0,
            "pending": 0, "archived_offline": 0, "archive_unchecked": 0, "total_files": 0,
            "total_source_hours": 0.0, "total_output_gb": 0.0,
        },
        "hidden_completed_count": 0,
        "filters": {
            "dates": dates or [], "cam_index": cam_index,
            "only_failed": only_failed, "show_all": show_all, "recent_days": recent_days,
        },
        "groups": [],
    }


def empty_dry_run_plan() -> Dict[str, Any]:
    return {
        "read_only": True, "total_groups": 0, "total_files": 0,
        "total_source_hours": 0.0, "action_counts": {}, "groups": [],
    }


def is_interactive_terminal() -> bool:
    """判断当前环境是否为支持交互式光标刷新的终端。"""
    return console.is_terminal and not console.is_dumb_terminal


def get_hardware_summary_string(config: Optional[Dict[str, Any]] = None) -> str:
    """根据实际生效配置与平台算力生成硬件分工描述。"""
    if config:
        from src.core.config import uses_software_pipeline
        if uses_software_pipeline(config):
            return "CPU（预筛、精析与渲染）"

    dev_clean: Optional[str] = None
    try:
        import torch
        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            dev_clean = dev_name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
    except Exception:
        pass

    if config:
        pipe_cfg = config.get("pipeline", {}) or {}
        det_cfg = config.get("detection", {}) or {}
        hw_cfg = config.get("hardware", {}) or {}
        render_cfg = config.get("render", {}) or {}
        policy = str(pipe_cfg.get("render_gpu_policy", "heterogeneous")).strip().lower()
        analysis_w = int(det_cfg.get("analysis_max_workers", 3))
        nv_w = int(hw_cfg.get("max_nv_concurrency", render_cfg.get("max_concurrency", 2)))
        gpu_label = f"独显 {dev_clean}" if dev_clean else "独立显卡"
        if policy == "heterogeneous":
            return f"{gpu_label}（AI 精析 {analysis_w}W + NVENC 渲染 {nv_w}W）＋ QSV 核显（粗筛 + 轻批渲染）"
        if policy == "nv_only":
            return f"{gpu_label}（AI 精析 {analysis_w}W + NVENC 渲染 {nv_w}W）＋ 核显/CPU（粗筛）"
        if policy == "qsv_only":
            return f"QSV 核显（粗筛 + 渲染）＋ {gpu_label}（AI 精析 {analysis_w}W）"

    if dev_clean:
        return f"独显 {dev_clean}（AI 分析+渲染）＋ 核显/CPU（粗筛解码）"
    return "核显/CPU（解码+粗筛）＋ 独立算力（AI 分析+渲染）"


def _format_date_span(date_range: Optional[Tuple[str, str]]) -> str:
    if not date_range:
        return ""
    start_date, end_date = date_range
    if not start_date and not end_date:
        return ""
    if start_date == end_date or not end_date:
        return f"（{start_date}）"
    return f"（{start_date} ~ {end_date}）"


def print_batch_startup_banner(
    total_groups: int,
    date_range: Tuple[str, str],
    cameras: List[str],
    output_dir: str = "output",
    device_info: str | None = None,
    config: Optional[Dict[str, Any]] = None,
    *,
    skipped_completed: int = 0,
    skipped_date_range: Optional[Tuple[str, str]] = None,
) -> None:
    """在多天批量浓缩任务启动时，打印宏观全局规划 Banner。"""
    if not device_info:
        device_info = get_hardware_summary_string(config=config)

    table = _kv_grid()

    start_date, end_date = date_range
    date_str = f"{start_date} ~ {end_date}" if start_date != end_date else start_date
    task_label = "待处理归档任务" if skipped_completed > 0 else "归档任务"
    table.add_row("📅 任务规划:", f"共 [bold yellow]{total_groups}[/] 个{task_label} (日期跨度: [bold white]{date_str}[/])")
    if skipped_completed > 0:
        span_str = _format_date_span(skipped_date_range)
        table.add_row("⏭️ 历史跳过:", f"[cyan]{skipped_completed}[/] 个已交付归档组{span_str} [dim]（重做请传 --force-render）[/dim]")

    cam_str = ", ".join(cameras) if cameras else "全机位"
    table.add_row("📷 监控机位:", f"[bold green]{cam_str}[/]")
    table.add_row("⚡ 硬件分工:", f"[bold magenta]{device_info}[/]")
    table.add_row("📦 归档输出:", f"[dim]{output_dir}/ (成片按日自动命名归档)[/dim]")

    panel = Panel(
        table,
        title="[bold blue]🚀 HomeVlog 监控浓缩批量任务启动[/bold blue]",
        subtitle="[dim]Batch Video Summarization Engine[/dim]",
        border_style="bright_blue",
        padding=(1, 2),
    )
    console.print(panel)


def print_startup_banner(
    date: str,
    cam_index: int,
    total_files: int,
    total_duration_s: float,
    device_info: str | None = None,
    output_path: Optional[str] = None,
    cam_name: Optional[str] = None,
    batch_progress: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> None:
    """展示单日流水线启动信息：批量上下文中采用紧凑单行标题，独立单日展示完整卡片。"""
    hours = total_duration_s / 3600.0
    cam_label = cam_name or f"Cam {cam_index}"
    if batch_progress:
        out_hint = f"  [dim]→ {Path(output_path).name}[/dim]" if output_path else ""
        console.print(
            f"[bold cyan]▶ {batch_progress}[/] 处理日期 [bold white]{date}[/] | "
            f"监控机位 [bold yellow]{cam_label}[/] | "
            f"[bold green]{total_files}[/] 切片 ([yellow]{hours:.2f}h[/]){out_hint}"
        )
        return

    if not device_info:
        device_info = get_hardware_summary_string(config=config)

    table = _kv_grid()
    table.add_row("📅 处理日期:", f"[bold white]{date}[/]")
    table.add_row("📷 监控机位:", f"[bold yellow]{cam_label}[/]")
    table.add_row(
        "🎬 输入素材:",
        f"[bold green]{total_files}[/] 个监控切片 | 原始总时长: [bold yellow]{hours:.2f}[/] 小时",
    )
    table.add_row("⚡ 硬件分工:", f"[bold magenta]{device_info}[/]")
    if output_path:
        table.add_row("📦 成片目标:", f"[dim]{output_path}[/dim]")

    panel = Panel(
        table,
        title="[bold blue]🚀 HomeVlog 智能监控浓缩流水线[/bold blue]",
        subtitle="[dim]Heterogeneous Hardware Orchestration Engine[/dim]",
        border_style="bright_blue",
        padding=(1, 2),
    )
    console.print(panel)


def print_summary_card(
    date: str,
    cam_index: int,
    total_files: int,
    total_input_dur: float,
    output_path: Path,
    elapsed_wall: float,
    stage_durations: Optional[Dict[str, float]] = None,
    cam_name: Optional[str] = None,
    vlog_dur: Optional[float] = None,
    dynamic_dur: Optional[float] = None,
    static_dur: Optional[float] = None,
) -> None:
    """输出美观的流水线完成报告卡片与指标分解表。"""
    file_sz_mb = output_path.stat().st_size / (1024 * 1024) if output_path.exists() else 0.0
    speedup = (total_input_dur / elapsed_wall) if elapsed_wall > 0 else 0.0
    el_m, el_s = divmod(int(elapsed_wall), 60)

    # 尝试从伴随 .meta.json 中提取真实时长与指标（若未显式传入）
    meta_path = output_path.with_suffix(".meta.json")
    by_state = {}
    m_data = {}
    if meta_path.exists():
        try:
            m_data = json.loads(meta_path.read_text(encoding="utf-8"))
            metrics = m_data.get("metrics", {})
            if vlog_dur is None:
                vlog_dur = metrics.get("vlog_duration_s")
                dynamic_dur = metrics.get("dynamic_duration_s")
                static_dur = metrics.get("static_duration_s")
            by_state = metrics.get("source_duration_by_state_s", {})
        except (OSError, ValueError, AttributeError) as exc:
            m_data = {}
            logging.getLogger("homevlog").warning("Delivery summary metadata unreadable: %s", exc)

    # 核心指标统计表（默认仅展示高信噪比指标，异常/缺口按需展开）
    metric_table = Table(show_header=False, box=None, padding=(0, 2))
    metric_table.add_column("指标类别", style="bold cyan", justify="right", width=16)
    metric_table.add_column("数值与明细", style="white")
    metric_table.add_row("监控机位", cam_name or f"Cam {cam_index}")
    metric_table.add_row(
        "输入素材",
        f"[bold]{total_files}[/] 个文件（总计 [yellow]{total_input_dur / 3600:.2f}[/] 小时）",
    )

    srt_path = output_path.with_suffix(".srt")
    asset_badges = []
    if srt_path.exists():
        asset_badges.append("SRT")
    if meta_path.exists():
        asset_badges.append("META")
    badge_suffix = f" [dim]· +{'/+'.join(asset_badges)}[/dim]" if asset_badges else ""
    metric_table.add_row(
        "输出成片",
        f"[bold green]{output_path.name}[/]（[cyan]{file_sz_mb:.2f} MB[/cyan]）{badge_suffix}",
    )

    if not output_path.is_file():
        metric_table.add_row("本地成片", "[bold red]未找到[/bold red]")

    if vlog_dur and vlog_dur > 0:
        condense_ratio = total_input_dur / max(vlog_dur, 0.1)
        v_m, v_s = divmod(int(vlog_dur), 60)
        metric_table.add_row(
            "成片时长",
            f"[bold green]{condense_ratio:.1f}× 浓缩[/bold green]（成片 [cyan]{v_m:02d}分{v_s:02d}秒[/cyan]）",
        )

    metric_table.add_row(
        "处理耗时",
        f"[bold yellow]{el_m:02d}分{el_s:02d}秒[/bold yellow]（[bold red]{speedup:.1f}× 实时[/bold red]）",
    )

    if by_state:
        names = {"DYNAMIC": "动态", "DYNAMIC_AUDIO": "声音活动", "STATIC": "静态",
                 "PRESENCE": "有人驻留", "NIGHT_STATIONARY": "夜间驻留", "MICRO_MOTION": "微动"}
        nonzero_states = [(state, duration) for state, duration in by_state.items() if duration and duration > 0]
        if nonzero_states:
            metric_table.add_row("源时段分布", " | ".join(
                f"{names.get(state, state)}: {duration:.1f}s" for state, duration in nonzero_states))
    elif dynamic_dur is not None and static_dur is not None and (dynamic_dur + static_dur) > 0:
        total_content = dynamic_dur + static_dur
        dyn_pct = (dynamic_dur / total_content) * 100
        sta_pct = (static_dur / total_content) * 100
        metric_table.add_row(
            "内容分布",
            f"[yellow]高光动态: {dyn_pct:.1f}% ({dynamic_dur:.1f}s)[/] | [dim]静态快进: {sta_pct:.1f}% ({static_dur:.1f}s)[/dim]",
        )

    mapping = m_data.get("delivery_mapping", {})
    clock = mapping.get("clock_validation", {})
    if mapping.get("status") == "AVAILABLE" and clock.get("method") == "packet_pts":
        err_ticks = clock.get("max_error_ticks", 0)
        if err_ticks:
            label = "实测最大误差" if "tolerance_ticks" in clock else "校验误差上限"
            metric_table.add_row("时钟校验", f"[yellow]{clock['packets']:,} 包 · {label} {err_ticks:g} tick[/yellow]")
        else:
            metric_table.add_row("时钟校验", f"[dim]✔ {clock['packets']:,} 视频包 · 0 tick 误差[/dim]")

    if "unavailable_source_ranges" in m_data and "skipped_sources" in m_data:
        gaps = m_data["unavailable_source_ranges"]
        skipped = m_data["skipped_sources"]
        if gaps or skipped:
            missing_s = sum(item["missing_duration_s"] for item in gaps)
            skipped_s = sum(item.get("nominal_duration_s") or 0 for item in skipped)
            metric_table.add_row(
                "源素材缺口",
                f"[yellow]缺失 {len(gaps)} 段 / {missing_s:.1f} 秒 · 跳过 {len(skipped)} 个文件 / 名义 {skipped_s:.1f} 秒[/yellow]",
            )
            for item in gaps:
                start = datetime.strptime(item["source_start"], "%Y%m%d%H%M%S")
                left = start + timedelta(seconds=item["missing_start_offset_s"])
                right = start + timedelta(seconds=item["missing_end_offset_s"])
                metric_table.add_row("缺失源时段", f"{left:%m-%d %H:%M:%S} – {right:%m-%d %H:%M:%S}")
            for item in skipped:
                metric_table.add_row("跳过源时段", f"{item['source_start']} – {item['source_end']}")

    metric_table.add_row("输出路径", f"[dim]{str(output_path)}[/dim]")

    # 若有分阶段用时，追加阶段分解表
    renderables: List[Any] = [metric_table]
    if stage_durations:
        stage_table = Table(title="[bold dim]⏱️ 阶段累计耗时统计[/bold dim]", border_style="dim", padding=(0, 2))
        stage_table.add_column("阶段", style="cyan")
        stage_table.add_column("总用时", justify="right", style="yellow")
        stage_table.add_column("占总时长比率", justify="right", style="magenta")

        sum_stages = sum(stage_durations.values()) or 1.0
        for name, dur in stage_durations.items():
            pct = (dur / sum_stages) * 100.0
            stage_table.add_row(name.capitalize(), f"{dur:.2f}s", f"{pct:.1f}%")
        renderables.append(stage_table)

    panel = Panel(
        Group(*renderables),
        title=f"[bold green]✨ HomeVlog 处理完成 | {date}[/bold green]",
        border_style="green",
        padding=(1, 2),
    )
    console.print(panel)


def print_batch_summary_table(
    results: List[Dict[str, Any]],
    *,
    skipped_completed: int = 0,
    skipped_date_range: Optional[Tuple[str, str]] = None,
) -> None:
    """输出本次实际执行的批处理汇总看板（历史已交付跳过项自动折叠为一行汇总）。"""
    executed = [r for r in results if r.get("status") != "SKIPPED"]
    skipped_in_results = [r for r in results if r.get("status") == "SKIPPED"]
    total_skipped = len(skipped_in_results) + skipped_completed

    if not executed and total_skipped == 0:
        return

    combined_skipped_range = skipped_date_range
    if combined_skipped_range is None and skipped_in_results:
        s_dates = sorted({str(r.get("date")) for r in skipped_in_results if r.get("date")})
        if s_dates:
            combined_skipped_range = (s_dates[0], s_dates[-1])
    span_str = _format_date_span(combined_skipped_range)

    if not executed:
        console.print(
            f"[cyan]✔ 本次无待处理归档组（已交付跳过 {total_skipped} 组{span_str}；如需重做请使用 --force-render）[/cyan]"
        )
        return

    total_files = sum(r.get("total_files", 0) for r in executed)
    total_in_dur = sum(r.get("input_duration_s", 0.0) for r in executed)
    total_vlog_dur = sum(r.get("vlog_duration_s", 0.0) for r in executed)
    total_size_mb = sum(r.get("output_size_mb", 0.0) for r in executed)
    exec_wall_s = sum(r.get("wall_clock_s", 0.0) for r in executed)
    avg_speedup = (total_in_dur / exec_wall_s) if exec_wall_s > 0 else 0.0
    ok_count = sum(1 for r in executed if r.get("status") == "SUCCESS")
    fail_count = len(executed) - ok_count
    if total_skipped > 0:
        footer_parts = [f"{ok_count} 成功", f"{total_skipped} 跳过"]
        if fail_count > 0:
            footer_parts.append(f"{fail_count} 失败")
        status_footer = " · ".join(footer_parts)
    else:
        status_footer = f"{ok_count}/{len(executed)} 成功"

    caption = f"另有 {total_skipped} 个历史已交付归档组已跳过{span_str}" if total_skipped > 0 else None
    table = Table(
        title="[bold blue]📊 HomeVlog 本次批处理执行汇总[/bold blue]",
        caption=caption,
        border_style="bright_blue",
        show_footer=True,
    )
    table.add_column("序号", justify="center", style="dim", footer="总计")
    table.add_column("归档日期", justify="center", style="bold yellow")
    table.add_column("监控机位", justify="center", style="green")
    table.add_column("切片数", justify="right", style="cyan", footer=str(total_files))
    table.add_column("原始时长", justify="right", style="yellow", footer=f"{total_in_dur / 3600:.2f}h")
    table.add_column("成片时长", justify="right", style="cyan", footer=f"{total_vlog_dur / 60:.1f}m")
    table.add_column("浓缩比", justify="right", style="bold green", footer=f"{(total_in_dur / max(total_vlog_dur, 0.1)):.1f}×" if total_vlog_dur > 0 else "-")
    table.add_column("成片体积", justify="right", style="magenta", footer=f"{total_size_mb:.1f} MB")
    table.add_column("处理壁钟", justify="right", style="yellow", footer=f"{int(exec_wall_s // 60)}分{int(exec_wall_s % 60)}秒")
    table.add_column("处理速度", justify="right", style="bold red", footer=f"{avg_speedup:.1f}×" if exec_wall_s > 0 else "-")
    table.add_column("状态", justify="center", footer=status_footer)

    for idx, r in enumerate(executed, 1):
        d = r.get("date", "-")
        cam = r.get("cam_name", f"Cam {r.get('cam_index', 0)}")
        n_files = str(r.get("total_files", 0))
        in_h = f"{r.get('input_duration_s', 0.0) / 3600:.2f}h"
        v_m = f"{r.get('vlog_duration_s', 0.0) / 60:.1f}m"
        condense = f"{r.get('condensation_ratio', 0.0):.1f}×" if r.get("condensation_ratio") else "-"
        sz = f"{r.get('output_size_mb', 0.0):.1f} MB"
        w_s = int(r.get("wall_clock_s", 0.0))
        w_str = f"{w_s // 60:02d}:{w_s % 60:02d}"
        spd = f"{r.get('speedup_x', 0.0):.1f}×"
        st = "[bold green]✔ 完成[/bold green]" if r.get("status") == "SUCCESS" else "[bold red]✖ 失败[/bold red]"

        table.add_row(str(idx), d, cam, n_files, in_h, v_m, condense, sz, w_str, spd, st)

    console.print(table)


def build_status_report(
    db: Any,
    *,
    camera_display_names: Optional[Dict[int, str]] = None,
    dates: Optional[List[str]] = None,
    cam_index: Optional[int] = None,
    only_failed: bool = False,
    show_all: bool = False,
    recent_days: int = 14,
) -> Dict[str, Any]:
    """Build structured archive/progress status report from DB (read-only)."""
    clauses: List[str] = []
    params: List[Any] = []
    if dates is not None:
        if not dates:
            clauses.append("1 = 0")
        else:
            placeholders = ",".join("?" for _ in dates)
            clauses.append(f"date IN ({placeholders})")
            params.extend(dates)
    if cam_index is not None:
        clauses.append("cam_index = ?")
        params.append(cam_index)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    rows = db.conn.execute(
        f"""SELECT
            date,
            cam_index,
            COUNT(*) as total_files,
            SUM(CASE WHEN prescreen_status != 'PENDING' THEN 1 ELSE 0 END) as prescreen_done,
            SUM(CASE WHEN prescreen_status = 'SUSPICIOUS' THEN 1 ELSE 0 END) as suspicious_count,
            SUM(CASE WHEN analysis_status != 'PENDING' AND prescreen_status = 'SUSPICIOUS' THEN 1 ELSE 0 END) as analysis_done,
            SUM(CASE WHEN prescreen_status = 'FAILED' OR analysis_status = 'FAILED' THEN 1 ELSE 0 END) as failed_files,
            SUM(CASE WHEN prescreen_status = 'SKIPPED_EXCLUDED' OR analysis_status = 'SKIPPED_EXCLUDED' THEN 1 ELSE 0 END) as excluded_files,
            SUM(CASE WHEN prescreen_status = 'SKIPPED_EMPTY' THEN 1 ELSE 0 END) as empty_files,
            SUM(file_duration) as total_duration
        FROM file_tasks
        {where_sql}
        GROUP BY date, cam_index
        ORDER BY date, cam_index""",
        params,
    ).fetchall()

    from src.core.database import pending_reanalysis_groups
    pending_reanalysis = pending_reanalysis_groups(db.conn)
    render_tasks = db.get_all_render_tasks()

    fold = not show_all and dates is None and not only_failed and recent_days > 0
    recent = set(sorted({row["date"] for row in rows})[-recent_days:]) if fold else set()
    visible_items = []
    all_items: List[Dict[str, Any]] = []
    for r in rows:
        d = str(r["date"])
        cam = int(r["cam_index"])
        cam_text = _short_cam_name(camera_display_names, cam)
        total_f = int(r["total_files"] or 0)
        p_done = int(r["prescreen_done"] or 0)
        sus_cnt = int(r["suspicious_count"] or 0)
        a_done = int(r["analysis_done"] or 0)
        failed_f = int(r["failed_files"] or 0)
        excluded_f = int(r["excluded_files"] or 0)
        empty_f = int(r["empty_files"] or 0)
        dur_s = float(r["total_duration"] or 0.0)

        rt = render_tasks.get((d, cam), {})
        status = rt.get("status") or "PENDING"
        retry_pending = (d, cam) in pending_reanalysis
        is_failed = (status == "FAILED") or (failed_f > 0) or retry_pending
        if only_failed and not is_failed:
            continue
        visible = not fold or d in recent or status != "COMPLETED" or is_failed
        out_file = rt.get("output_file")
        has_out = None if out_file or status == "COMPLETED" else False
        actual_size_bytes = None
        if visible and out_file:
            try:
                actual_size_bytes = Path(out_file).stat().st_size
                has_out = True
            except FileNotFoundError:
                has_out = False
            except OSError as exc:
                logging.getLogger("homevlog").warning("无法读取交付文件属性 %s: %s", out_file, exc)
        db_size_bytes = rt.get("output_size_bytes")
        effective_size_bytes = actual_size_bytes if actual_size_bytes is not None else (
            int(db_size_bytes) if db_size_bytes is not None else None
        )
        vlog_dur_s = float(rt["vlog_duration_s"]) if rt.get("vlog_duration_s") is not None else None
        src_dur_recorded = float(rt["source_duration_s"]) if rt.get("source_duration_s") is not None else dur_s
        condensation_ratio = (
            round(src_dur_recorded / max(vlog_dur_s, 0.1), 2)
            if (vlog_dur_s is not None and vlog_dur_s > 0)
            else None
        )

        item = {
            "date": d,
            "cam_index": cam,
            "cam_name": cam_text,
            "total_files": total_f,
            "source_duration_s": round(dur_s, 2),
            "prescreen_done": p_done,
            "suspicious_count": sus_cnt,
            "analysis_done": a_done,
            "failed_files": failed_f,
            "excluded_files": excluded_f,
            "empty_files": empty_f,
            "render_status": status,
            "reanalysis_pending": retry_pending,
            "output_file": out_file,
            "output_exists": has_out,
            "output_size_bytes": effective_size_bytes,
            "output_size_mb": round(effective_size_bytes / (1024 * 1024), 2) if effective_size_bytes is not None else None,
            "vlog_duration_s": round(vlog_dur_s, 2) if vlog_dur_s is not None else None,
            "condensation_ratio": condensation_ratio,
            "delivered_at": rt.get("delivered_at"),
            "last_run_id": rt.get("last_run_id"),
            "max_clock_error_ticks": rt.get("max_clock_error_ticks"),
            "error_msg": rt.get("error_msg"),
        }
        all_items.append(item)
        if visible:
            visible_items.append(item)

    # Summary computed over all matching groups before compact recent-day folding
    summary = {
        "total_groups": len(all_items),
        "completed": sum(1 for x in all_items if x["render_status"] == "COMPLETED"),
        "failed": sum(1 for x in all_items if x["render_status"] == "FAILED" or x["failed_files"] > 0 or x["reanalysis_pending"]),
        "rendering": sum(1 for x in all_items if x["render_status"] == "RENDERING"),
        "pending": sum(1 for x in all_items if x["render_status"] not in ("COMPLETED", "FAILED", "RENDERING")),
        "archived_offline": sum(1 for x in all_items if x["render_status"] == "COMPLETED" and x["output_exists"] is False),
        "archive_unchecked": sum(1 for x in all_items if x["render_status"] == "COMPLETED" and x["output_exists"] is None),
        "total_files": sum(x["total_files"] for x in all_items),
        "total_source_hours": round(sum(x["source_duration_s"] for x in all_items) / 3600.0, 2),
        "total_output_gb": round(sum((x["output_size_bytes"] or 0) for x in all_items) / (1024 ** 3), 2),
    }

    hidden_completed_count = len(all_items) - len(visible_items)

    return {
        "summary": summary,
        "hidden_completed_count": hidden_completed_count,
        "filters": {
            "dates": dates or [],
            "cam_index": cam_index,
            "only_failed": only_failed,
            "show_all": show_all,
            "recent_days": recent_days,
        },
        "groups": visible_items,
    }


def print_status_table(
    db: Any,
    camera_display_names: Optional[Dict[int, str]] = None,
    *,
    dates: Optional[List[str]] = None,
    cam_index: Optional[int] = None,
    only_failed: bool = False,
    show_all: bool = False,
    recent_days: int = 14,
    as_json: bool = False,
) -> Dict[str, Any]:
    """展示当前数据库中日期/机位的归档任务处理进度与成片状态（支持筛选与 JSON 输出）。"""
    report = build_status_report(
        db,
        camera_display_names=camera_display_names,
        dates=dates,
        cam_index=cam_index,
        only_failed=only_failed,
        show_all=show_all,
        recent_days=recent_days,
    )

    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return report

    groups = report["groups"]
    summary = report["summary"]
    if not groups:
        if dates or cam_index is not None or only_failed:
            console.print("[yellow]当前筛选条件下没有匹配的归档任务记录。[/yellow]")
        else:
            console.print("[yellow]数据库中暂无任何监控切片任务记录。可运行 'uv run python main.py --scan' 扫描素材。[/yellow]")
        return report

    # 顶部宏观汇总条
    summary_parts = [
        f"归档组 [bold white]{summary['total_groups']}[/]",
        f"[bold green]已交付 {summary['completed']}[/]",
        f"[yellow]待处理 {summary['pending']}[/]",
    ]
    if summary["rendering"]:
        summary_parts.append(f"[cyan]渲染中 {summary['rendering']}[/]")
    if summary["failed"]:
        summary_parts.append(f"[bold red]失败 {summary['failed']}[/]")
    summary_parts.append(f"素材 [bold yellow]{summary['total_source_hours']:.1f}h[/] ({summary['total_files']} 切片)")
    if summary["total_output_gb"] > 0:
        summary_parts.append(f"已知成片 [magenta]{summary['total_output_gb']:.2f} GiB[/]")
    console.print("📋 " + " | ".join(summary_parts))

    table = Table(
        title="[bold cyan]📋 HomeVlog 素材归档与处理进度总览[/bold cyan]",
        border_style="dim",
        expand=False,
    )
    for header, justify, style in (
        ("序号", "center", "dim"), ("归档日期", "center", "bold yellow"),
        ("监控机位", "center", "green"), ("切片数", "right", "cyan"),
        ("素材时长", "right", "yellow"), ("预筛选进度", "center", "white"),
        ("AI精析进度", "center", "white"), ("成片状态", "center", None),
        ("成片体积/时长", "right", "magenta"),
    ):
        table.add_column(header, justify=justify, style=style, no_wrap=True)

    failures: List[str] = []
    for idx, item in enumerate(groups, 1):
        d = item["date"]
        cam_text = item["cam_name"]
        total_f = item["total_files"]
        dur_h = item["source_duration_s"] / 3600.0

        p_done = item["prescreen_done"]
        p_pct = int(p_done / total_f * 100) if total_f else 0
        p_str = f"{p_done}/{total_f} ({p_pct}%)"

        sus_cnt = item["suspicious_count"]
        a_done = item["analysis_done"]
        if sus_cnt == 0:
            a_str = "[dim]0 疑点 (纯静态)[/dim]"
        else:
            a_str = f"{a_done}/{sus_cnt} ({int(a_done / sus_cnt * 100)}%)"

        status = item["render_status"]
        has_out = item["output_exists"]
        out_mb = item["output_size_mb"]
        vlog_s = item["vlog_duration_s"]
        error_msg = item["error_msg"]

        dur_suffix = f" ({vlog_s / 60:.1f}m)" if vlog_s else ""
        if status == "FAILED":
            st_text = "[bold red]✖ 渲染失败[/bold red]"
            sz_text = "-"
            if error_msg:
                failures.append(f"{d} · {cam_text}: {error_msg}")
        elif item["reanalysis_pending"]:
            st_text = "[yellow]重析未完成[/yellow]"
            sz_text = "-"
        elif has_out is None and status == "COMPLETED":
            st_text = "[green]✔ 已渲染[/green]"
            sz_text = "[yellow]文件状态未知[/yellow]"
        elif has_out:
            st_text = "[bold green]✔ 已就绪[/bold green]"
            sz_text = f"{out_mb:.1f} MB{dur_suffix}" if out_mb is not None else "-"
        elif status == "COMPLETED":
            st_text = "[green]✔ 已渲染[/green]"
            if out_mb is not None:
                sz_text = f"[dim]{out_mb:.1f} MB{dur_suffix} · 已归档[/dim]"
            else:
                sz_text = "[dim]已归档/已移走[/dim]" if item["output_file"] else "[dim]未知路径[/dim]"
        elif status == "RENDERING":
            st_text = "[cyan]⚙ 渲染中[/cyan]"
            sz_text = "-"
        else:
            st_text = "[yellow]⏳ 待处理[/yellow]"
            sz_text = "-"

        if item["failed_files"] > 0 and status != "FAILED":
            failures.append(f"{d} · {cam_text}: 存在 {item['failed_files']} 个 FAILED 切片")

        table.add_row(str(idx), str(d), cam_text, str(total_f), f"{dur_h:.2f} 小时", p_str, a_str, st_text, sz_text)

    console.print(table)
    hidden = report["hidden_completed_count"]
    if hidden > 0:
        console.print(
            f"[dim]ℹ 已折叠 {hidden} 条更早的已完成记录（默认仅展开失败/待处理及最近 {recent_days} 天）。"
            "使用 --all 查看全量，或配合 --days / --date-range / --cam / --failed 精确筛选。[/dim]"
        )
    if failures:
        print_error_summary(failures)
    return report


def build_dry_run_plan(
    db: Any,
    *,
    groups: List[Tuple[str, int]],
    camera_display_names: Optional[Dict[int, str]] = None,
    skip_render: bool = False,
    force_render: bool = False,
    reanalyze: bool = False,
) -> Dict[str, Any]:
    """Compute a strictly read-only execution plan for the selected (date, cam) groups."""
    render_tasks = db.get_all_render_tasks()
    blockers = db.reanalysis_blockers(groups, force_render) if reanalyze else set()
    plan_items: List[Dict[str, Any]] = []
    action_counts: Dict[str, int] = {}
    total_files = 0
    total_duration_s = 0.0

    for d, cam in groups:
        row = db.conn.execute(
            """SELECT
                COUNT(*) as total_files,
                SUM(CASE WHEN prescreen_status = 'PENDING' THEN 1 ELSE 0 END) as prescreen_pending,
                SUM(CASE WHEN prescreen_status = 'SUSPICIOUS' AND analysis_status = 'PENDING' THEN 1 ELSE 0 END) as analysis_pending,
                SUM(CASE WHEN prescreen_status = 'FAILED' OR analysis_status = 'FAILED' THEN 1 ELSE 0 END) as failed_files,
                SUM(file_duration) as total_duration
            FROM file_tasks
            WHERE date = ? AND cam_index = ?""",
            (d, cam),
        ).fetchone()
        n_files = int(row["total_files"] or 0) if row else 0
        p_pending = int(row["prescreen_pending"] or 0) if row else 0
        a_pending = int(row["analysis_pending"] or 0) if row else 0
        failed_f = int(row["failed_files"] or 0) if row else 0
        dur_s = float(row["total_duration"] or 0.0) if row else 0.0

        rt = render_tasks.get((d, cam), {})
        r_status = rt.get("status") or "PENDING"
        is_completed = r_status == "COMPLETED"

        if blockers:
            action = "REQUIRES_FORCE_RENDER" if (d, cam) in blockers else "BATCH_BLOCKED"
        elif is_completed and not force_render and not reanalyze:
            action = "SKIP_COMPLETED"
        elif reanalyze:
            action = "REANALYZE_ONLY" if skip_render else "REANALYZE_AND_RENDER"
        elif skip_render:
            action = "ANALYZE_ONLY"
        elif r_status == "FAILED" or failed_f > 0:
            action = "RETRY_FAILED"
        elif p_pending == 0 and a_pending == 0:
            action = "RENDER_ONLY"
        else:
            action = "ANALYZE_AND_RENDER"

        cam_text = _short_cam_name(camera_display_names, cam)

        action_counts[action] = action_counts.get(action, 0) + 1
        total_files += n_files
        total_duration_s += dur_s
        plan_items.append({
            "date": str(d),
            "cam_index": int(cam),
            "cam_name": cam_text,
            "action": action,
            "render_status": r_status,
            "total_files": n_files,
            "prescreen_pending": p_pending,
            "analysis_pending": a_pending,
            "failed_files": failed_f,
            "source_duration_s": round(dur_s, 2),
        })

    return {
        "read_only": True,
        "total_groups": len(plan_items),
        "total_files": total_files,
        "total_source_hours": round(total_duration_s / 3600.0, 2),
        "action_counts": action_counts,
        "groups": plan_items,
    }


def print_dry_run_plan(
    plan: Dict[str, Any],
    *,
    stage: str = "all",
    skip_render: bool = False,
    dashboard_enabled: bool = True,
    as_json: bool = False,
) -> None:
    """Render dry-run preview panel & per-group action table (or JSON)."""
    if as_json:
        payload = {
            **plan,
            "stage": stage,
            "skip_render": skip_render,
            "dashboard_enabled": dashboard_enabled,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
        return

    action_labels = {
        "REQUIRES_FORCE_RENDER": "[red]已交付，重析需要 --force-render（整批停止）[/red]",
        "BATCH_BLOCKED": "[yellow]整批停止，未执行[/yellow]",
        "SKIP_COMPLETED": "[cyan]跳过（已交付）[/cyan]",
        "RENDER_ONLY": "[green]仅渲染（分析已就绪）[/green]",
        "ANALYZE_AND_RENDER": "[yellow]分析 + 渲染[/yellow]",
        "ANALYZE_ONLY": "[yellow]仅分析（跳过渲染）[/yellow]",
        "RETRY_FAILED": "[bold red]重试失败任务[/bold red]",
        "REANALYZE_AND_RENDER": "[magenta]重析 + 渲染[/magenta]",
        "REANALYZE_ONLY": "[magenta]仅重析[/magenta]",
    }
    counts = plan.get("action_counts", {})
    breakdown = " | ".join(
        f"{action_labels.get(k, k)}: [bold]{v}[/]"
        for k, v in counts.items()
    ) or "[dim]无待执行组[/dim]"

    summary_grid = _kv_grid()
    summary_grid.add_row("🎯 规划执行组:", f"共 [bold yellow]{plan['total_groups']}[/] 个日期机位组 (只读模式，未扫描/未写入数据库)")
    summary_grid.add_row("📌 动作分布:", breakdown)
    summary_grid.add_row("⚙️ 执行阶段:", f"[bold magenta]{stage.upper()}[/] (跳过渲染: {skip_render})")
    summary_grid.add_row("🖥️ 终端显示:", "实时仪表盘 (Live TUI)" if dashboard_enabled else "无头流式心跳 (Plain Text)")
    summary_grid.add_row("📊 涉及素材:", f"[bold green]{plan['total_files']}[/] 个切片 (总计 [bold yellow]{plan['total_source_hours']:.2f}[/] 小时)")

    renderables: List[Any] = [summary_grid]
    groups = plan.get("groups", [])
    if groups:
        actionable = [item for item in groups if item["action"] != "SKIP_COMPLETED"]
        skipped_items = [item for item in groups if item["action"] == "SKIP_COMPLETED"]
        if actionable:
            detail_table = Table(border_style="dim", show_header=True, header_style="bold cyan")
            detail_table.add_column("日期", justify="center", style="yellow")
            detail_table.add_column("机位", justify="center", style="green")
            detail_table.add_column("切片", justify="right", style="cyan")
            detail_table.add_column("待粗筛/待精析", justify="center")
            detail_table.add_column("计划动作", justify="left")
            max_rows = 30
            for item in actionable[:max_rows]:
                detail_table.add_row(
                    item["date"],
                    item["cam_name"],
                    str(item["total_files"]),
                    f"{item['prescreen_pending']}/{item['analysis_pending']}",
                    action_labels.get(item["action"], item["action"]),
                )
            renderables.append(detail_table)
            if len(actionable) > max_rows:
                renderables.append(Text(f"… 其余 {len(actionable) - max_rows} 个待执行组已省略（可加 --json 查看完整计划）", style="dim"))
        if skipped_items:
            s_dates = sorted({str(item["date"]) for item in skipped_items})
            span_str = _format_date_span((s_dates[0], s_dates[-1])) if s_dates else ""
            renderables.append(Text(f"ℹ 另有 {len(skipped_items)} 个已交付归档组将跳过{span_str}（加 --json 可查看全量明细）", style="dim"))

    panel = Panel(
        Group(*renderables),
        title="[bold blue]🔍 HomeVlog 只读规划预览 (Dry Run)[/bold blue]",
        border_style="bright_blue",
        padding=(1, 2),
    )
    console.print(panel)


def print_error_summary(errors: List[str]) -> None:
    """输出醒目的失败警示卡片。"""
    if not errors:
        return

    text = Text()
    for idx, err in enumerate(errors, 1):
        text.append(f" {idx}. {err}\n", style="bold red")

    panel = Panel(
        text,
        title=f"[bold red]⚠️ 运行告警与异常报告 (共 {len(errors)} 项)[/bold red]",
        border_style="red",
        padding=(1, 2),
    )
    console.print(panel)


def print_scan_results(
    groups: List[Tuple[str, int]],
    camera_display_names: Optional[Dict[int, str]] = None,
    group_stats: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
    *,
    recent_days: int = 14,
) -> None:
    """以整洁的表格展示扫描出来的日期与机位组合（历史已就绪组超量时自动折叠）。"""
    has_stats = bool(group_stats)
    visible_groups = groups
    hidden_count = 0
    if has_stats and group_stats and len(groups) > 20:
        recent = set(sorted({d for d, _ in groups})[-recent_days:])
        visible_groups = [
            (d, cam) for d, cam in groups
            if d in recent or "已就绪" not in str(group_stats.get((d, cam), {}).get("status_tag", ""))
        ]
        hidden_count = len(groups) - len(visible_groups)

    table = Table(title="[bold cyan]🔍 监控素材归档组扫描结果[/bold cyan]", border_style="dim")
    table.add_column("序号", justify="center", style="dim", width=6)
    table.add_column("归档日期 (Date)", justify="center", style="bold yellow")
    table.add_column("监控机位 (Camera)", justify="center", style="bold green")

    if has_stats:
        table.add_column("切片数量", justify="right", style="cyan")
        table.add_column("素材时长", justify="right", style="yellow")
        table.add_column("处理状态", justify="center", style="magenta")

    for idx, (date, cam) in enumerate(visible_groups, 1):
        cam_text = camera_display_names.get(cam, f"Cam {cam}") if camera_display_names else f"Cam {cam}"
        if has_stats and group_stats and (date, cam) in group_stats:
            st = group_stats[(date, cam)]
            n_f = str(st.get("total_files", "-"))
            dur_str = f"{st.get('duration_s', 0)/3600:.2f} 小时" if "duration_s" in st else "-"
            status_str = st.get("status_tag", "[yellow]待处理[/yellow]")
            table.add_row(str(idx), str(date), cam_text, n_f, dur_str, status_str)
        else:
            table.add_row(str(idx), str(date), cam_text)

    console.print(table)
    if hidden_count > 0:
        console.print(
            f"[dim]ℹ 已折叠 {hidden_count} 个更早的已就绪归档组（默认展示待处理及最近 {recent_days} 天）。"
            "使用 --status --all 可查看全量归档记录。[/dim]"
        )


class PlainProgressTracker:
    """针对无头环境 (--no-tui / CI / 管道重定向) 的流式单行心跳进度汇报器。"""

    def __init__(
        self,
        date: str,
        cam_index: int,
        total_files: int,
        interval_s: float = 12.0,
        cam_name: str | None = None,
        batch_progress: str | None = None,
    ):
        self.date = date
        self.cam_index = cam_index
        self.cam_name = cam_name or f"Cam {cam_index}"
        self.batch_progress = batch_progress
        self.total_files = max(1, total_files)
        self.interval_s = interval_s
        self._last_report = 0.0
        self._start_time = time.monotonic()
        self._lock = threading.Lock()

    def heartbeat(
        self,
        prescreen_done: int,
        prescreen_total: int,
        analysis_done: int,
        analysis_total: int,
        render_done: int,
        render_total: int,
        force: bool = False,
        detail: str = "",
    ) -> None:
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._last_report) < self.interval_s:
                return
            self._last_report = now
            elapsed = int(now - self._start_time)
            m, s = divmod(elapsed, 60)

            p_pct = int((prescreen_done / max(1, prescreen_total)) * 100)
            a_pct = int((analysis_done / max(1, analysis_total)) * 100) if analysis_total > 0 else 0
            r_pct = int((render_done / max(1, render_total)) * 100) if render_total > 0 else 0

            now_str = time.strftime("%H:%M:%S")
            progress_prefix = f"{self.batch_progress} " if self.batch_progress else ""
            render_progress = "" if detail else f"③渲染: {render_done}/{render_total} ({r_pct}%) | "
            line = (
                f"[{now_str}] [HomeVlog {progress_prefix}{self.date} | 机位 {self.cam_name}] "
                f"①粗筛: {prescreen_done}/{prescreen_total} ({p_pct}%) | "
                f"②精析: {analysis_done}/{analysis_total} ({a_pct}%) | "
                f"{render_progress}"
                f"耗时: {m:02d}:{s:02d}"
            )
            console.print(Text(line + (" | " + detail if detail else ""), style="dim"))


class PipelineDashboard:
    """
    终极多任务终端动态仪表盘 (Unified Multi-Stage Terminal Dashboard).

    集成：
    - 三阶段进度管理 (Prescreen, Analysis, Render) 与实时吞吐/ETA 估算
    - 多并发渲染 Worker 活跃批次同步追踪
    - 队列积压水位实时监视
    - 异构调度器硬件状态徽标 (QSV 独占 / NVDEC 协同 / 渲染抢占)
    - VRAM 显存实时监控指示
    - 活跃事件与告警滚动追踪
    - 非 TTY / 无头环境的流式心跳优雅降级 (PlainProgressTracker)
    """

    def __init__(
        self,
        date: str,
        cam_index: int,
        total_prescreen: int = 0,
        render_enabled: bool = True,
        enabled: bool = True,
        cam_name: str | None = None,
        batch_progress: str | None = None,
    ):
        self.date = date
        self.cam_index = cam_index
        self.cam_name = cam_name or f"Cam {cam_index}"
        self.batch_progress = batch_progress
        self.render_enabled = render_enabled
        self.enabled = enabled and is_interactive_terminal()

        self._lock = threading.Lock()
        self._start_time = time.monotonic()

        # 状态指标与工序追踪
        self.total_files = max(1, total_prescreen)
        self.prescreen_done = 0
        self.prescreen_total = total_prescreen
        self.analysis_done = 0
        self.analysis_cached = 0
        self.analysis_total = 0
        self.render_done = 0
        self.render_total = 0

        self.last_prescreen_speed = ""
        self.last_analysis_speed = ""
        self.last_render_speed = ""

        self.prescreen_queue_size = 0
        self.analysis_queue_size = 0
        self.render_queue_size = 0
        self.scheduler_state = "NORMAL_DECOUPLED"
        self.active_nv_decoders = 0
        self.max_nv_decoders = 1

        self.recent_alerts: List[str] = []

        # 无头/非交互环境流式汇报器
        self.tracker: Optional[PlainProgressTracker] = (
            PlainProgressTracker(
                date, cam_index, self.total_files,
                cam_name=self.cam_name, batch_progress=self.batch_progress,
            )
            if not self.enabled else None
        )

        # 视图刷新节流与脉冲定时器
        self._cached_view: Optional[Panel] = None
        self._last_view_build = 0.0
        self._view_min_interval = 0.12
        self._pulse_stop = threading.Event()
        self._pulse_thread: Optional[threading.Thread] = None

        self.observation = current_run.get()
        self._paint_lock = threading.RLock()
        self._memory_at = float("-inf")
        self._memory = None
        self._alert_counts = {}
        self.live: Optional[Live] = None
        if self.enabled:
            try:
                self._cached_view = self._generate_view()
                self.live = Live(self._cached_view, console=console, auto_refresh=False, transient=False)
            except Exception as exc:
                self._fallback(exc)

    def _fallback(self, exc):
        from src.core.utils import unregister_dashboard
        live, self.live = self.live, None
        self.enabled = False
        unregister_dashboard()
        self.tracker = PlainProgressTracker(
            self.date, self.cam_index, self.total_files,
            cam_name=self.cam_name, batch_progress=self.batch_progress,
        )
        if live:
            try:
                live.stop()
            except Exception as stop_exc:
                logging.getLogger("homevlog").debug("Live cleanup failed: %s", stop_exc)
        logging.getLogger("homevlog").warning("TUI unavailable (%s); using plain progress", type(exc).__name__,
                                               extra={"event": "tui_fallback"})

    def start(self) -> None:
        self._pulse_stop.clear()
        if self.live:
            try:
                self.live.start()
            except Exception as exc:
                self._fallback(exc)
        self.update_view(force=True)
        self._pulse_thread = threading.Thread(target=self._pulse_loop, daemon=True)
        self._pulse_thread.start()

    def stop(self) -> None:
        self._pulse_stop.set()
        if self._pulse_thread:
            self._pulse_thread.join(timeout=1.0)
            self._pulse_thread = None
        self.update_view(force=True)
        if self.live:
            try:
                self.live.stop()
            except Exception as exc:
                self._fallback(exc)
                self.update_view(force=True)
            self.live = None

    def _pulse_loop(self) -> None:
        """周期性强制重建视图或发送无头心跳。"""
        while not self._pulse_stop.wait(0.5 if self.enabled else 10.0):
            self.update_view(force=self.enabled)

    def update_prescreen(self, completed: int, total: Optional[int] = None, latest_file: str = "", speed_str: str = "") -> None:
        """更新预筛阶段进度。"""
        with self._lock:
            self.prescreen_done = completed
            if total is not None:
                self.prescreen_total = total
                self.total_files = max(self.total_files, total)
            if speed_str:
                self.last_prescreen_speed = speed_str
        self.update_view()

    def update_analysis(self, completed: int, total: Optional[int] = None, latest_file: str = "", speed_str: str = "") -> None:
        """更新精析阶段进度。"""
        with self._lock:
            self.analysis_done = completed
            if total is not None:
                self.analysis_total = total
            if speed_str:
                self.last_analysis_speed = speed_str
        self.update_view()

    def update_render(self, completed: int, total: Optional[int] = None, latest_batch: str = "", speed_str: str = "") -> None:
        """更新渲染阶段进度。"""
        if not self.render_enabled:
            return
        with self._lock:
            self.render_done = completed
            if total is not None:
                self.render_total = total
            if speed_str:
                self.last_render_speed = speed_str
        self.update_view()

    def set_queue_status(self, prescreen_q: int, analysis_q: int, render_q: int) -> None:
        """更新当前积压队列水位。"""
        with self._lock:
            self.prescreen_queue_size = prescreen_q
            self.analysis_queue_size = analysis_q
            self.render_queue_size = render_q
        self.update_view()

    def set_scheduler_state(self, state: str, active_nv: int = 0, max_nv: int = 1) -> None:
        """更新工作窃取调度器的硬件协同状态。"""
        with self._lock:
            self.scheduler_state = state
            self.active_nv_decoders = active_nv
            self.max_nv_decoders = max_nv
        self.update_view()

    def add_alert(self, message: str, key=None) -> None:
        with self._lock:
            key = key or message
            self._alert_counts[key] = (self._alert_counts.get(key, (0, ""))[0] + 1, message)
            item = self._alert_counts.pop(key)
            self._alert_counts[key] = item
            if len(self._alert_counts) > 3:
                del self._alert_counts[next(iter(self._alert_counts))]
            self.recent_alerts = [f"{msg} ×{n}" if n > 1 else msg for n, msg in self._alert_counts.values()]
        self.update_view()

    @staticmethod
    def _format_eta(done: int, total: int, elapsed_s: float) -> str:
        if done <= 0 or total <= done or elapsed_s < 3.0:
            return ""
        rate = done / elapsed_s
        if rate <= 0:
            return ""
        rem = int((total - done) / rate)
        if rem >= 3600:
            return f"预计剩余 {rem // 3600}h{(rem % 3600) // 60:02d}m"
        return f"预计剩余 {rem // 60:02d}:{rem % 60:02d}"

    def _status(self):
        run = self.observation
        counts, active = run.snapshot() if run else ({}, [])
        phase = run.phase if run else "流水处理"
        ready = sum(counts.get(key, 0) for key in ("encoded", "reused", "ready")) if run else self.render_done
        batch_text = (f"就绪 {ready} 批 · 编码 {counts.get('encoded', 0)} · 复用 {counts.get('reused', 0)}"
                      f" · 跳过 {counts.get('skipped', 0)} · 失败 {counts.get('failed', 0)}")
        detail = ""
        active_lines: List[str] = []
        if phase in ("已取消", "失败"):
            detail = f"本轮确认保留 {ready} 批，可续跑"
        elif active and phase in ("流水处理", "渲染收尾中"):
            now = time.monotonic()
            for idx, item in active[:3]:
                line = f"批次 {idx} · {item['worker']} · 执行 {int(now - item['started'])} 秒"
                if item.get("note"):
                    line += f" · {item['note']}"
                if "progress_at" in item:
                    line += f" · 第 {item['frames']} 帧，{int(now - item['progress_at'])} 秒前推进"
                active_lines.append(line)
            detail = active_lines[0]
        return phase, counts, batch_text, detail, active_lines

    def update_view(self, force: bool = False) -> None:
        if not self._paint_lock.acquire(blocking=force):
            return
        try:
            if self.live:
                now = time.monotonic()
                if not force and now - self._last_view_build < self._view_min_interval:
                    return
                try:
                    self._cached_view = self._generate_view()
                    self.live.update(self._cached_view, refresh=True)
                    self._last_view_build = now
                    return
                except Exception as exc:
                    self._fallback(exc)
                    force = True
            if self.tracker:
                if not force and time.monotonic() - self.tracker._last_report < self.tracker.interval_s:
                    return
                phase, _, batches, detail, _ = self._status()
                if force and self.observation:
                    detail = (detail + " · " if detail else "") + "run_id=" + self.observation.identity["run_id"]
                self.tracker.heartbeat(self.prescreen_done, self.prescreen_total, self.analysis_done,
                                       self.analysis_total, self.render_done, self.render_total, force=force,
                                       detail=" | ".join(filter(None, (phase, batches if self.render_enabled else "", detail))))

        finally:
            self._paint_lock.release()

    def _generate_view(self) -> Panel:
        with self._lock:
            phase, counts, batches, detail, active_lines = self._status()
            wide = console.width >= 100
            elapsed_f = max(0.0, time.monotonic() - self._start_time)
            elapsed = int(elapsed_f)
            batch_prefix = f"{self.batch_progress}   " if self.batch_progress else ""
            header = Text(
                f"{batch_prefix}日期: {self.date}   机位: {self.cam_name}   {phase}   {elapsed//60:02d}:{elapsed%60:02d}",
                style="bold cyan",
            )
            rows = Table.grid(padding=(0, 2))
            rows.add_column(no_wrap=True)
            rows.add_column()
            prescreen_text = f"{self.prescreen_done}/{self.prescreen_total} 个源文件"
            if self.last_prescreen_speed:
                prescreen_text += f" · {self.last_prescreen_speed}"
            if wide and phase == "流水处理" and self.prescreen_done < self.prescreen_total:
                eta = self._format_eta(self.prescreen_done, self.prescreen_total, elapsed_f)
                if eta:
                    prescreen_text += f" · {eta}"
            rows.add_row("粗筛", prescreen_text)
            analysis = f"已处理 {self.analysis_done}/{self.analysis_total} 个已发现文件" if self.analysis_total else "暂无待析文件"
            if self.analysis_cached:
                analysis += f" · 沿用 {self.analysis_cached} 个已有结果"
            if self.last_analysis_speed:
                analysis += f" · {self.last_analysis_speed}"
            rows.add_row("精析", analysis)
            if self.render_enabled:
                render_row = batches
                if self.last_render_speed:
                    render_row += f" · {self.last_render_speed}"
                rows.add_row("批次渲染", render_row)
                if phase in ("流水处理", "渲染收尾中"):
                    sched_text = f"排队 {counts.get('queued', 0) + counts.get('retry', 0)} · 执行 {counts.get('running', 0)}"
                    if wide and self.render_total > 0 and self.render_done < self.render_total:
                        r_eta = self._format_eta(self.render_done, self.render_total, elapsed_f)
                        if r_eta:
                            sched_text += f" · {r_eta}"
                    rows.add_row("调度", sched_text)
                gates = ("最终拼接中", "时钟校验与元数据生成中", "交付提交中", "已交付")
                if phase in gates:
                    for i, label in enumerate(("最终拼接", "时钟与元数据", "交付提交")):
                        rows.add_row(label, ("完成" if i < gates.index(phase) else "进行中" if i == gates.index(phase) else "待开始"))
            elements = [header, rows]
            if wide and phase in ("流水处理", "渲染收尾中"):
                now = time.monotonic()
                if now - self._memory_at >= 2:
                    from src.hardware.scheduler import get_nv_vram_info
                    self._memory = get_nv_vram_info()
                    self._memory_at = now
                memory = f"   NVIDIA 0 整卡显存 {self._memory['used_mb']}/{self._memory['total_mb']} MiB" if self._memory else ""
                sched_labels = {
                    "NORMAL_DECOUPLED": "独立调度",
                    "COOPERATIVE_BURST": "协同突发",
                    "COOPERATIVE_RENDER_COEXIST": "协同共存",
                    "RENDER_PREEMPTION_YIELD": "渲染让步",
                }
                sched_display = sched_labels.get(self.scheduler_state, self.scheduler_state)
                elements.append(Text(f"粗筛队列 {self.prescreen_queue_size}   精析队列 {self.analysis_queue_size}"
                                     f"   NV 解码 {self.active_nv_decoders}/{self.max_nv_decoders}   {sched_display}{memory}", style="dim"))
            if active_lines:
                shown = active_lines if wide else active_lines[:1]
                for idx_line, line in enumerate(shown):
                    elements.append(Text(line, style="bold" if idx_line == 0 else "cyan"))
            elif detail:
                elements.append(Text(detail, style="bold"))
            if self.observation and phase in ("已交付", "失败", "已取消", "分析完成"):
                elements.append(Text("run_id=" + self.observation.identity["run_id"], style="dim"))
            for alert in self.recent_alerts:
                elements.append(Text(alert, style="yellow"))
            return Panel(Group(*elements), title="HomeVlog", border_style="blue")
