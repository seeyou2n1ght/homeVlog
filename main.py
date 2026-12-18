"""HomeVlog — 家庭监控素材智能浓缩与异构渲染系统.

Usage:
  uv run python main.py                       # 完整流水线 (自动扫描全量未处理素材并运行)
  uv run python main.py --doctor [--json]     # 系统与硬件就绪体检 (FFmpeg/CUDA/显存/NAS/模型)
  uv run python main.py --status [--all]      # 查看归档处理进度 (支持 --days/--cam/--failed/--json)
  uv run python main.py --scan                # 仅执行素材目录扫描入库
  uv run python main.py --date 2026-03-20     # 处理指定日期 (支持 20260320 或 2026-03-20)
  uv run python main.py --date-range 20260320..20260324 # 批量处理日期范围
  uv run python main.py --days 3 --cam baby_room        # 按最近天数与机位别名处理
  uv run python main.py --failed [--no-scan]  # 仅重跑失败的日期机位组（可跳过启动扫描）
  uv run python main.py --no-scan             # 跳过目录扫描，直接基于任务库已有记录执行
  uv run python main.py --no-render           # 仅执行预筛选与 AI 精析，跳过渲染
  uv run python main.py --dry-run [--json]    # 只读规划预览模式，不写入数据库也不转码
  uv run python main.py --exclude PATH        # 将损坏原片标记为 SKIPPED_EXCLUDED
  uv run python main.py --migrate-root OLD NEW          # 迁移任务库中的源目录路径前缀
  uv run python main.py --no-tui              # 禁用交互式仪表盘，使用流式心跳日志
"""

import json
import logging
import shutil
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

if __name__ == "__main__":
    _quiet_boot_flags = {"--json", "--status", "--doctor", "--dry-run", "-h", "--help"}
    if not any(flag in sys.argv for flag in _quiet_boot_flags):
        print("HomeVlog 正在加载配置和运行环境…", flush=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.core.utils import (
    setup_logging,
    load_config,
    cleanup_temp_artifacts,
    get_input_dirs,
    check_disk_space,
    check_input_storage,
)
from src.hardware.lifecycle import cleanup_resources
from src.hardware.scheduler import reset_semaphores
from src.pipeline import (
    execute_date_cam_groups,
    filter_failed_groups,
    process_date_cam,
    run_pipeline,
)
from src.hardware.ffmpeg import FFmpegProcessRegistry, MediaTerminationUnconfirmed
from src.stages.companion import build_batch_summary_item
from src.core.database import VlogDatabase
from src.stages.scanner import (
    ScanResult,
    filter_input_dirs_for_camera,
    get_date_cam_groups,
    resolve_camera_ui_name,
    scan_directory,
)
from src.ui import (
    build_arg_parser,
    resolve_cli_dates,
    resolve_cli_camera,
    print_doctor_report,
    print_status_table,
    empty_status_report,
    empty_dry_run_plan,
    build_dry_run_plan,
    print_dry_run_plan,
    print_scan_results,
    print_batch_startup_banner,
    print_batch_summary_table,
    console,
)

logger = setup_logging()


def _validate_cli_combinations(parser, args) -> None:
    """Reject ambiguous or contradictory CLI mode combinations before touching the database."""
    standalone_modes = [
        flag for flag, active in (
            ("--doctor", bool(args.doctor)),
            ("--status", bool(args.status)),
            ("--exclude", bool(args.exclude)),
            ("--migrate-root", bool(args.migrate_root)),
            ("--scan", bool(args.scan)),
        )
        if active
    ]
    if args.show_all and not args.status:
        parser.error("--all 需要与 --status 一起使用")
    if args.as_json and not any((args.status, args.dry_run, args.doctor, args.exclude, args.migrate_root)):
        parser.error("--json 需要指定支持 JSON 输出的命令")
    if args.cam is not None and not str(args.cam).strip():
        parser.error("机位标识不能为空")
    if len(standalone_modes) > 1:
        parser.error(f"参数冲突：{' 与 '.join(standalone_modes)} 不能同时使用")
    if args.dry_run and standalone_modes:
        parser.error(f"参数冲突：--dry-run 不能与 {standalone_modes[0]} 同时使用（--dry-run 仅用于预览流水线执行计划）")
    if args.reanalyze and any((args.doctor, args.status, args.exclude, args.migrate_root, args.scan)):
        parser.error(f"参数冲突：--reanalyze 不能与 {standalone_modes[0]} 同时使用")
    if args.no_scan and args.scan:
        parser.error("参数冲突：--no-scan 不能与 --scan 同时使用")
    if args.clean_temp and any((args.status, args.exclude, args.migrate_root)):
        conflict = next(f for f in standalone_modes if f in ("--status", "--exclude", "--migrate-root"))
        parser.error(f"参数冲突：--clean-temp 不能与 {conflict} 同时使用")


def _resolve_cam_or_exit(cam_spec, db, config) -> int | None:
    if cam_spec is None:
        return None
    try:
        return resolve_cli_camera(cam_spec, db=db, config=config)
    except ValueError as exc:
        console.print(f"[bold red]参数错误:[/] {exc}")
        sys.exit(1)


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


def _build_camera_display_map(db, groups, config, input_dirs) -> dict[int, str]:
    cam_map: dict[int, str] = {}
    for d, cam in groups:
        if cam not in cam_map:
            sample = db.first_source_path(d, cam)
            s_dir = str(Path(sample).parent) if sample else (input_dirs[0] if input_dirs else "")
            cam_map[cam] = resolve_camera_ui_name(s_dir, cam_index=cam, config=config)
    return cam_map


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    _validate_cli_combinations(parser, args)

    has_run_intent = bool(
        args.date or args.date_range or args.days is not None or args.scan
        or args.status or args.reanalyze or args.failed or args.force_render
        or args.no_scan
    )
    is_read_only = bool(args.doctor or args.status or args.dry_run)

    # Read-only commands without --config skip media cleanup enforcement;
    # mutating commands and --config always require confirmed cleanup.
    if args.config or not is_read_only:
        try:
            FFmpegProcessRegistry.require_cleanups()
        except MediaTerminationUnconfirmed as exc:
            console.print(f"[red]流水线提前停止: MEDIA_TERMINATION_UNCONFIRMED: {exc}[/red]")
            sys.exit(1)

    if args.debug:
        setup_logging(level_override=logging.DEBUG)

    config = load_config(args.config, reload=True)
    if args.config:
        reset_semaphores()

    if getattr(args, "skip_corrupt", False):
        config.setdefault("recovery", {})["skip_corrupt"] = True
    log_path = next((h.baseFilename for h in logger.handlers
                     if getattr(h, "homevlog_role", None) == "run"), "logs/runs")
    if not args.as_json and not is_read_only:
        from rich.text import Text
        console.print(Text(f"运行日志: {log_path}", style="dim"))

    # 1. 独立系统与硬件就绪体检 (--doctor)
    if args.doctor:
        doctor_kwargs: dict = {"as_json": True} if args.as_json else {}
        if args.input_dir:
            doctor_kwargs["input_dirs"] = args.input_dir
        doctor_ok = print_doctor_report(console, **doctor_kwargs)
        if not doctor_ok:
            sys.exit(1)
        return

    # 输入目录解析（传入 --input-dir 时覆盖 settings.yaml 配置，支持多次指定）
    if args.input_dir:
        input_dirs = args.input_dir
    else:
        input_dirs = get_input_dirs(config)

    dashboard_enabled = not args.no_tui
    skip_render = args.no_render or args.stage == "analyze"

    # 日期参数统一前置解析（区分“未指定日期=None”与显式日期集合）
    has_date_filter = bool(args.date or args.date_range or args.days is not None)
    target_dates = []
    try:
        target_dates = resolve_cli_dates(args)
    except ValueError as e:
        console.print(f"[bold red]参数错误:[/] {e}")
        sys.exit(1)
    date_filter: list[str] | None = target_dates if has_date_filter else None

    # 2. 维护操作：手动排除损坏原片 (--exclude)
    if args.exclude:
        with VlogDatabase() as db:
            task = db.get_file_task(args.exclude)
            if task is None:
                if args.as_json:
                    _print_json({"excluded": False, "filepath": args.exclude, "error": "not_found"})
                else:
                    console.print(f"[bold red]未在任务库中找到指定原片:[/] {args.exclude}")
                sys.exit(1)
            from src.core.process_lock import workspace_lease
            from src.stages import renderer
            with workspace_lease(renderer.TEMP_DIR):
                db.exclude_file_task(args.exclude, reason=args.exclude_reason)
            if args.as_json:
                _print_json({
                    "excluded": True, "filepath": args.exclude,
                    "date": task["date"], "cam_index": task["cam_index"], "reason": args.exclude_reason,
                })
            else:
                console.print(
                    f"[bold green]✔ 已标记排除:[/] {args.exclude} "
                    f"(日期 {task['date']}, 机位 {task['cam_index']}, 原因: {args.exclude_reason})"
                )
        return

    # 3. 维护操作：批量迁移源目录路径前缀 (--migrate-root OLD NEW)
    if args.migrate_root:
        old_prefix, new_prefix = args.migrate_root
        with VlogDatabase() as db:
            from src.core.process_lock import workspace_lease
            from src.stages import renderer
            try:
                with workspace_lease(renderer.TEMP_DIR):
                    stats = db.migrate_source_root(old_prefix, new_prefix, config=config)
            except ValueError as exc:
                if args.as_json:
                    _print_json({"error": str(exc)})
                    raise SystemExit(2) from exc
                parser.error(str(exc))
            if args.as_json:
                _print_json({"old_prefix": old_prefix, "new_prefix": new_prefix, **stats})
            else:
                console.print(
                    f"[bold green]✔ 路径前缀迁移完成:[/] '{old_prefix}' -> '{new_prefix}' | "
                    f"更新原片={stats['file_tasks_updated']}, 更新机位={stats['camera_registry_updated']}, "
                    f"待复核指纹={stats['fingerprints_invalidated']}（未交付日期将在下次运行时安全重析，已交付日期保持覆盖保护）"
                )
        return

    # 4. 数据库状态速查总览表 (--status，严格只读连接，不建库也不触发 Schema 迁移)
    if args.status:
        try:
            db = VlogDatabase(read_only=True)
        except FileNotFoundError:
            if args.as_json:
                _print_json(empty_status_report(dates=date_filter, only_failed=args.failed, show_all=args.show_all))
            else:
                console.print("[yellow]尚未初始化任务数据库。可先运行 'uv run python main.py --scan' 扫描素材。[/yellow]")
            return
        with db:
            target_cam = _resolve_cam_or_exit(args.cam, db, config)
            groups = get_date_cam_groups(db, dates=date_filter, cam_index=target_cam)
            cam_map = _build_camera_display_map(db, groups, config, input_dirs)
            print_status_table(
                db, camera_display_names=cam_map, dates=date_filter, cam_index=target_cam,
                only_failed=args.failed, show_all=args.show_all, as_json=args.as_json,
            )
        return

    # 6. 独立或前置清理临时批次文件 (--clean-temp)
    if args.clean_temp and not args.dry_run and not args.reanalyze:
        cleanup_temp_artifacts(clean_batches=True)
        console.print("[bold green]✔ 临时渲染批次与中间碎片已全部清理完毕。[/bold green]")
        if not has_run_intent:
            return

    try:
        # 7. 纯扫描模式 (--scan)
        if args.scan:
            with VlogDatabase() as db:
                scan_dirs = filter_input_dirs_for_camera(input_dirs, args.cam, db=db, config=config)
                scan_res = scan_directory(db, input_dir=scan_dirs, dates=date_filter)
                target_cam = _resolve_cam_or_exit(args.cam, db, config)
                groups = get_date_cam_groups(db, dates=date_filter, cam_index=target_cam)
                if groups:
                    cam_map = _build_camera_display_map(db, groups, config, input_dirs)
                    group_stats = {}
                    for d, cam in groups:
                        totals = db.source_totals(d, cam)
                        done_c, count = totals["screened"], totals["files"]
                        st_tag = "[green]已就绪[/green]" if done_c == count else f"[yellow]{done_c}/{count}[/yellow]"
                        group_stats[(d, cam)] = {"total_files": count, "duration_s": totals["duration"], "status_tag": st_tag}
                    console.print(f"[bold green]扫描入库完成:[/] 新增切片 {scan_res.added} 个, 跳过 {scan_res.skipped} 个 (共 {len(groups)} 个归档组)")
                    print_scan_results(groups, camera_display_names=cam_map, group_stats=group_stats)
                else:
                    console.print("[yellow]未在指定输入目录中发现符合命名格式的监控切片文件。[/yellow]")
            return

        # 8. 只读规划预览模式 (--dry-run)：严格只读连接，绝不扫描、建表、迁移或修改数据库
        if args.dry_run:
            try:
                db = VlogDatabase(read_only=True)
            except FileNotFoundError:
                print_dry_run_plan(
                    empty_dry_run_plan(), stage=args.stage, skip_render=skip_render,
                    dashboard_enabled=dashboard_enabled, as_json=args.as_json,
                )
                return
            with db:
                target_cam = _resolve_cam_or_exit(args.cam, db, config)
                active_groups = get_date_cam_groups(db, dates=date_filter, cam_index=target_cam)
                if args.failed:
                    active_groups = filter_failed_groups(db, active_groups)
                cam_map = _build_camera_display_map(db, active_groups, config, input_dirs)
                plan = build_dry_run_plan(
                    db, groups=active_groups, camera_display_names=cam_map,
                    skip_render=skip_render, force_render=args.force_render, reanalyze=args.reanalyze,
                )
                print_dry_run_plan(
                    plan, stage=args.stage, skip_render=skip_render,
                    dashboard_enabled=dashboard_enabled, as_json=args.as_json,
                )
            return

        # 9. 运行前依赖检查
        missing_bins = [name for name in ("ffmpeg", "ffprobe") if not shutil.which(name)]
        if missing_bins:
            console.print(
                f"[bold red]缺少必需依赖:[/] 未在环境变量 PATH 中找到 {', '.join(missing_bins)}。"
                "请先安装 FFmpeg 并将其 bin 目录加入 PATH，再运行 `uv run python main.py --doctor` 确认环境就绪。"
            )
            sys.exit(1)

        # 选择本次处理组，并在重置任一组之前统一检查交付保护。
        if has_date_filter or args.cam is not None or args.failed or args.reanalyze:
            db = VlogDatabase()
            monitor = None
            try:
                if args.no_scan:
                    logger.info("已指定 --no-scan，跳过输入目录扫描，直接基于任务库执行", extra={"startup_progress": True})
                    verified_input_dirs = []
                else:
                    scan_dirs = filter_input_dirs_for_camera(input_dirs, args.cam, db=db, config=config)
                    scan_result = scan_directory(db, input_dir=scan_dirs, dates=date_filter)
                    verified_input_dirs = list(scan_dirs) if isinstance(scan_result, ScanResult) else []
                target_cam = _resolve_cam_or_exit(args.cam, db, config)
                active_groups = get_date_cam_groups(db, dates=date_filter, cam_index=target_cam)
                if args.failed:
                    active_groups = filter_failed_groups(db, active_groups)
                if args.reanalyze and db.reanalysis_blockers(active_groups, args.force_render):
                    parser.error("所选范围包含已交付日期；重析请同时使用 --force-render（尚未重置任何数据）")
                if not active_groups:
                    msg = (
                        "[yellow]当前筛选条件下没有失败的日期机位组需要重试。[/yellow]"
                        if args.failed
                        else "[yellow]未在任务库中找到所选日期/机位对应的监控切片。[/yellow]"
                    )
                    console.print(msg)
                    return

                if args.reanalyze and args.clean_temp:
                    cleanup_temp_artifacts(clean_batches=True)
                else:
                    cleanup_temp_artifacts()
                from src.hardware.monitor import get_monitor
                from src.core.config import OUTPUT_DIR
                monitor = get_monitor()
                monitor.start()

                outcome = execute_date_cam_groups(
                    db,
                    active_groups,
                    config=config,
                    skip_render=skip_render,
                    dashboard_enabled=dashboard_enabled,
                    force_render=getattr(args, "force_render", False),
                    verified_input_dirs=verified_input_dirs,
                    output_dir=OUTPUT_DIR,
                    process_fn=process_date_cam,
                    reanalyze=args.reanalyze,
                    disk_check_fn=check_disk_space,
                    storage_check_fn=check_input_storage,
                    cleanup_fn=cleanup_resources,
                    summary_item_fn=build_batch_summary_item,
                    banner_fn=print_batch_startup_banner,
                    show_batch_banner_for_single=False,
                    print_summary_table=False,
                )

                summary_items = outcome["summary_items"]
                skipped_count = outcome["skipped"]
                skipped_in_items = sum(1 for item in summary_items if item.get("status") == "SKIPPED")
                pre_skipped_count = max(0, skipped_count - skipped_in_items)
                skipped_range = outcome.get("skipped_date_range")
                executed_items = [item for item in summary_items if item.get("status") != "SKIPPED"]
                if len(executed_items) > 1:
                    print_batch_summary_table(
                        summary_items,
                        skipped_completed=pre_skipped_count,
                        skipped_date_range=skipped_range,
                    )
                elif len(executed_items) == 1:
                    res_item = executed_items[0]
                    status_color = "red" if res_item["status"] == "FAILED" else "green"
                    status_label = {"SUCCESS": "✔ 处理完成", "SKIPPED": "已交付跳过"}.get(res_item["status"], "✘ 处理失败")
                    console.print(f"[bold {status_color}]{status_label}: {res_item['date']} ({res_item['cam_name']})[/bold {status_color}]")
                    if skipped_count > 0:
                        span = (
                            f"（{skipped_range[0]} ~ {skipped_range[1]}）"
                            if skipped_range and skipped_range[0] != skipped_range[1]
                            else (f"（{skipped_range[0]}）" if skipped_range else "")
                        )
                        console.print(f"[dim]另有 {skipped_count} 个历史已交付归档组已跳过{span}[/dim]")
                elif skipped_count > 0:
                    print_batch_summary_table(
                        summary_items,
                        skipped_completed=pre_skipped_count,
                        skipped_date_range=skipped_range,
                    )
                if outcome["stopped_reason"]:
                    console.print(f"[yellow]流水线提前停止: {outcome['stopped_reason']}，未处理={outcome['remaining']}[/yellow]")
                if outcome["failed"] or outcome["stopped_reason"]:
                    sys.exit(1)
            finally:
                if monitor is not None:
                    monitor.shutdown()
                db.close()
                logging.shutdown()
            return

        # 11. 全量常规批处理 (run_pipeline)
        result = run_pipeline(skip_render=skip_render, input_dir=input_dirs, dashboard_enabled=dashboard_enabled,
                              force_render=args.force_render, config=config, no_scan=args.no_scan)
        console.print(f"[bold cyan]流水线总览:[/] 处理组合总数={result['total']}, 成功={result['ok']}, 失败={result['failed']}, 已交付跳过={result.get('skipped', 0)}, 未处理={result.get('remaining', 0)}")
        if result.get("stopped_reason"):
            console.print(f"[yellow]流水线提前停止: {result['stopped_reason']}[/yellow]")
        if result["failed"] or result.get("remaining") or result.get("stopped_reason"):
            sys.exit(1)

    except KeyboardInterrupt:
        FFmpegProcessRegistry.mark_interrupted()
        FFmpegProcessRegistry.kill_all()
        console.print("\n[bold yellow]⚠ 任务已中断。已终止受管子进程与硬件会话，保留已保存的分析结果和有效批次。下次启动将自动断点续传。[/bold yellow]")
        cleanup_resources()
        sys.exit(130)


if __name__ == "__main__":
    main()
