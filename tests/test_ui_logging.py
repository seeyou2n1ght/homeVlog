import json
import logging
import time
from pathlib import Path

import pytest

from src.ui import (
    PipelineDashboard,
    print_startup_banner,
    print_summary_card,
    print_error_summary,
    print_scan_results,
)
from src.core.utils import (
    setup_logging,
    get_logger,
    register_dashboard,
    unregister_dashboard,
    size_metrics,
)


def test_size_metrics_keeps_decimal_and_binary_units_explicit():
    metrics = size_metrics(8_003_885_496)
    assert metrics["output_size_bytes"] == 8_003_885_496
    assert metrics["output_size_mb"] == pytest.approx(8003.89)
    assert metrics["output_size_mib"] == pytest.approx(7633.10)
    assert metrics["output_size_gb"] == pytest.approx(8.004)


def test_subsystem_adapter_and_contextual_formatter(tmp_path):
    """验证子系统上下文 Logger 能够正确注入 subsystem 标签并被格式化器解析。"""
    logger = get_logger("my_subsystem")
    assert logger.extra["subsystem"] == "my_subsystem"
    logger.info("Test contextual message from subsystem")


def test_error_log_and_jsonl_separation(tmp_path):
    """验证主日志、独立错误日志及 JSONL 事件流的三路分离机制。"""
    setup_logging()
    from src.core.utils import LOGS_DIR

    # 寻找最新的日志文件集合（支持子目录分区）
    main_logs = sorted(LOGS_DIR.rglob("homevlog_*.log"), key=lambda p: p.stat().st_mtime)
    err_logs = sorted(LOGS_DIR.rglob("error_*.log"), key=lambda p: p.stat().st_mtime)
    jsonl_logs = sorted(LOGS_DIR.rglob("events_*.jsonl"), key=lambda p: p.stat().st_mtime)

    assert len(main_logs) > 0
    assert len(err_logs) > 0
    assert len(jsonl_logs) > 0

    latest_main = main_logs[-1]
    latest_err = err_logs[-1]
    latest_jsonl = jsonl_logs[-1]

    sub_logger = get_logger("diagnostics")
    test_token_info = f"TEST_INFO_{time.time_ns()}"
    test_token_warn = f"TEST_WARN_{time.time_ns()}"

    sub_logger.info(test_token_info)
    sub_logger.warning(test_token_warn)

    # 刷新 handlers
    base_logger = logging.getLogger("homevlog")
    for h in base_logger.handlers:
        h.flush()

    main_text = latest_main.read_text(encoding="utf-8")
    err_text = latest_err.read_text(encoding="utf-8")
    jsonl_text = latest_jsonl.read_text(encoding="utf-8")

    # 验证主日志包含 INFO 和 WARNING
    assert test_token_info in main_text
    assert test_token_warn in main_text
    assert "[diagnostics]" in main_text

    # 验证错误日志仅包含 WARNING，严格隔离掉普通的 INFO
    assert test_token_info not in err_text
    assert test_token_warn in err_text

    # 验证 JSONL 结构化解析
    lines = [json.loads(line) for line in jsonl_text.strip().splitlines() if line.strip()]
    tokens_in_jsonl = [item["message"] for item in lines]
    assert test_token_info in tokens_in_jsonl
    assert test_token_warn in tokens_in_jsonl


def test_dashboard_alert_bridge():
    """验证当仪表盘激活时，WARNING/ERROR 日志通过桥接器无缝送入仪表盘告警区。"""
    dash = PipelineDashboard(
        date="20260903",
        cam_index=0,
        total_prescreen=10,
        render_enabled=True,
        enabled=False,  # 测试环境非交互式
    )
    register_dashboard(dash)
    try:
        sub_logger = get_logger("scheduler")
        alert_msg = f"Alert_test_{time.time_ns()}"
        sub_logger.warning(alert_msg)

        found = any(alert_msg in a for a in dash.recent_alerts)
        assert found, "Warning log was not routed to dashboard recent_alerts"
    finally:
        unregister_dashboard()


def test_debug_reconfiguration_preserves_error_log_and_updates_existing_handlers(tmp_path, monkeypatch):
    from io import StringIO
    from rich.console import Console
    import src.core.utils as utils
    isolated = logging.Logger("diagnostic-test", logging.DEBUG)
    real_get_logger = logging.getLogger
    monkeypatch.setattr(utils.logging, "getLogger", lambda name=None: isolated if name == "homevlog" else real_get_logger(name))
    monkeypatch.setattr(utils, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(utils, "load_config", lambda: {})
    output = StringIO()
    try:
        utils.setup_logging()
        bridge = next(h for h in isolated.handlers if isinstance(h, utils.RichConsoleBridgeHandler))
        bridge._console = Console(file=output)
        isolated.info("ordinary-info")
        isolated.info("scan-visible", extra={"startup_progress": True})
        assert "ordinary-info" not in output.getvalue()
        assert "scan-visible" in output.getvalue()
        handlers = list(isolated.handlers)
        utils.setup_logging(logging.DEBUG)
        isolated.debug("debug-visible")
        for handler in isolated.handlers:
            handler.flush()
        assert isolated.handlers == handlers
        assert "debug-visible" in output.getvalue()
        assert "debug-visible" in next((tmp_path / "runs").glob("*.log")).read_text(encoding="utf-8")
        assert "debug-visible" in next((tmp_path / "events").glob("*.jsonl")).read_text(encoding="utf-8")
        assert "debug-visible" not in next((tmp_path / "error").glob("*.log")).read_text(encoding="utf-8")
    finally:
        for handler in isolated.handlers:
            handler.close()


@pytest.mark.parametrize("passed", [False, True])
def test_doctor_cli_exit_status(monkeypatch, passed):
    import main as cli
    monkeypatch.setattr("sys.argv", ["main.py", "--doctor"])
    monkeypatch.setattr(cli, "print_doctor_report", lambda _console: passed)
    if passed:
        cli.main()
    else:
        with pytest.raises(SystemExit) as caught:
            cli.main()
        assert caught.value.code == 1


def test_doctor_disk_warning_is_failure(monkeypatch):
    from io import StringIO
    from rich.console import Console
    import src.ui.doctor as doctor
    report = {
        "python": {"passed": True, "version": "3.12", "packages": {}},
        "ffmpeg": {"passed": True, "version": "test", "nvenc": True, "qsv": True},
        "gpu": {"cuda_available": False, "devices": []},
        "storage": {"inputs": [], "output_free_gb": 1, "output_min_gb": 20, "disk_ok": False},
        "model": {"exists": True, "model_path": "model.pt", "size_mb": 1},
    }
    monkeypatch.setattr(doctor, "run_system_doctor", lambda: report)
    output = StringIO()
    assert not doctor.print_doctor_report(Console(file=output, width=180))
    assert "全部核心环境已就绪" not in output.getvalue()


def test_ui_components_render(tmp_path, capsys):
    """验证 Startup Banner, Summary Card, Error Summary 与 Scan Results 表格渲染无崩溃。"""
    # 1. 批量启动 Banner 与 单日启动 Banner
    from src.ui import print_batch_startup_banner
    print_batch_startup_banner(
        total_groups=7,
        date_range=("20260825", "20260901"),
        cameras=["baby_room (B888805AA3CD)"],
        output_dir="output",
    )
    print_startup_banner(
        date="20260903",
        cam_index=0,
        cam_name="育儿房",
        total_files=42,
        total_duration_s=3600.0,
        output_path="C:/test/out.mp4",
        batch_progress="[1/7]",
    )
    banner = capsys.readouterr().out
    assert "处理日期" in banner and "监控机位" in banner
    assert "育儿房" in banner and "Cam 0" not in banner


    # 2. 成果汇总卡片 (带/不带阶段耗时)
    dummy_out = tmp_path / "test_out.mp4"
    dummy_out.write_bytes(b"dummy content 12345")
    print_summary_card(
        date="20260903",
        cam_index=0,
        total_files=42,
        total_input_dur=3600.0,
        output_path=dummy_out,
        elapsed_wall=45.2,
        stage_durations={"prescreen": 10.0, "analysis": 25.0, "render": 10.2},
    )

    # 3. 错误总结面板
    print_error_summary(["Error 1: Corrupt slice detected", "Error 2: QSV session timeout"])
    print_error_summary([])  # 空列表应静默无输出

    # 4. 扫描列表展示
    print_scan_results([("20260901", 0), ("20260902", 1)])
    output = capsys.readouterr().out
    assert "20260903" in output and "20260902" in output
    assert "Corrupt slice detected" in output and "QSV session timeout" in output


def test_summary_discloses_presence_and_micro_motion_instead_of_false_dynamic_percentage(tmp_path, capsys):
    output = tmp_path / "summary.mp4"
    output.write_bytes(b"test media placeholder")
    output.with_suffix(".meta.json").write_text(json.dumps({"metrics": {
        "vlog_duration_s": 25., "dynamic_duration_s": 4., "static_duration_s": 0.,
        "source_duration_by_state_s": {"DYNAMIC": 4., "PRESENCE": 80., "MICRO_MOTION": 16.},
    }}), encoding="utf-8")
    print_summary_card("20260610", 0, 1, 100., output, 10.)
    displayed = capsys.readouterr().out
    assert "源时段分布" in displayed
    assert "有人驻留" in displayed and "80.0s" in displayed
    assert "微动" in displayed and "16.0s" in displayed
    assert "100.0%" not in displayed


def test_pipeline_dashboard_lifecycle():
    """验证 PipelineDashboard 的更新逻辑、队列水位更新及生命周期开关。"""
    from rich.console import Console

    dash = PipelineDashboard(
        date="20260903",
        cam_index=0,
        cam_name="育儿房",
        total_prescreen=50,
        render_enabled=True,
        enabled=False,
    )
    dash.start()
    dash.update_prescreen(completed=10, total=50, latest_file="test_001.mp4", speed_str="12.0文件/s")
    dash.update_analysis(completed=5, total=15, latest_file="test_002.mp4", speed_str="均速 1.5s/文件")
    dash.update_render(completed=2, total=4, latest_batch="Batch 1 on NVENC", speed_str="均速 8.2s/批")
    dash.set_queue_status(prescreen_q=30, analysis_q=10, render_q=2)
    dash.set_scheduler_state("COOPERATIVE_BURST", active_nv=1, max_nv=1)
    dash.add_alert("Test warning message")
    console = Console(record=True, width=120)
    console.print(dash._generate_view())
    view = console.export_text()
    assert "日期: 20260903" in view
    assert "机位: 育儿房" in view
    assert "Cam 0" not in view
    dash.stop()

    assert dash.prescreen_queue_size == 30
    assert dash.analysis_queue_size == 10
    assert dash.render_queue_size == 2
    assert dash.scheduler_state == "COOPERATIVE_BURST"
    assert len(dash.recent_alerts) >= 1


def test_cli_parser_and_date_normalization():
    """验证 CLI 解析器配置、日期容差格式归一化与日期范围计算。"""
    from src.ui import (
        build_arg_parser,
        normalize_date_string,
        parse_date_range,
        get_recent_dates,
        resolve_cli_dates,
    )
    import datetime

    # 1. 常见日期格式容差归一化
    assert normalize_date_string("20260320") == "20260320"
    assert normalize_date_string("2026-03-20") == "20260320"
    assert normalize_date_string("2026/03/20") == "20260320"
    assert normalize_date_string(" 2026.03.20 ") == "20260320"

    with pytest.raises(ValueError):
        normalize_date_string("not_a_date")

    # 2. 日期范围解析
    dates = parse_date_range("20260320..20260322")
    assert dates == ["20260320", "20260321", "20260322"]

    # 倒序输入自适应调正
    dates_rev = parse_date_range("20260322:20260320")
    assert dates_rev == ["20260320", "20260321", "20260322"]

    # 3. 相对最近 N 天计算
    base = datetime.date(2026, 3, 22)
    recent = get_recent_dates(3, base_date=base)
    assert recent == ["20260320", "20260321", "20260322"]

    # 4. 参数解析器测试
    parser = build_arg_parser()
    args1 = parser.parse_args(["--date", "2026-03-20", "--dry-run", "--stage", "analyze"])
    assert args1.date == "2026-03-20"
    assert args1.dry_run is True
    assert args1.stage == "analyze"
    assert resolve_cli_dates(args1) == ["20260320"]

    args2 = parser.parse_args(["--date-range", "20260320..20260321", "--doctor", "--clean-temp"])
    assert args2.doctor is True
    assert args2.clean_temp is True
    assert resolve_cli_dates(args2) == ["20260320", "20260321"]


def test_system_doctor_and_report(tmp_path, monkeypatch):
    """验证环境体检医生模块数据采集与报告面板呈现。"""
    from src.ui import run_system_doctor, print_doctor_report
    # Routine regression must not depend on the availability of a production NAS.
    input_dir=tmp_path/'doctor_input';input_dir.mkdir()
    monkeypatch.setattr('src.core.utils.get_input_dirs',lambda config:[str(input_dir)])
    report = run_system_doctor()
    assert "python" in report
    assert "ffmpeg" in report
    assert "gpu" in report
    assert "storage" in report
    assert "model" in report
    assert report['storage']['inputs'][0]['exists'] is True

    # 打印报告卡片不崩溃
    ok = print_doctor_report()
    assert isinstance(ok, bool)


def test_batch_summary_table_and_status_table(tmp_path, capsys, monkeypatch):
    """验证多日批处理全景大表与数据库任务状态大表正常渲染。"""
    from src.ui import print_batch_summary_table, print_status_table
    from src.ui import console
    monkeypatch.setattr(console, "width", 220)
    from src.core.database import VlogDatabase

    # 1. 批量全景表
    mock_batch = [
        {
            "date": "20260320",
            "cam_index": 0,
            "cam_name": "baby_room",
            "total_files": 142,
            "input_duration_s": 89280.0,
            "vlog_duration_s": 1302.0,
            "condensation_ratio": 68.6,
            "output_size_mb": 2850.0,
            "wall_clock_s": 1302.0,
            "speedup_x": 68.6,
            "status": "SUCCESS",
        },
        {
            "date": "20260321",
            "cam_index": 0,
            "cam_name": "baby_room",
            "total_files": 140,
            "input_duration_s": 83880.0,
            "vlog_duration_s": 1670.0,
            "condensation_ratio": 50.3,
            "output_size_mb": 3200.0,
            "wall_clock_s": 1670.0,
            "speedup_x": 50.3,
            "status": "SUCCESS",
        }
    ]
    print_batch_summary_table(mock_batch)
    print_batch_summary_table([])  # 空表安全

    # 2. 状态总览表
    db_file = tmp_path / "test_status.db"
    db = VlogDatabase(db_path=db_file)
    try:
        db.add_file_task(
            filepath="C:/dummy/01_20260320100000_20260320101000.mp4",
            cam_index=0,
            date="20260320",
            file_start_time="20260320100000",
            file_end_time="20260320101000",
            file_duration=600.0,
        )
        incomplete_output = tmp_path / "incomplete.mp4"
        incomplete_output.write_bytes(b"partial")
        db.set_render_status("20260320", 0, "FAILED", output_file=str(incomplete_output),
                             error_msg="required companion assets failed")
        print_status_table(db, camera_display_names={0: "baby_room (B888805AA3CD)"})
        output = capsys.readouterr().out
        assert "20260320" in output and "20260321" in output
        assert "baby_room" in output
        assert "渲染失败" in output and "required companion assets failed" in output
    finally:
        db.close()


def test_plain_progress_tracker(capsys):
    """验证无头模式流式进度心跳器触发无异常。"""
    from src.ui import PlainProgressTracker
    tracker = PlainProgressTracker(date="20260320", cam_index=0, total_files=100, interval_s=0.01)
    tracker.heartbeat(
        prescreen_done=50,
        prescreen_total=100,
        analysis_done=10,
        analysis_total=20,
        render_done=2,
        render_total=5,
        force=True,
    )
    output = capsys.readouterr().out
    assert "20260320" in output and "50/100" in output and "2/5" in output


@pytest.mark.parametrize("success", [False, True])
def test_cli_reports_actual_run_outcome(tmp_path, monkeypatch, capsys, success):
    from unittest.mock import MagicMock
    import main as cli
    from src.core.database import VlogDatabase

    db = VlogDatabase(tmp_path / "cli.db")
    db.add_file_task("clip.mp4", 0, "20260320", "20260320000000", "20260320000100", 60)
    monkeypatch.setattr("sys.argv", ["main.py", "--date", "20260320", "--no-tui"])
    monkeypatch.setattr(cli, "VlogDatabase", lambda **kwargs: db)
    monkeypatch.setattr(cli, "scan_directory", lambda *a, **k: None)
    monkeypatch.setattr(cli, "process_date_cam", lambda *a, **k: success)
    monkeypatch.setattr(cli, "cleanup_resources", lambda: None)
    monkeypatch.setattr(cli, "check_disk_space", lambda *_a: True)
    monkeypatch.setattr("src.hardware.monitor.get_monitor", lambda: MagicMock())
    monkeypatch.setattr("src.core.config.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(cli.logging, "shutdown", lambda: None)
    if success:
        cli.main()
    else:
        with pytest.raises(SystemExit) as caught:
            cli.main()
        assert caught.value.code == 1
    output = capsys.readouterr().out
    assert ("处理完成" in output) is success
    assert ("处理失败" in output) is not success


@pytest.mark.parametrize("selected", [False, True])
def test_cli_disk_stop_is_not_success(tmp_path, monkeypatch, capsys, selected):
    from unittest.mock import MagicMock
    import main as cli
    from src.core.database import VlogDatabase
    db = VlogDatabase(tmp_path / "disk_cli.db")
    db.add_file_task("clip.mp4", 0, "20260320", "20260320000000", "20260320000100", 60)
    monkeypatch.setattr("sys.argv", ["main.py", "--no-tui"] + (["--date", "20260320"] if selected else []))
    monkeypatch.setattr(cli, "VlogDatabase", lambda **kwargs: db)
    monkeypatch.setattr(cli, "scan_directory", lambda *a, **k: None)
    processor = MagicMock()
    monkeypatch.setattr(cli, "process_date_cam", processor)
    monkeypatch.setattr(cli, "check_disk_space", lambda *_a: False)
    monkeypatch.setattr(cli, "cleanup_resources", lambda: None)
    monkeypatch.setattr(cli, "run_pipeline", lambda **_k: {"total": 1, "ok": 0, "failed": 0,
                          "remaining": 1, "stopped_reason": "LOW_DISK_SPACE"})
    monkeypatch.setattr("src.hardware.monitor.get_monitor", MagicMock())
    monkeypatch.setattr("src.core.config.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(cli.logging, "shutdown", lambda: None)
    try:
        with pytest.raises(SystemExit) as caught:
            cli.main()
        assert caught.value.code == 1
        processor.assert_not_called()
        output = capsys.readouterr().out
        assert "LOW_DISK_SPACE" in output and "未处理=1" in output
        assert "处理完成" not in output
    finally:
        if not db.is_closed:
            db.close()


@pytest.fixture
def cli_workspace(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import main as cli
    from src.core.database import VlogDatabase
    from src.algorithms.segment import Segment
    db = VlogDatabase(tmp_path / "selection.db")
    original_close = db.close
    for date in ("20260901", "20260902"):
        for cam in (0, 1):
            source = f"cam{cam}_{date}.mp4"
            db.add_file_task(source, cam, date, date + "000000", date + "000100", 60)
            db.set_prescreen_result(source, "SUSPICIOUS")
            db.set_analysis_result(source, [Segment(0, 60, "STATIC", source)])
            db.conn.execute(
                "INSERT OR REPLACE INTO human_reviews (filepath, start_time, end_time, manual_label, reviewed_at) VALUES (?, 0.0, 60.0, 'FN', datetime('now', 'localtime'))",
                (source,),
            )
            db.conn.commit()
    processor = MagicMock(return_value=True)
    cleanup = MagicMock()
    monitor = MagicMock()
    monkeypatch.setattr(cli, "VlogDatabase", lambda **kwargs: db)
    monkeypatch.setattr(db, "close", lambda: None)
    monkeypatch.setattr(cli, "load_config", lambda *a, **k: {})
    monkeypatch.setattr(cli, "scan_directory", lambda *a, **k: None)
    def run_owned(db, date, cam, skip_render, dashboard_enabled, force_render, config, **kwargs):
        return processor(db, date, cam, skip_render=skip_render, force_render=force_render, **kwargs)
    monkeypatch.setattr("src.pipeline._process_date_cam_owned", run_owned)
    monkeypatch.setattr(cli, "cleanup_resources", lambda: None)
    monkeypatch.setattr(cli, "cleanup_temp_artifacts", cleanup)
    monkeypatch.setattr(cli, "check_disk_space", lambda *_a: True)
    monkeypatch.setattr("src.hardware.monitor.get_monitor", lambda: monitor)
    monkeypatch.setattr("src.core.config.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(cli.logging, "shutdown", lambda: None)
    try:
        yield SimpleNamespace(cli=cli, db=db, processor=processor, cleanup=cleanup, monitor=monitor)
    finally:
        original_close()


@pytest.mark.parametrize("selector,expected", [
    (["--cam", "1"], [("20260901", 1), ("20260902", 1)]),
    (["--date", "20260902", "--cam", "0"], [("20260902", 0)]),
    (["--date-range", "20260901..20260902", "--cam", "0"], [("20260901", 0), ("20260902", 0)]),
])
def test_cli_selection_matches_processing_and_reanalysis(cli_workspace, monkeypatch, selector, expected):
    w = cli_workspace
    monkeypatch.setattr("sys.argv", ["main.py", "--no-tui", "--reanalyze", *selector])
    w.cli.main()
    assert [(call.args[1], call.args[2]) for call in w.processor.call_args_list] == expected
    for row in w.db.conn.execute("SELECT filepath,date,cam_index,analysis_status FROM file_tasks"):
        selected = (row["date"], row["cam_index"]) in expected
        assert row["analysis_status"] == ("PENDING" if selected else "ANALYZED")
        assert bool(w.db.get_segments_for_file(row["filepath"])) is not selected
    assert w.db.conn.execute("SELECT COUNT(*) FROM human_reviews").fetchone()[0] == 4
    w.monitor.shutdown.assert_called_once()


def test_cli_dry_run_does_not_reset_or_clean(cli_workspace, monkeypatch):
    w = cli_workspace
    w.db.set_render_status("20260901", 1, "COMPLETED")
    before = list(w.db.conn.iterdump())
    monkeypatch.setattr("sys.argv", ["main.py", "--cam", "1", "--dry-run", "--reanalyze", "--clean-temp"])
    w.cli.main()
    assert list(w.db.conn.iterdump()) == before
    w.processor.assert_not_called()
    w.cleanup.assert_not_called()


def test_cli_reanalysis_cannot_reset_an_owned_day(cli_workspace,external_day_owner,monkeypatch,tmp_path):
    from src.stages import renderer
    w=cli_workspace
    external_day_owner(w.db.db_path,renderer.TEMP_DIR,tmp_path/'out.mp4','20260901',1)
    before=list(w.db.conn.iterdump())
    monkeypatch.setattr('sys.argv',['main.py','--date','20260901','--cam','1','--reanalyze','--no-tui'])
    with pytest.raises(SystemExit) as stopped:
        w.cli.main()
    assert stopped.value.code == 1
    assert before==list(w.db.conn.iterdump())
    w.processor.assert_not_called()


@pytest.mark.parametrize("force", [False, True])
def test_cli_reanalysis_requires_force_for_completed_groups(cli_workspace, monkeypatch, force):
    w = cli_workspace
    w.db.set_render_status("20260901", 1, "COMPLETED")
    before = list(w.db.conn.iterdump())
    monkeypatch.setattr("sys.argv", ["main.py", "--cam", "1", "--reanalyze", "--clean-temp", "--no-tui"] + (["--force-render"] if force else []))
    if force:
        w.cli.main()
        assert w.processor.call_count == 2
        assert all(call.kwargs["force_render"] for call in w.processor.call_args_list)
        w.cleanup.assert_called_once_with(clean_batches=True)
        assert w.db.conn.execute("SELECT COUNT(*) FROM human_reviews").fetchone()[0] == 4
    else:
        with pytest.raises(SystemExit) as caught:
            w.cli.main()
        assert caught.value.code == 2
        assert list(w.db.conn.iterdump()) == before
        w.processor.assert_not_called()
        w.cleanup.assert_not_called()


@pytest.mark.parametrize("flags", [["--stage", "prescreen"], ["--stage", "render"], ["--yes"], ["-y"]])
def test_cli_rejects_unimplemented_options(flags):
    from src.ui import build_arg_parser
    with pytest.raises(SystemExit) as caught:
        build_arg_parser().parse_args(flags)
    assert caught.value.code == 2


@pytest.fixture
def cli_pending_media(monkeypatch):
    from unittest.mock import MagicMock
    from src.hardware.ffmpeg import FFmpegProcessRegistry as registry
    for field in ('_processes', '_jobs', '_deferred', '_starting'):
        monkeypatch.setattr(registry, field, {})
    process, permit = MagicMock(), MagicMock()
    process.poll.return_value = None
    def defer():
        registry.defer_cleanup('previous-day', process, permit)
    return registry, permit, defer


@pytest.mark.parametrize('flags', [[], ['--reanalyze'], ['--clean-temp'], ['--config', 'unused.yaml']])
def test_cli_pending_media_rejects_before_mutation(cli_workspace, cli_pending_media, monkeypatch, capsys, flags):
    w = cli_workspace
    registry, permit, defer = cli_pending_media
    before = list(w.db.conn.iterdump())
    defer()
    monkeypatch.setattr('sys.argv', ['main.py', '--date', '20260901', '--no-tui', *flags])
    with pytest.raises(SystemExit) as stopped:
        w.cli.main()
    assert stopped.value.code == 1
    assert list(w.db.conn.iterdump()) == before
    w.processor.assert_not_called()
    w.cleanup.assert_not_called()
    permit.release.assert_not_called()
    assert registry.is_interrupted()
    assert 'MEDIA_TERMINATION_UNCONFIRMED' in capsys.readouterr().out


@pytest.mark.parametrize('outcome', ['exception', 'pending_false', 'ordinary_false'])
def test_cli_stops_cross_day_after_unconfirmed_media(cli_workspace, cli_pending_media, monkeypatch, capsys, outcome):
    from src.hardware.ffmpeg import MediaTerminationUnconfirmed
    w = cli_workspace
    registry, permit, defer = cli_pending_media
    before = list(w.db.conn.iterdump())
    def process(*args, **kwargs):
        if w.processor.call_count == 1:
            if outcome == 'exception':
                raise MediaTerminationUnconfirmed('controlled previous reader')
            if outcome == 'pending_false':
                defer()
            return False
        return True
    w.processor.side_effect = process
    monkeypatch.setattr('sys.argv', ['main.py', '--cam', '1', '--no-tui'])
    with pytest.raises(SystemExit) as stopped:
        w.cli.main()
    assert stopped.value.code == 1
    assert list(w.db.conn.iterdump()) == before
    assert w.processor.call_count == (2 if outcome == 'ordinary_false' else 1)
    output = capsys.readouterr().out
    if outcome != 'ordinary_false':
        assert 'MEDIA_TERMINATION_UNCONFIRMED' in output and '未处理=1' in output
    else:
        assert 'MEDIA_TERMINATION_UNCONFIRMED' not in output
    permit.release.assert_not_called()


def test_cli_stops_cross_day_on_input_storage_unavailable(cli_workspace, monkeypatch, capsys):
    from src.core.utils import InputStorageUnavailable
    w = cli_workspace
    w.processor.side_effect = InputStorageUnavailable("offline nas")
    monkeypatch.setattr("sys.argv", ["main.py", "--cam", "1", "--no-tui"])
    with pytest.raises(SystemExit) as stopped:
        w.cli.main()
    assert stopped.value.code == 1
    assert w.processor.call_count == 1
    output = capsys.readouterr().out
    assert "INPUT_STORAGE_UNAVAILABLE" in output and "未处理=1" in output


@pytest.mark.parametrize("width", [80, 120])
def test_dashboard_renders_batch_progress_and_delivery_boundaries(width, monkeypatch):
    from io import StringIO
    from rich.console import Console
    from src.core.run_observation import RunObservation
    from src.ui import dashboard

    screen = Console(file=StringIO(), width=width)
    monkeypatch.setattr(dashboard, "console", screen)
    monkeypatch.setattr("src.hardware.scheduler.get_nv_vram_info", lambda: {"used_mb": 400, "total_mb": 8000})
    dash = PipelineDashboard("20260605", 1, enabled=False)
    run = dash.observation = RunObservation("20260605", 1)

    def view():
        with screen.capture() as content:
            screen.print(dash._generate_view())
        return content.get()

    for index in range(114):
        run.batch(index, "reused")
        run.batch(index, "ready")
    run.batch(114, "running", worker="nv_0")
    run.progress(114, 217)
    run.note(114, "编码无进展，正在终止")
    during = view()
    assert all(label in during for label in ("复用 114", "nv_0", "第 217 帧", "无进展"))
    assert ("整卡显存" in during) == (width == 120)
    run.note(114, "已切换连续渲染", new_attempt=True)
    assert "已切换连续渲染" in view() and "第 217 帧" not in view()
    run.batch(114, "encoded")
    run.set_phase("最终拼接中")
    concat = view()
    assert "就绪 115 批" in concat and "编码 1" in concat and "已交付" not in concat
    run.set_phase("已交付")
    assert run.identity["run_id"] in view()


def test_cancelled_run_emits_single_summary_with_confirmed_batches(monkeypatch):
    from unittest.mock import Mock
    from src import pipeline
    from src.core import utils
    from src.core.run_observation import current_run

    def cancel(*args):
        for index in range(9):
            current_run.get().batch(index, "encoded")
        current_run.get().batch(9, "running", worker="cpu_0")
        raise KeyboardInterrupt

    setup_logging()
    monkeypatch.setattr(pipeline, "_execute_date_cam", cancel)
    with pytest.raises(KeyboardInterrupt):
        pipeline._process_date_cam_owned(Mock(), "20260827", 1, force_render=True)
    events = [json.loads(line) for path in utils.LOGS_DIR.rglob("*.jsonl") for line in path.read_text(encoding="utf-8").splitlines()]
    terminal, = [e for e in events if e.get("event") == "run_finished"]
    assert terminal["status"] == "cancelled" and terminal["retained"] == 9
    assert current_run.get() is None


def test_live_refresh_failure_continues_with_plain_heartbeat(capsys):
    from unittest.mock import Mock

    dash = PipelineDashboard("20260605", 1, enabled=False)
    dash.live = Mock()
    dash.live.update.side_effect = RuntimeError("screen unavailable")
    dash.update_view(force=True)
    assert dash.live is None and dash.tracker is not None
    assert "流水处理" in capsys.readouterr().out


def test_cli_date_flags_mutually_exclusive_and_camera_alias_resolution(tmp_path):
    """Date selectors are mutually exclusive; --cam resolves index, alias, and MAC suffix."""
    from src.ui import build_arg_parser, resolve_cli_camera
    from src.core.database import VlogDatabase

    parser = build_arg_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--date", "20260901", "--days", "3"])
    assert exc_info.value.code == 2

    db = VlogDatabase(tmp_path / "cam_alias.db")
    try:
        with db._lock:
            idx0 = db._camera_index("B888805AA3CD:channel0", 0)
            idx1 = db._camera_index("AA1122334455:channel0", 1)
            db.conn.commit()
        cfg = {
            "cameras": {
                "B888805AA3CD": {"alias": "baby_room", "profile": "nursery"},
                "AA1122334455": {"alias": "living_room", "profile": "living"},
            }
        }
        assert resolve_cli_camera("0", db=db, config=cfg) == 0
        assert resolve_cli_camera("baby_room", db=db, config=cfg) == idx0
        assert resolve_cli_camera("living_room", db=db, config=cfg) == idx1
        assert resolve_cli_camera("A3CD", db=db, config=cfg) == idx0
        with pytest.raises(ValueError):
            resolve_cli_camera("nonexistent_cam", db=db, config=cfg)
    finally:
        db.close()


def test_status_report_filtering_folding_json_and_offline_delivery_facts(tmp_path, capsys, monkeypatch):
    """--status folds old completed days by default, honors filters, persists offline sizes, and supports --json."""
    from src.core.database import VlogDatabase
    from src.ui import build_status_report, print_status_table, console

    monkeypatch.setattr(console, "width", 200)
    db = VlogDatabase(tmp_path / "status_fold.db")
    try:
        # Insert 18 completed days + 1 old failed day
        for day in range(1, 19):
            d = f"202609{day:02d}"
            db.add_file_task(f"clip_{d}.mp4", 0, d, d + "000000", d + "001000", 600.0)
            db.set_prescreen_result(f"clip_{d}.mp4", "STATIC")
            db.set_render_status(
                d, 0, "COMPLETED",
                output_file=str(tmp_path / f"moved_{d}.mp4"),  # moved off disk
                output_size_bytes=104_857_600,
                vlog_duration_s=120.0,
                source_duration_s=600.0,
            )
        db.add_file_task("clip_old_fail.mp4", 0, "20260801", "20260801000000", "20260801001000", 600.0)
        db.set_render_status("20260801", 0, "FAILED", error_msg="nvenc error")

        probed = []
        original_stat = Path.stat
        def counted_stat(path, *args, **kwargs):
            if path.name.startswith("moved_"):
                probed.append(path.name)
            return original_stat(path, *args, **kwargs)
        monkeypatch.setattr(Path, "stat", counted_stat)
        compact = build_status_report(db, recent_days=14)
        assert len(probed) == len(set(probed)) == 14
        assert compact["summary"]["total_groups"] == 19
        assert compact["summary"]["completed"] == 18
        assert compact["summary"]["failed"] == 1
        assert compact["summary"]["archived_offline"] == 14
        assert compact["summary"]["archive_unchecked"] == 4
        assert compact["hidden_completed_count"] == 4
        visible_dates = [g["date"] for g in compact["groups"]]
        assert "20260801" in visible_dates  # FAILED row always visible
        assert "20260901" not in visible_dates  # older completed day folded
        assert "20260918" in visible_dates

        full = build_status_report(db, show_all=True)
        assert full["summary"]["archived_offline"] == 18
        assert full["summary"]["archive_unchecked"] == 0
        assert full["hidden_completed_count"] == 0
        assert len(full["groups"]) == 19

        probed.clear()
        only_fail = build_status_report(db, only_failed=True)
        assert not probed
        assert [g["date"] for g in only_fail["groups"]] == ["20260801"]

        # Text view shows offline archived size + fold notice
        print_status_table(db, recent_days=14)
        text_out = capsys.readouterr().out
        assert "已归档" in text_out and "100.0 MB" in text_out
        assert "已折叠 4 条" in text_out

        # JSON view emits clean parseable JSON
        print_status_table(db, dates=["20260918"], as_json=True)
        payload = json.loads(capsys.readouterr().out)
        assert payload["summary"]["total_groups"] == 1
        assert payload["groups"][0]["output_size_bytes"] == 104_857_600
        assert payload["groups"][0]["vlog_duration_s"] == 120.0
    finally:
        db.close()


def test_cli_dry_run_is_strictly_read_only_and_classifies_actions(cli_workspace, monkeypatch, capsys):
    """--dry-run never calls scan_directory, never mutates DB, and emits actionable JSON/table."""
    from unittest.mock import MagicMock

    w = cli_workspace
    scan_spy = MagicMock(side_effect=AssertionError("dry-run must not scan or mutate DB"))
    monkeypatch.setattr(w.cli, "scan_directory", scan_spy)
    w.db.set_render_status("20260901", 0, "COMPLETED")
    w.db.set_render_status("20260902", 0, "FAILED", error_msg="boom")
    before = list(w.db.conn.iterdump())

    monkeypatch.setattr("sys.argv", ["main.py", "--dry-run", "--cam", "0", "--json"])
    w.cli.main()
    raw = capsys.readouterr().out
    payload = json.loads(raw)

    assert list(w.db.conn.iterdump()) == before
    scan_spy.assert_not_called()
    assert payload["read_only"] is True
    actions = {g["date"]: g["action"] for g in payload["groups"]}
    assert actions == {"20260901": "SKIP_COMPLETED", "20260902": "RETRY_FAILED"}


def test_cli_exclude_migrate_failed_clean_temp_and_doctor_json(cli_workspace, monkeypatch, capsys, tmp_path):
    """Verify --exclude, --migrate-root, --failed, standalone --clean-temp, and --doctor --json."""
    from unittest.mock import MagicMock

    w = cli_workspace
    # 1. --exclude marks file SKIPPED_EXCLUDED
    monkeypatch.setattr("sys.argv", ["main.py", "--exclude", "cam0_20260901.mp4", "--exclude-reason", "CORRUPT_HEADER", "--json"])
    w.cli.main()
    excl = json.loads(capsys.readouterr().out)
    assert excl["excluded"] is True and excl["reason"] == "CORRUPT_HEADER"
    task = w.db.get_file_task("cam0_20260901.mp4")
    assert task["prescreen_status"] == "SKIPPED_EXCLUDED"

    # 2. --failed only executes failed groups
    w.db.set_render_status("20260901", 1, "COMPLETED")
    w.db.set_render_status("20260902", 1, "FAILED", error_msg="retry me")
    monkeypatch.setattr("sys.argv", ["main.py", "--cam", "1", "--failed", "--no-tui"])
    w.cli.main()
    assert [(c.args[1], c.args[2]) for c in w.processor.call_args_list] == [("20260902", 1)]

    # 3. Standalone --clean-temp --no-tui exits without running pipeline
    run_pipe_spy = MagicMock(side_effect=AssertionError("standalone --clean-temp must not run pipeline"))
    monkeypatch.setattr(w.cli, "run_pipeline", run_pipe_spy)
    monkeypatch.setattr("sys.argv", ["main.py", "--clean-temp", "--no-tui"])
    w.cli.main()
    w.cleanup.assert_called_with(clean_batches=True)
    run_pipe_spy.assert_not_called()
    capsys.readouterr()

    # 4. --migrate-root rewrites stored path prefixes via CLI
    w.db.add_file_task(r"Z:\OldRoot\cam0\01_20260903000000_20260903000100.mp4", 0, "20260903", "20260903000000", "20260903000100", 60)
    monkeypatch.setattr("sys.argv", ["main.py", "--migrate-root", r"Z:\OldRoot", r"Y:\NewRoot", "--json"])
    w.cli.main()
    mig_payload = json.loads(capsys.readouterr().out)
    assert mig_payload["file_tasks_updated"] == 1
    assert w.db.get_file_task(r"Y:\NewRoot\cam0\01_20260903000000_20260903000100.mp4") is not None

    # 5. --doctor --json outputs valid JSON
    import src.ui.doctor as doctor_mod
    monkeypatch.setattr(doctor_mod, "run_system_doctor", lambda: {
        "python": {"passed": True, "version": "3.12", "packages": {}},
        "ffmpeg": {"passed": True, "version": "test", "nvenc": True, "qsv": True},
        "gpu": {"cuda_available": True, "devices": [{"name": "RTX 4060", "vram_gb": 8.0}]},
        "storage": {"inputs": [], "output_free_gb": 200, "output_min_gb": 20, "disk_ok": True},
        "model": {"exists": True, "model_path": "yolo.pt", "size_mb": 6.0},
    })
    monkeypatch.setattr("sys.argv", ["main.py", "--doctor", "--json"])
    w.cli.main()
    doc_payload = json.loads(capsys.readouterr().out)
    assert doc_payload["passed"] is True and doc_payload["ffmpeg"]["nvenc"] is True


def test_dashboard_multi_worker_batch_progress_and_summary_excludes_skipped_speedup(monkeypatch, capsys):
    """Wide dashboard shows multiple active render workers + batch_progress; batch summary excludes SKIPPED speedup."""
    from io import StringIO
    from rich.console import Console
    from src.core.run_observation import RunObservation
    from src.ui import dashboard, print_batch_summary_table

    screen = Console(file=StringIO(), width=140)
    monkeypatch.setattr(dashboard, "console", screen)
    monkeypatch.setattr("src.hardware.scheduler.get_nv_vram_info", lambda: {"used_mb": 1200, "total_mb": 8192})

    dash = PipelineDashboard("20260903", 0, total_prescreen=100, enabled=False, cam_name="育儿房", batch_progress="[2/5]")
    dash.prescreen_done = 50
    dash.last_prescreen_speed = "10.0文件/s"
    dash.last_render_speed = "8.5s/批"
    run = dash.observation = RunObservation("20260903", 0)
    run.batch(1, "running", worker="nv_0")
    run.batch(2, "running", worker="qsv_0")
    with screen.capture() as cap:
        screen.print(dash._generate_view())
    rendered = cap.get()
    assert "[2/5]" in rendered
    assert "nv_0" in rendered and "qsv_0" in rendered
    assert "10.0文件/s" in rendered and "8.5s/批" in rendered

    # Batch summary table: 1 executed day (1000s input / 100s wall = 10.0x) + 1 skipped day (86400s input / 0.05s wall)
    monkeypatch.setattr(dashboard, "console", Console(width=220))
    print_batch_summary_table([
        {
            "date": "20260901", "cam_index": 0, "cam_name": "baby_room", "total_files": 10,
            "input_duration_s": 86400.0, "vlog_duration_s": 1200.0, "condensation_ratio": 72.0,
            "output_size_mb": 2000.0, "wall_clock_s": 0.05, "speedup_x": 1728000.0, "status": "SKIPPED",
        },
        {
            "date": "20260902", "cam_index": 0, "cam_name": "baby_room", "total_files": 10,
            "input_duration_s": 1000.0, "vlog_duration_s": 100.0, "condensation_ratio": 10.0,
            "output_size_mb": 200.0, "wall_clock_s": 100.0, "speedup_x": 10.0, "status": "SUCCESS",
        },
    ])
    summary_text = capsys.readouterr().out
    assert "1 成功 · 1 跳过" in summary_text
    assert "10.0×" in summary_text
    assert "1728000" not in summary_text


def test_cli_rejects_nonpositive_days_and_conflicting_dry_run_modes(cli_workspace, monkeypatch):
    """--days <= 0 and contradictory --dry-run + mutating flag combinations exit 2 without DB mutation."""
    from types import SimpleNamespace
    from src.ui import build_arg_parser, resolve_cli_dates

    parser = build_arg_parser()
    for bad in ("0", "-1"):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--days", bad])
        assert exc_info.value.code == 2
    with pytest.raises(ValueError):
        resolve_cli_dates(SimpleNamespace(date=None, date_range=None, days=0))

    w = cli_workspace
    before = list(w.db.conn.iterdump())
    for bad_argv in (
        ["main.py", "--dry-run", "--exclude", "cam0_20260901.mp4"],
        ["main.py", "--dry-run", "--migrate-root", "A", "B"],
        ["main.py", "--dry-run", "--scan"],
        ["main.py", "--status", "--reanalyze"],
        ["main.py", "--all"],
        ["main.py", "--json"],
        ["main.py", "--scan", "--json"],
    ):
        monkeypatch.setattr("sys.argv", bad_argv)
        with pytest.raises(SystemExit) as exc_info:
            w.cli.main()
        assert exc_info.value.code == 2
    assert list(w.db.conn.iterdump()) == before


def test_archive_queries_surface_read_failure(cli_workspace):
    import sqlite3
    from src.ui import build_status_report, build_dry_run_plan

    db = cli_workspace.db
    db.set_render_status("20260901", 1, "COMPLETED")
    def deny_render_read(action, table, column, schema, origin):
        return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == "render_tasks" else sqlite3.SQLITE_OK

    db.conn.set_authorizer(deny_render_read)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            build_status_report(db)
        with pytest.raises(sqlite3.DatabaseError):
            build_dry_run_plan(db, groups=[("20260901", 1)])
    finally:
        db.conn.set_authorizer(None)


def test_cli_dry_run_and_status_keep_v0_db_untouched_and_handle_missing_db(tmp_path, monkeypatch, capsys):
    """Real --dry-run and --status open SQLite read-only without upgrading user_version or creating DB."""
    import sqlite3
    import main as cli
    import src.core.database as db_mod

    # 1. Missing DB must not be created by --status or --dry-run
    missing_db = tmp_path / "not_created.db"
    monkeypatch.setattr(db_mod, "DB_PATH", missing_db)
    monkeypatch.setattr(cli, "load_config", lambda *a, **k: {})
    for argv in (["main.py", "--status", "--json"], ["main.py", "--dry-run", "--json"]):
        monkeypatch.setattr("sys.argv", argv)
        cli.main()
        payload = json.loads(capsys.readouterr().out)
        assert payload["groups"] == []
        assert not missing_db.exists()

    # 2. Existing user_version=0 DB stays at user_version=0 after --dry-run and --status
    v0_db = tmp_path / "real_v0.db"
    raw = sqlite3.connect(str(v0_db))
    try:
        raw.executescript(
            """
            CREATE TABLE file_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filepath TEXT UNIQUE NOT NULL,
                cam_index INTEGER NOT NULL,
                date TEXT NOT NULL,
                file_start_time TEXT NOT NULL,
                file_end_time TEXT NOT NULL,
                file_duration REAL DEFAULT 60.0,
                prescreen_status TEXT DEFAULT 'PENDING',
                analysis_status TEXT DEFAULT 'PENDING'
            );
            CREATE TABLE segments (id INTEGER PRIMARY KEY AUTOINCREMENT, file_id INTEGER NOT NULL, start_time REAL, end_time REAL, state TEXT);
            CREATE TABLE render_tasks (id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, cam_index INTEGER, status TEXT, output_file TEXT, error_msg TEXT);
            CREATE INDEX idx_segments_file ON segments(file_id);
            INSERT INTO file_tasks (filepath, cam_index, date, file_start_time, file_end_time)
            VALUES ('clip.mp4', 0, '20261110', '20261110000000', '20261110000100');
            INSERT INTO render_tasks (date, cam_index, status) VALUES ('20261110', 0, 'COMPLETED');
            PRAGMA user_version = 0;
            """
        )
        raw.commit()
    finally:
        raw.close()

    monkeypatch.setattr(db_mod, "DB_PATH", v0_db)
    for argv in (["main.py", "--dry-run", "--json"], ["main.py", "--status", "--json"]):
        monkeypatch.setattr("sys.argv", argv)
        cli.main()
        payload = json.loads(capsys.readouterr().out)
        group, = payload["groups"]
        assert group["render_status"] == "COMPLETED"
        if "--dry-run" in argv:
            assert group["action"] == "SKIP_COMPLETED"
        else:
            assert group["output_size_bytes"] is None

    check = sqlite3.connect(str(v0_db))
    try:
        assert check.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        check.close()


def test_unregistered_camera_alias_does_not_hit_another_registered_camera(tmp_path):
    """Configured alias not yet in camera_registry must raise ValueError instead of returning positional index 0."""
    from src.ui import resolve_cli_camera
    from src.core.database import VlogDatabase

    db = VlogDatabase(tmp_path / "unreg_alias.db")
    try:
        with db._lock:
            # Camera B is registered first at cam_index=0; Camera A is at position 0 in config but NOT in DB.
            db._camera_index("BBBBBBBBBBBB:channel0", 0)
            db.conn.commit()
        cfg = {
            "cameras": {
                "AAAAAAAAAAAA": {"alias": "unregistered_cam", "profile": "nursery"},
                "BBBBBBBBBBBB": {"alias": "registered_cam", "profile": "living"},
            }
        }
        assert resolve_cli_camera("registered_cam", db=db, config=cfg) == 0
        with pytest.raises(ValueError, match="不能为空"):
            resolve_cli_camera("   ", db=db, config=cfg)
        # Configured alias takes precedence even when it resembles another MAC suffix.
        cfg["cameras"]["AAAAAAAAAAAA"]["profile"] = "bbbb"
        with pytest.raises(ValueError, match="尚未登记"):
            resolve_cli_camera("bbbb", db=db, config=cfg)
        with pytest.raises(ValueError, match="尚未登记"):
            resolve_cli_camera("unregistered_cam", db=db, config=cfg)
    finally:
        db.close()


def test_cli_failed_reanalyze_executes_groups_whose_only_failure_was_file_task(cli_workspace, monkeypatch):
    """--failed --reanalyze resets slice-only FAILED groups to PENDING and still runs them."""
    w = cli_workspace
    # Mark only a file_task as FAILED (no render_tasks row at all)
    w.db.set_prescreen_result("cam1_20260902.mp4", "FAILED", error_msg="transient decode error")
    monkeypatch.setattr("sys.argv", ["main.py", "--cam", "1", "--failed", "--reanalyze", "--no-tui"])
    w.cli.main()

    assert w.db.get_file_task("cam1_20260902.mp4")["prescreen_status"] == "PENDING"
    assert [(c.args[1], c.args[2]) for c in w.processor.call_args_list] == [("20260902", 1)]


def test_failed_reanalysis_restarts_after_scan_and_day_interruption(cli_workspace, monkeypatch):
    from src.pipeline import filter_failed_groups

    w = cli_workspace
    source = "cam1_20260902.mp4"
    w.db.set_prescreen_result(source, "FAILED")
    args = ["main.py", "--cam", "1", "--failed", "--reanalyze", "--no-tui", "--no-render"]
    monkeypatch.setattr("sys.argv", args)
    with monkeypatch.context() as ctx:
        def unavailable(*args, **kwargs):
            raise OSError("disconnected during scan")
        ctx.setattr(w.cli, "scan_directory", unavailable)
        with pytest.raises(OSError, match="disconnected"):
            w.cli.main()
    assert w.db.get_file_task(source)["prescreen_status"] == "FAILED"
    w.processor.side_effect = [False, True]
    with pytest.raises(SystemExit):
        w.cli.main()
    key = [("20260902", 1)]
    assert w.db.get_file_task(source)["prescreen_status"] == "PENDING"
    assert filter_failed_groups(w.db, key) == key
    from src.ui import build_status_report
    assert [(g["date"], g["cam_index"]) for g in build_status_report(w.db, only_failed=True)["groups"]] == key
    w.db.set_prescreen_result(source, "STATIC")
    w.cli.main()
    assert w.db.get_file_task(source)["prescreen_status"] == "STATIC"
    assert filter_failed_groups(w.db, key) == []


def test_reanalysis_preview_blocks_whole_selection(cli_workspace, monkeypatch, capsys):
    w = cli_workspace
    w.db.set_render_status("20260901", 1, "COMPLETED")
    args = ["main.py", "--cam", "1", "--dry-run", "--reanalyze", "--json"]
    monkeypatch.setattr("sys.argv", args)
    w.cli.main()
    assert json.loads(capsys.readouterr().out)["action_counts"] == {
        "REQUIRES_FORCE_RENDER": 1, "BATCH_BLOCKED": 1,
    }
    monkeypatch.setattr("sys.argv", args + ["--force-render"])
    w.cli.main()
    assert json.loads(capsys.readouterr().out)["action_counts"] == {"REANALYZE_AND_RENDER": 2}
