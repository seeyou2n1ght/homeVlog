"""测试模块 1: 资产扫描器 (Scanner) 与数据库存储管理 (VlogDatabase).

覆盖：
1. 监控切片文件名解析 (parse_filename) 与异常格式防御；
2. 目录遍历扫描 (scan_directory) 与增量防重；
3. 数据库表结构初始化、WAL 模式与外键约束；
4. 任务状态机完整生命周期 (add_file_task -> prescreen -> analysis -> render)；
5. 多线程并发读写与 WAL 锁争用压力测试。
"""

import concurrent.futures
import sqlite3
import time
from pathlib import Path

import pytest

from src.core.database import VlogDatabase
from src.stages.scanner import parse_filename, scan_directory, get_date_cam_groups


class TestFilenameParsingAndScanner:
    """测试监控视频命名解析与扫描入库逻辑。"""

    def test_parse_filename_valid(self):
        filename = "00_20260901120000_20260901120500.mp4"
        meta = parse_filename(filename)
        assert meta is not None
        assert meta["cam_index"] == 0
        assert meta["file_start_time"] == "20260901120000"
        assert meta["file_end_time"] == "20260901120500"
        assert meta["date"] == "20260901"
        assert (meta["end_ts"] - meta["start_ts"]) == 300.0

    def test_parse_filename_invalid_formats(self):
        assert parse_filename("invalid_name.mp4") is None
        assert parse_filename("00_short_time.mp4") is None
        assert parse_filename("README.txt") is None
        assert parse_filename("") is None

    def test_parse_camera_dir(self):
        from src.stages.scanner import parse_camera_dir
        assert parse_camera_dir(r"\\192.168.5.8\LyuShare\XiaomiCamera_01_B888805AA3CD") == {
            "cam_id": "01",
            "mac": "B888805AA3CD",
        }
        assert parse_camera_dir("XiaomiCamera_02_6490C12345EF") == {
            "cam_id": "02",
            "mac": "6490C12345EF",
        }
        assert parse_camera_dir("C:/Footage/regular_folder") == {}
        assert parse_camera_dir("") == {}

    def test_resolve_camera_identity_three_tier_fallback(self):
        from src.stages.scanner import resolve_camera_identity
        mock_cfg = {"cameras": {"B888805AA3CD": "baby_room"}}

        # Tier 1: MAC 匹配且配置了别名
        disp, fid = resolve_camera_identity("XiaomiCamera_01_B888805AA3CD", cam_index=0, config=mock_cfg)
        assert disp == "baby_room (B888805AA3CD)"
        assert fid == "baby_room"

        # Tier 2: 提取到 MAC 但未配置别名 -> 回退至原生 MAC
        disp, fid = resolve_camera_identity("XiaomiCamera_02_6490C12345EF", cam_index=1, config=mock_cfg)
        assert disp == "6490C12345EF (Cam 1)"
        assert fid == "6490C12345EF"

        # Tier 3: 普通自定义文件夹 -> 回退至文件夹名
        disp, fid = resolve_camera_identity("C:/Footage/FrontDoor", cam_index=2, config=mock_cfg)
        assert disp == "FrontDoor (Cam 2)"
        assert fid == "FrontDoor"

        # Tier 3 极端兜底: 无意义名称 -> 回退至 Cam 编号
        disp, fid = resolve_camera_identity("C:/Footage/video", cam_index=3, config=mock_cfg)
        assert disp == "Cam 3"
        assert fid == "cam3"

    def test_camera_ui_name_priority(self):
        from src.stages.scanner import resolve_camera_ui_name

        path = "XiaomiCamera_01_B888805AA3CD"
        assert resolve_camera_ui_name(path, 0, {"cameras": {"B888805AA3CD": "育儿房"}}) == "育儿房"
        assert resolve_camera_ui_name(path, 0, {"cameras": {}}) == "摄像头 01"
        assert resolve_camera_ui_name("Camera_B888805AA3CD", 0, {"cameras": {}}) == "B888805AA3CD"
        assert resolve_camera_ui_name(None, 0) == "cam0"
        assert resolve_camera_ui_name(None, 2) == "cam2"
        assert resolve_camera_ui_name("", 1) == "cam1"
        assert resolve_camera_ui_name(Path("Camera_B888805AA3CD"), 0, {"cameras": {}}) == "B888805AA3CD"

    def test_resolve_output_filename_custom_templates(self):
        from src.stages.scanner import resolve_output_filename
        mock_cfg = {"cameras": {"B888805AA3CD": "baby_room"}}
        sample_path = r"\\192.168.5.8\LyuShare\XiaomiCamera_01_B888805AA3CD\00_20260402000000_20260402000500.mp4"

        # 默认模式：{date}_{mac}
        name1 = resolve_output_filename("DailyVlog_{date}_{mac}.mp4", "20260402", 0, sample_path, mock_cfg)
        assert name1 == "DailyVlog_20260402_B888805AA3CD.mp4"

        # 语义机位模式：{date}_{camera}
        name2 = resolve_output_filename("DailyVlog_{date}_{camera}.mp4", "20260402", 0, sample_path, mock_cfg)
        assert name2 == "DailyVlog_20260402_baby_room.mp4"

        # 传统编号模式：{date}_cam{index}
        name3 = resolve_output_filename("DailyVlog_{date}_cam{index}.mp4", "20260402", 0, sample_path, mock_cfg)
        assert name3 == "DailyVlog_20260402_cam0.mp4"

        # 自由组合模式：{date}_{camera}_{mac}_#cam{index}
        name4 = resolve_output_filename("{date}_{camera}_{mac}_#cam{index}.mp4", "20260402", 0, sample_path, mock_cfg)
        assert name4 == "20260402_baby_room_B888805AA3CD_#cam0.mp4"

        # 无 MAC 兜底降级
        fallback_path = "C:/Footage/regular_folder/00_20260402000000_20260402000500.mp4"
        name5 = resolve_output_filename("DailyVlog_{date}_{mac}.mp4", "20260402", 1, fallback_path, mock_cfg)
        assert name5 == "DailyVlog_20260402_cam1.mp4"

    def test_get_input_dirs_polymorphic(self):
        from src.core.utils import get_input_dirs
        # 1. 列表格式
        cfg1 = {"paths": {"input_dirs": ["/nas/cam1", "/nas/cam2"]}}
        assert get_input_dirs(cfg1) == ["/nas/cam1", "/nas/cam2"]

        # 2. 单字符串格式
        cfg2 = {"paths": {"input_dirs": "/nas/cam1"}}
        assert get_input_dirs(cfg2) == ["/nas/cam1"]

        # 3. 兼容旧 key
        cfg3 = {"paths": {"input_dir": "/nas/cam_old"}}
        assert get_input_dirs(cfg3) == ["/nas/cam_old"]

        # 4. 空值安全
        assert get_input_dirs({}) == []


    def test_scan_directory_incremental_and_groups(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.stages.scanner.load_config", lambda: {
            "recovery": {"skip_today": False, "scanner_freeze_minutes": 0}
        })
        db_path = tmp_path / "test_vlog.db"
        db = VlogDatabase(db_path=db_path)
        try:
            # 创建虚拟监控文件
            input_dir = tmp_path / "camera_footage"
            input_dir.mkdir()
            f1 = input_dir / "00_20260901080000_20260901080500.mp4"
            f2 = input_dir / "00_20260901080500_20260901081000.mp4"
            f3 = input_dir / "01_20260902090000_20260902090500.mp4"
            f_junk = input_dir / "unrelated_video.mp4"

            for f in [f1, f2, f3, f_junk]:
                f.write_bytes(b"dummy")

            # 首次扫描
            res = scan_directory(db, input_dir=str(input_dir))
            assert res.added == 3

            # 验证分组
            groups = get_date_cam_groups(db)
            assert ("20260901", 0) in groups
            assert ("20260902", 1) in groups
            assert len(groups) == 2

            # 重复扫描：验证数据库中无重复数据产生
            tasks_before = db.get_all_file_tasks_for_date("20260901", 0)
            scan_directory(db, input_dir=str(input_dir))
            tasks_after = db.get_all_file_tasks_for_date("20260901", 0)
            assert len(tasks_before) == len(tasks_after) == 2
        finally:
            db.close()

    def test_scan_multiple_directories(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.stages.scanner.load_config", lambda: {
            "recovery": {"skip_today": False, "scanner_freeze_minutes": 0}
        })
        db_path = tmp_path / "test_multi.db"
        db = VlogDatabase(db_path=db_path)
        try:
            dir1 = tmp_path / "XiaomiCamera_01_B888805AA3CD"
            dir2 = tmp_path / "XiaomiCamera_02_6490C12345EF"
            dir1.mkdir()
            dir2.mkdir()
            (dir1 / "00_20260901080000_20260901080500.mp4").write_bytes(b"dummy1")
            (dir2 / "01_20260901080000_20260901080500.mp4").write_bytes(b"dummy2")

            res = scan_directory(db, input_dir=[str(dir1), str(dir2)])
            assert res.added == 2
            groups = get_date_cam_groups(db)
            assert ("20260901", 0) in groups
            assert ("20260901", 1) in groups
        finally:
            db.close()


def test_scan_failure_preserves_registered_files_and_can_resume(tmp_path, monkeypatch, caplog):
    import src.stages.scanner as scanner
    monkeypatch.setattr(scanner, "load_config", lambda: {"recovery": {"scanner_freeze_minutes": 0}})
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    name = "00_20260901080000_20260901080500.mp4"
    (first / name).write_bytes(b"dummy")
    db = VlogDatabase(tmp_path / "scan.db")
    try:
        with pytest.raises(FileNotFoundError):
            scanner.scan_directory(db, [str(first), str(second)])
        assert db.conn.execute("SELECT count(*) FROM file_tasks").fetchone()[0] == 1
        assert "扫描失败" in caplog.text
        second.mkdir()
        (second / name).write_bytes(b"dummy")
        result = scanner.scan_directory(db, [str(first), str(second)])
        assert result.added == 1 and result.skipped == 1
        assert not any(t.name == "scan-progress" for t in __import__("threading").enumerate())
    finally:
        db.close()


def test_scan_database_failure_is_resumable_and_duplicates_do_not_write(tmp_path, monkeypatch):
    import src.stages.scanner as scanner
    monkeypatch.setattr(scanner, "load_config", lambda: {"recovery": {"scanner_freeze_minutes": 0}})
    roots = [tmp_path / "first", tmp_path / "second"]
    for root in roots:
        root.mkdir()
        (root / "00_20260901080000_20260901080500.mp4").touch()
    db = VlogDatabase(tmp_path / "scan.db")
    try:
        db.conn.execute("""CREATE TRIGGER fail_second BEFORE INSERT ON file_tasks
                           WHEN (SELECT count(*) FROM file_tasks) = 1
                           BEGIN SELECT RAISE(ABORT, 'registration failed'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="registration failed"):
            scan_directory(db, roots)
        assert db.conn.execute("SELECT count(*) FROM file_tasks").fetchone()[0] == 1
        db.conn.execute("DROP TRIGGER fail_second")
        assert scan_directory(db, roots) == scanner.ScanResult(1, 1, 0)
        writes = db.conn.total_changes
        assert scan_directory(db, roots) == scanner.ScanResult(0, 2, 0)
        assert db.conn.total_changes == writes
        assert db.conn.execute("SELECT seq FROM sqlite_sequence WHERE name='file_tasks'").fetchone()[0] == 2
    finally:
        db.close()


@pytest.mark.parametrize("unreadable", ["source", "model"])
def test_unverified_identity_preserves_day_until_retry(tmp_path, monkeypatch, unreadable):
    from src.core.identity import processing_fingerprint
    db = VlogDatabase(tmp_path / "identity.db")
    date = "20260901"
    model = tmp_path / "optional.pt"
    config = {"yolo": {"model_path": str(model)}}
    sources = [tmp_path / name for name in ("a.mp4", "b.mp4")]
    try:
        for source in sources:
            source.write_bytes(b"source")
            db.add_file_task(str(source), 0, date, date+"080000", date+"080100", 60)
            db.set_prescreen_result(str(source), "SUSPICIOUS")
            db.set_analysis_result(str(source), [{"start": 0, "end": 60, "state": "DYNAMIC"}])
            db.set_processing_fingerprint(str(source), processing_fingerprint(source, config))
        db.set_render_status(date, 0, "COMPLETED")
        sources[0].write_bytes(b"changed source")
        before = db.get_all_file_tasks_for_date(date, 0)
        blocked = sources[1] if unreadable == "source" else model
        original_stat = Path.stat
        def denied(path, *args, **kwargs):
            if path == blocked:
                raise PermissionError("identity offline")
            return original_stat(path, *args, **kwargs)
        with monkeypatch.context() as context:
            context.setattr(Path, "stat", denied)
            with pytest.raises(PermissionError, match="identity offline"):
                db.invalidate_stale_results(date, 0, config)
        assert db.get_all_file_tasks_for_date(date, 0) == before
        assert db.is_render_completed(date, 0)
        assert db.invalidate_stale_results(date, 0, config) == 1
        assert not db.is_render_completed(date, 0)
        changed, retained = db.get_all_file_tasks_for_date(date, 0)
        assert changed["segments"] == [] and changed["prescreen_status"] == "PENDING"
        assert retained == before[1]
    finally:
        db.close()


@pytest.mark.parametrize("freeze_minutes", [0, 10])
def test_scan_only_reads_attributes_when_freeze_check_requires_them(tmp_path, monkeypatch, caplog, freeze_minutes):
    from contextlib import nullcontext
    from unittest.mock import Mock
    import src.stages.scanner as scanner
    entry = Mock()
    entry.name = "00_20260901080000_20260901080500.mp4"
    entry.path = str(tmp_path / entry.name)
    entry.is_file.return_value = True
    entry.stat.side_effect = PermissionError("NAS attributes unavailable")
    monkeypatch.setattr(scanner, "load_config", lambda: {"recovery": {"scanner_freeze_minutes": freeze_minutes}})
    monkeypatch.setattr(scanner.os, "scandir", lambda _path: nullcontext(iter([entry])))
    db = VlogDatabase(tmp_path / "scan.db")
    try:
        if freeze_minutes:
            with pytest.raises(PermissionError):
                scanner.scan_directory(db, str(tmp_path))
            assert entry.path in caplog.text
            assert db.conn.execute("SELECT count(*) FROM file_tasks").fetchone()[0] == 0
        else:
            assert scanner.scan_directory(db, str(tmp_path)).added == 1
            entry.stat.assert_not_called()
    finally:
        db.close()


def test_blocking_nas_enumeration_reports_heartbeat_and_stops_reporter(tmp_path, monkeypatch, caplog):
    import threading
    import logging
    import src.stages.scanner as scanner
    caplog.set_level(logging.INFO, logger="homevlog")
    entered, reported, release = threading.Event(), threading.Event(), threading.Event()
    original_scandir = scanner.os.scandir
    original_progress = scanner._ScanProgress
    monkeypatch.setattr(scanner, "_ScanProgress", lambda: original_progress(interval_s=0.01))
    monkeypatch.setattr(scanner, "load_config", lambda: {"recovery": {"scanner_freeze_minutes": 0}})
    def blocked(path):
        entered.set()
        assert release.wait(2)
        return original_scandir(path)
    monkeypatch.setattr(scanner.os, "scandir", blocked)
    records = []
    class Capture(logging.Handler):
        def emit(self, record):
            if "扫描仍在进行" in record.getMessage():
                records.append(record)
                reported.set()
    capture = Capture()
    scanner.logger.addHandler(capture)
    db = VlogDatabase(tmp_path / "scan.db")
    errors = []
    def run():
        try:
            scanner.scan_directory(db, str(tmp_path))
        except BaseException as exc:
            errors.append(exc)
    worker = threading.Thread(target=run)
    try:
        worker.start()
        assert entered.wait(1) and reported.wait(1)
        assert "枚举目录" in records[0].getMessage()
        assert records[0].startup_progress
    finally:
        release.set()
        worker.join(3)
        scanner.logger.removeHandler(capture)
        db.close()
    assert not errors and not worker.is_alive()
    assert not any(t.name == "scan-progress" for t in threading.enumerate())


class TestVlogDatabaseLifecycle:
    """测试任务生命周期状态流转与更新。"""

    def test_task_state_transitions(self, tmp_path):
        db_path = tmp_path / "test_lifecycle.db"
        db = VlogDatabase(db_path=db_path)
        try:
            filepath = "00_20260901100000_20260901100500.mp4"
            db.add_file_task(filepath, 0, "20260901", "20260901100000", "20260901100500", 300.0)

            # 1. 初始为 PENDING
            tasks = db.get_all_file_tasks_for_date("20260901", 0)
            assert len(tasks) == 1
            assert tasks[0]["filepath"] == filepath
            assert tasks[0]["prescreen_status"] == "PENDING"
            assert db.get_pending_file_count_for_date("20260901", 0) == 1

            # 2. 预筛标记为 SUSPICIOUS
            db.set_prescreen_result(filepath, "SUSPICIOUS", '{"diff": 15}')
            tasks = db.get_all_file_tasks_for_date("20260901", 0)
            assert tasks[0]["prescreen_status"] == "SUSPICIOUS"
            assert db.get_pending_file_count_for_date("20260901", 0) == 1

            # 3. 详细分析标记为 ANALYZED
            db.set_analysis_result(filepath, "ANALYZED", '[{"start": 0, "end": 10, "label": "DYNAMIC"}]')
            tasks = db.get_all_file_tasks_for_date("20260901", 0)
            assert tasks[0]["analysis_status"] == "ANALYZED"
            assert db.get_pending_file_count_for_date("20260901", 0) == 0

            # 4. 渲染任务生命周期
            db.upsert_render_task("20260901", 0, "PENDING")
            assert not db.is_render_completed("20260901", 0)
            db.set_render_status("20260901", 0, "RENDERING")
            db.set_render_status("20260901", 0, "COMPLETED", output_file="DailyVlog_20260901_cam0.mp4")
            assert db.is_render_completed("20260901", 0)

            # 5. 音频元数据更新与截断时空同步
            db.set_file_metadata(filepath, has_audio=1)
            all_tasks = db.get_all_file_tasks_for_date("20260901", 0)
            assert all_tasks[0]["has_audio"] == 1
            assert all_tasks[0]["duration_verified"] == 0
            # 模拟截断流校准: 300s -> 58.0s，file_end_time 必须从 100500 精准同步为 100058
            db.set_file_metadata(filepath, has_audio=1, duration=58.0)
            all_tasks = db.get_all_file_tasks_for_date("20260901", 0)
            assert all_tasks[0]["file_duration"] == 58.0
            assert all_tasks[0]["file_end_time"] == "20260901100058"
            assert all_tasks[0]["duration_verified"] == 1

            # 6. 异常坏片受控排除
            assert db.exclude_file_task(filepath, reason="CORRUPTED_PHYSICAL_MEDIA")
            all_tasks = db.get_all_file_tasks_for_date("20260901", 0)
            assert all_tasks[0]["prescreen_status"] == "SKIPPED_EXCLUDED"
            assert all_tasks[0]["analysis_status"] == "SKIPPED_EXCLUDED"
            assert "CORRUPTED" in all_tasks[0]["error_msg"]

        finally:
            db.close()

    def test_reset_failed_tasks_self_healing(self, tmp_path):
        """FAILED 预筛/分析任务自动重置为 PENDING，retry_count 上限后不再重置。"""
        db_path = tmp_path / "test_reset.db"
        db = VlogDatabase(db_path=db_path)
        try:
            db.add_file_task("f1.mp4", 0, "20260901", "20260901100000", "20260901100500", 300.0)
            db.add_file_task("f2.mp4", 0, "20260901", "20260901100500", "20260901101000", 300.0)
            db.set_prescreen_result("f1.mp4", "FAILED", "")
            db.set_prescreen_result("f2.mp4", "SUSPICIOUS", "")
            db.set_analysis_result("f2.mp4", "FAILED", "")

            res = db.reset_failed_tasks("20260901", 0, max_retries=2)
            assert res == {"prescreen": 1, "analysis": 1}
            assert db.get_pending_file_count_for_date("20260901", 0) == 2

            # 再次失败并重置：retry_count 达到上限后不再重置
            db.set_prescreen_result("f1.mp4", "FAILED", "")
            db.reset_failed_tasks("20260901", 0, max_retries=2)
            db.set_prescreen_result("f1.mp4", "FAILED", "")
            res = db.reset_failed_tasks("20260901", 0, max_retries=2)
            assert res["prescreen"] == 0
            tasks = db.get_all_file_tasks_for_date("20260901", 0)
            assert tasks[0]["prescreen_status"] == "FAILED"
        finally:
            db.close()

    def test_failure_reasons_are_persisted_and_cleared(self, tmp_path):
        db = VlogDatabase(tmp_path / "reasons.db")
        try:
            db.add_file_task("clip.mp4", 0, "20260901", "20260901000000", "20260901000100", 60)
            db.set_prescreen_result("clip.mp4", "FAILED", error_msg="invalid media")
            assert db.get_file_task("clip.mp4")["error_msg"] == "invalid media"
            db.reset_failed_tasks("20260901", 0)
            assert db.get_file_task("clip.mp4")["error_msg"] is None
            db.set_render_status("20260901", 0, "FAILED", error_msg="batch validation failed")
            assert db.conn.execute("SELECT error_msg FROM render_tasks").fetchone()[0] == "batch validation failed"
            db.upsert_render_task("20260901", 0, "RENDERING")
            assert db.conn.execute("SELECT error_msg FROM render_tasks").fetchone()[0] is None
            db.set_render_status("20260901", 0, "COMPLETED", output_file="out.mp4")
            assert db.conn.execute("SELECT error_msg FROM render_tasks").fetchone()[0] is None
        finally:
            db.close()

    def test_concurrent_read_write_wal_safety(self, tmp_path):
        """高并发多线程读写，验证 WAL 模式下数据库绝无死锁。"""
        db_path = tmp_path / "test_wal_concurrency.db"
        db = VlogDatabase(db_path=db_path)

        def worker(w_id: int):
            local_db = VlogDatabase(db_path=db_path)
            try:
                for i in range(20):
                    fp = f"cam0_{w_id:02d}_{i:04d}.mp4"
                    local_db.add_file_task(fp, 0, "20260901", "20260901000000", "20260901000500", 300.0)
                    local_db.set_prescreen_result(fp, "STATIC" if i % 2 == 0 else "SUSPICIOUS", "{}")
                    _ = local_db.get_all_file_tasks_for_date("20260901", 0)
            finally:
                local_db.close()

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(worker, w) for w in range(8)]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()

        all_tasks = db.get_all_file_tasks_for_date("20260901", 0)
        assert len(all_tasks) == 8 * 20
        db.close()


class TestSegmentsTableLifecycle:
    """测试 segments 关系表规范化读写、人工审核打标与时间轴反向纠偏生效"""

    def test_segments_table_relational_lifecycle(self, tmp_path):
        from src.stages.timeline import build_timeline_from_rows
        from src.algorithms.segment import Segment

        db_path = tmp_path / "test_segments.db"
        db = VlogDatabase(db_path=db_path)
        try:
            fp = "test_cam0_20260901100000_20260901100500.mp4"
            db.add_file_task(fp, 0, "20260901", "20260901100000", "20260901100500", 300.0)

            # 模拟 Analysis 产出 3 个切片
            sample_segments = [
                Segment(start_time=0.0, end_time=10.0, state="STATIC", source_file=fp, file_start_offset=0.0, max_energy=0.5, avg_confidence=0.0),
                Segment(start_time=10.0, end_time=40.0, state="DYNAMIC", source_file=fp, file_start_offset=0.0, max_energy=5.5, avg_confidence=0.0),
                Segment(start_time=40.0, end_time=300.0, state="STATIC", source_file=fp, file_start_offset=0.0, max_energy=1.8, avg_confidence=0.0),
            ]
            db.set_analysis_result(fp, "ANALYZED", sample_segments)

            # 1. 验证 segments 关系表规范化查询 (JOIN 动态计算 duration 与关联字段)
            segs = db.get_segments_for_file(fp)
            assert len(segs) == 3
            assert segs[0]["state"] == "STATIC"
            assert segs[1]["state"] == "DYNAMIC"
            assert segs[1]["max_energy"] == 5.5
            assert segs[1]["duration"] == 30.0
            assert segs[1]["filepath"] == fp
            assert segs[1]["date"] == "20260901"
            assert segs[1]["cam_index"] == 0

            # 2. 验证按日期聚合查询
            date_segs = db.get_all_segments_for_date("20260901", 0)
            assert len(date_segs) == 3
            assert date_segs[1]["duration"] == 30.0
            assert date_segs[1]["filepath"] == fp

            # 3. 验证极速短路动态性判定原语
            assert db.has_dynamic_segments_for_file(fp) is True
            assert db.get_dynamic_duration_for_file(fp) == 30.0

            # 4. 验证时间轴生成消费
            timeline = build_timeline_from_rows(db.get_all_file_tasks_for_date("20260901", 0), "20260901")
            dynamic_timeline_segs = [t for t in timeline if t.state == "DYNAMIC"]
            assert len(dynamic_timeline_segs) == 1
            assert dynamic_timeline_segs[0].duration == 30.0
        finally:
            db.close()

    def test_empty_analysis_replaces_old_segments_and_bad_json_fails(self, tmp_path):
        from src.algorithms.segment import Segment

        db = VlogDatabase(tmp_path / "replace.sqlite")
        fp = "clip.mp4"
        db.add_file_task(fp, 0, "20260901", "20260901000000", "20260901000100", 60)
        db.set_analysis_result(fp, [Segment(0, 60, "DYNAMIC", fp)])
        assert len(db.get_segments_for_file(fp)) == 1
        db.set_analysis_result(fp, "ANALYZED", [])
        assert db.get_segments_for_file(fp) == []
        with pytest.raises(ValueError):
            db.set_analysis_result(fp, "ANALYZED", "{broken")
        db.close()

    def test_file_task_query_can_be_scoped_to_render_batch(self, tmp_path):
        db = VlogDatabase(tmp_path / "scoped.sqlite")
        for index in range(3):
            fp = f"clip_{index}.mp4"
            db.add_file_task(fp, 0, "20260901", f"20260901000{index}00", f"20260901000{index}59", 59)
        rows = db.get_all_file_tasks_for_date("20260901", 0, filepaths=["clip_1.mp4"])
        assert [row["filepath"] for row in rows] == ["clip_1.mp4"]
        db.close()


def test_exclusion_claim_and_late_worker_results_preserve_human_terminal_state(tmp_path):
    from src.core.process_lock import database_day_lease
    from src.stages.timeline import build_timeline_from_rows
    path = tmp_path / 'tasks.db'
    worker, reviewer = VlogDatabase(path), VlogDatabase(path)
    try:
        fp = str(tmp_path / 'source.mp4')
        worker.add_file_task(fp, 0, '20260901', '20260901100000', '20260901100100', 60)
        worker.set_analysis_result(fp, segments=[{'start_time': 0, 'end_time': 60, 'state': 'DYNAMIC'}])
        with database_day_lease(path, '20260901', 0):
            with pytest.raises(RuntimeError, match='already owned'):
                reviewer.exclude_file_task(fp)
        assert reviewer.exclude_file_task(fp, 'human reason')
        for audio in (None, 1):
            worker.set_prescreen_result(fp, 'SUSPICIOUS', has_audio=audio)
        worker.set_analysis_result(fp, segments=[{'start_time': 1, 'end_time': 2, 'state': 'STATIC'}])
        row = worker.get_all_file_tasks_for_date('20260901', 0)[0]
        assert row['prescreen_status'] == row['analysis_status'] == 'SKIPPED_EXCLUDED'
        assert row['error_msg'] == 'human reason'
        assert row['segments'][0]['end_time'] == 60
        assert build_timeline_from_rows([row], '20260901', config={}, resolve_presence=False) == []
        assert not reviewer.exclude_file_task('unknown')

    finally:
        worker.close()
        reviewer.close()


def test_legacy_database_rejected_before_schema_changes(tmp_path):
    db_path = tmp_path / "legacy.db"
    legacy = sqlite3.connect(db_path)
    try:
        with legacy:
            legacy.execute("CREATE TABLE file_tasks (analysis_segments TEXT)")
            legacy.execute("INSERT INTO file_tasks VALUES ('[]')")
    finally:
        legacy.close()
    original = db_path.read_bytes()
    original_entries = set(tmp_path.iterdir())

    with pytest.raises(RuntimeError, match="Back up and move the existing database"):
        VlogDatabase(db_path)

    assert db_path.read_bytes() == original
    assert set(tmp_path.iterdir()) == original_entries


def test_foreign_key_pragma_enabled(tmp_path):
    """Verify PRAGMA foreign_keys is enabled (1) upon database connection."""
    db_path = tmp_path / "test_fk_pragma.db"
    db = VlogDatabase(db_path=db_path)
    try:
        row = db.conn.execute("PRAGMA foreign_keys;").fetchone()
        assert row is not None
        assert row[0] == 1, f"Expected PRAGMA foreign_keys to be 1, got {row[0]}"
    finally:
        db.close()


def test_foreign_key_constraint_enforcement_on_insert(tmp_path):
    """Verify inserting a segment with a non-existent file_id raises sqlite3.IntegrityError."""
    db_path = tmp_path / "test_fk_enforce.db"
    db = VlogDatabase(db_path=db_path)
    try:
        non_existent_file_id = 999999
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY constraint failed"):
            with db._lock:
                db.conn.execute(
                    """INSERT INTO segments (file_id, start_time, end_time, state)
                       VALUES (?, ?, ?, ?)""",
                    (non_existent_file_id, 0.0, 10.0, "DYNAMIC"),
                )
                db.conn.commit()
    finally:
        db.close()


def test_foreign_key_on_delete_cascade_segments(tmp_path):
    """Verify deleting a file_tasks row automatically cascades and deletes all associated segments."""
    db_path = tmp_path / "test_cascade.db"
    db = VlogDatabase(db_path=db_path)
    try:
        filepath = "camera01_20261110_100000.mp4"
        db.add_file_task(
            filepath=filepath,
            cam_index=0,
            date="20261110",
            file_start_time="20261110100000",
            file_end_time="20261110100500",
            file_duration=300.0,
        )

        segments_data = [
            {"start_time": 0.0, "end_time": 10.0, "state": "DYNAMIC", "max_energy": 5.0, "avg_confidence": 0.9},
            {"start_time": 10.0, "end_time": 30.0, "state": "STATIC", "max_energy": 0.1, "avg_confidence": 0.0},
            {"start_time": 30.0, "end_time": 45.0, "state": "DYNAMIC", "max_energy": 7.2, "avg_confidence": 0.95},
        ]
        db.set_analysis_result(filepath, "ANALYZED", segments_data)

        segments_before = db.get_segments_for_file(filepath)
        assert len(segments_before) == 3
        total_segs = db.conn.execute("SELECT count(*) FROM segments").fetchone()[0]
        assert total_segs == 3

        with db._lock:
            db.conn.execute("DELETE FROM file_tasks WHERE filepath=?", (filepath,))
            db.conn.commit()

        total_segs_after = db.conn.execute("SELECT count(*) FROM segments").fetchone()[0]
        assert total_segs_after == 0, f"Expected 0 segments after parent delete, found {total_segs_after}"
        assert len(db.get_segments_for_file(filepath)) == 0
    finally:
        db.close()


def test_foreign_key_cascade_scoped_to_deleted_file(tmp_path):
    """Verify deleting one file_task only cascades its own segments, preserving other files' segments."""
    db_path = tmp_path / "test_cascade_scoped.db"
    db = VlogDatabase(db_path=db_path)
    try:
        f1 = "camera01_file1.mp4"
        f2 = "camera01_file2.mp4"

        db.add_file_task(f1, 0, "20261110", "20261110100000", "20261110100500", 300.0)
        db.add_file_task(f2, 0, "20261110", "20261110100500", "20261110101000", 300.0)

        db.set_analysis_result(f1, "ANALYZED", [
            {"start_time": 0.0, "end_time": 15.0, "state": "DYNAMIC"},
            {"start_time": 15.0, "end_time": 30.0, "state": "STATIC"},
        ])
        db.set_analysis_result(f2, "ANALYZED", [
            {"start_time": 0.0, "end_time": 20.0, "state": "DYNAMIC"},
        ])

        assert db.conn.execute("SELECT count(*) FROM segments").fetchone()[0] == 3

        with db._lock:
            db.conn.execute("DELETE FROM file_tasks WHERE filepath=?", (f1,))
            db.conn.commit()

        assert len(db.get_segments_for_file(f1)) == 0
        f2_segs = db.get_segments_for_file(f2)
        assert len(f2_segs) == 1
        assert f2_segs[0]["duration"] == 20.0
        assert db.conn.execute("SELECT count(*) FROM segments").fetchone()[0] == 1
    finally:
        db.close()


def test_foreign_key_persistence_across_reconnect(tmp_path):
    """Verify foreign key enforcement and cascade delete persist across database reconnection."""
    db_path = tmp_path / "test_reconnect.db"

    db1 = VlogDatabase(db_path=db_path)
    try:
        fp = "clip_persistent.mp4"
        db1.add_file_task(fp, 0, "20261110", "20261110100000", "20261110100500", 300.0)
        db1.set_analysis_result(fp, "ANALYZED", [{"start_time": 0.0, "end_time": 10.0, "state": "DYNAMIC"}])
        assert len(db1.get_segments_for_file(fp)) == 1
    finally:
        db1.close()

    db2 = VlogDatabase(db_path=db_path)
    try:
        assert db2.conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1
        with pytest.raises(sqlite3.IntegrityError):
            db2.conn.execute(
                "INSERT INTO segments (file_id, start_time, end_time, state) VALUES (8888, 0, 5, 'STATIC')"
            )
        with db2._lock:
            db2.conn.execute("DELETE FROM file_tasks WHERE filepath=?", (fp,))
            db2.conn.commit()
        assert db2.conn.execute("SELECT count(*) FROM segments").fetchone()[0] == 0
    finally:
        db2.close()


def test_schema_v0_migration_drops_redundant_indexes_and_adds_delivery_columns(tmp_path):
    """Legacy user_version=0 DB upgrades idempotently to the current version without data loss."""
    db_path = tmp_path / "legacy_v0.db"
    raw = sqlite3.connect(str(db_path))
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
                file_duration REAL DEFAULT 0.0,
                prescreen_status TEXT DEFAULT 'PENDING',
                prescreen_result TEXT,
                analysis_status TEXT DEFAULT 'PENDING',
                retry_count INTEGER DEFAULT 0,
                error_msg TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                has_audio INTEGER DEFAULT -1,
                duration_verified INTEGER DEFAULT 0,
                processing_fingerprint TEXT
            );
            CREATE TABLE segments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL,
                start_time REAL NOT NULL,
                end_time REAL NOT NULL,
                duration REAL NOT NULL,
                state TEXT NOT NULL,
                avg_motion_score REAL DEFAULT 0.0,
                max_motion_score REAL DEFAULT 0.0,
                is_verified_human INTEGER DEFAULT 0,
                yolo_confidence REAL DEFAULT 0.0,
                audio_score REAL DEFAULT 0.0,
                label TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (file_id) REFERENCES file_tasks(id) ON DELETE CASCADE,
                UNIQUE(file_id, start_time, end_time)
            );
            CREATE TABLE render_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                cam_index INTEGER NOT NULL,
                status TEXT DEFAULT 'PENDING',
                output_file TEXT,
                total_segments INTEGER DEFAULT 0,
                completed_batches INTEGER DEFAULT 0,
                error_msg TEXT,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(date, cam_index)
            );
            CREATE INDEX idx_segments_file ON segments(file_id);
            CREATE INDEX idx_segments_file_time ON segments(file_id, start_time, end_time);
            INSERT INTO render_tasks (date, cam_index, status, output_file)
            VALUES ('20261001', 0, 'COMPLETED', 'output/DailyVlog_20261001_cam0.mp4');
            PRAGMA user_version = 0;
            """
        )
        raw.commit()
    finally:
        raw.close()

    db = VlogDatabase(db_path=db_path)
    try:
        assert db.conn.execute("PRAGMA user_version").fetchone()[0] == 2
        indexes = {row[0] for row in db.conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert "idx_segments_file" not in indexes
        assert "idx_segments_file_time" not in indexes
        cols = {row[1] for row in db.conn.execute("PRAGMA table_info(render_tasks)").fetchall()}
        for expected in (
            "last_run_id", "delivered_at", "output_size_bytes",
            "vlog_duration_s", "source_duration_s", "config_hash", "max_clock_error_ticks",
        ):
            assert expected in cols
        row = db.get_render_task("20261001", 0)
        assert row is not None and row["status"] == "COMPLETED"
        assert row["output_file"] == "output/DailyVlog_20261001_cam0.mp4"
    finally:
        db.close()

    # Re-opening is idempotent
    db_again = VlogDatabase(db_path=db_path)
    try:
        assert db_again.conn.execute("PRAGMA user_version").fetchone()[0] == 2
    finally:
        db_again.close()


def test_set_render_status_persists_delivery_facts_and_batch_insert_and_migrate_root(tmp_path):
    """Verify delivery facts persistence, batch scan insert, and source root migration."""
    db_path = tmp_path / "facts_and_migrate.db"
    db = VlogDatabase(db_path=db_path)
    try:
        old_root = str(tmp_path / "old_nas")
        new_dir = tmp_path / "new_nas" / "cam_a"
        new_dir.mkdir(parents=True)
        migrated_clip = new_dir / "01_20261110100000_20261110101000.mp4"
        migrated_clip.write_bytes(b"0" * 128)
        old_clip = str(Path(old_root) / "cam_a" / "01_20261110100000_20261110101000.mp4")

        inserted = db.add_file_tasks_batch([
            {
                "filepath": old_clip,
                "cam_index": 0,
                "date": "20261110",
                "file_start_time": "20261110100000",
                "file_end_time": "20261110101000",
                "file_duration": 600.0,
            },
            {
                "filepath": old_clip,
                "cam_index": 0,
                "date": "20261110",
                "file_start_time": "20261110100000",
                "file_end_time": "20261110101000",
                "file_duration": 600.0,
            },
        ])
        assert inserted == (1, 1)
        with db._lock:
            db._camera_index(f"{old_root}/cam_a", 0)
            db.conn.commit()

        db.set_render_status(
            "20261110", 0, "COMPLETED",
            output_file=str(tmp_path / "out.mp4"),
            run_id="run-abc",
            output_size_bytes=524_288_000,
            vlog_duration_s=1250.5,
            source_duration_s=86400.0,
            config_hash="deadbeef12345678",
            max_clock_error_ticks=2,
        )
        rt = db.get_render_task("20261110", 0)
        assert rt["last_run_id"] == "run-abc"
        assert rt["delivered_at"] is not None
        assert rt["output_size_bytes"] == 524_288_000
        assert rt["vlog_duration_s"] == pytest.approx(1250.5)
        assert rt["source_duration_s"] == pytest.approx(86400.0)
        assert rt["config_hash"] == "deadbeef12345678"
        assert rt["max_clock_error_ticks"] == 2

        # Subsequent non-delivery status update keeps existing delivery metadata via COALESCE
        db.set_render_status("20261110", 0, "RENDERING")
        rt2 = db.get_render_task("20261110", 0)
        assert rt2["status"] == "RENDERING"
        assert rt2["output_size_bytes"] == 524_288_000
        assert rt2["last_run_id"] == "run-abc"

        # Set prior fingerprint + segments so migrate_source_root invalidates stale fingerprint
        db.set_prescreen_result(old_clip, "SUSPICIOUS", fingerprint="stale-old-prefix-fp")
        db.set_analysis_result(old_clip, "ANALYZED", [{"start_time": 0.0, "end_time": 10.0, "state": "DYNAMIC"}])

        db.set_file_metadata(old_clip, 1, 60, decode_completion={
            "declared_duration_s": 120, "available_duration_s": 60, "complete": True,
            "sample_period_s": 0.25, "reason": "EARLY_EOF",
        })
        # Replace destination with different content/size; migration must NOT fabricate a valid fingerprint
        migrated_clip.write_bytes(b"X" * 512)
        stats = db.migrate_source_root(old_root, str(tmp_path / "new_nas"), config={"detection": {}})
        assert stats["file_tasks_updated"] == 1
        assert stats["camera_registry_updated"] == 1
        assert stats["fingerprints_invalidated"] == 1
        migrated_row = db.get_file_task(str(migrated_clip))
        assert migrated_row is not None
        assert migrated_row["processing_fingerprint"] is None
        assert db.get_file_task(old_clip) is None

        # Next run's stale check invalidates the migrated task and clears old segments
        invalidated = db.invalidate_stale_results("20261110", 0, {"detection": {}})
        assert invalidated == 1
        assert db.get_file_task(str(migrated_clip))["prescreen_status"] == "PENDING"
        assert db.get_segments_for_file(str(migrated_clip)) == []
        reset = db.get_file_task(str(migrated_clip))
        assert (reset["duration_verified"], reset["has_audio"], reset["file_duration"]) == (0, 0, 600.0)
        assert reset["file_end_time"] == "20261110101000"
        db.set_prescreen_result(str(migrated_clip), "STATIC")
        db.set_file_metadata(str(migrated_clip), 0, 30)
        from src.stages.companion import unavailable_source_ranges
        assert unavailable_source_ranges([db.get_file_task(str(migrated_clip))]) == []
    finally:
        db.close()


def test_migrate_source_root_preserves_physical_channel_across_two_channel0_cameras(tmp_path):
    """Two cameras both emitting 00_*.mp4 keep their logical cam_index after migration and rescan."""
    old_a = tmp_path / "old_nas" / "cam_a"
    old_b = tmp_path / "old_nas" / "cam_b"
    new_a = tmp_path / "new_nas" / "cam_a"
    new_b = tmp_path / "new_nas" / "cam_b"
    for d in (old_a, old_b, new_a, new_b):
        d.mkdir(parents=True)

    clip_name = "00_20261110100000_20261110101000.mp4"
    (old_a / clip_name).write_bytes(b"a1")
    (old_b / clip_name).write_bytes(b"b1")
    (new_a / clip_name).write_bytes(b"a1")
    (new_b / clip_name).write_bytes(b"b1")

    db = VlogDatabase(db_path=tmp_path / "two_cams.db")
    try:
        scan_directory(db, input_dir=[str(old_a), str(old_b)])
        row_a = db.get_file_task(str(old_a / clip_name))
        row_b = db.get_file_task(str(old_b / clip_name))
        assert row_a["cam_index"] == 0 and row_b["cam_index"] == 1
        assert row_b["camera_id"].endswith(":channel0")

        stats = db.migrate_source_root(str(tmp_path / "old_nas"), str(tmp_path / "new_nas"))
        assert stats["file_tasks_updated"] == 2
        assert stats["camera_registry_updated"] == 2
        migrated_b = db.get_file_task(str(new_b / clip_name))
        assert migrated_b["cam_index"] == 1
        assert migrated_b["camera_id"].endswith(":channel0")

        # Add a brand-new channel-0 clip under camera B after migration and rescan
        new_clip_b = new_b / "00_20261111100000_20261111101000.mp4"
        new_clip_b.write_bytes(b"b2")
        scan_directory(db, input_dir=[str(new_a), str(new_b)])
        scanned_b2 = db.get_file_task(str(new_clip_b))
        assert scanned_b2 is not None
        assert scanned_b2["cam_index"] == 1
        reg_count = db.conn.execute("SELECT COUNT(*) FROM camera_registry").fetchone()[0]
        assert reg_count == 2
    finally:
        db.close()


def test_schema_migration_rolls_back_atomically_on_alter_table_failure(tmp_path, monkeypatch):
    """If ALTER TABLE fails mid-migration, dropped indexes, columns, and user_version all roll back."""
    db_path = tmp_path / "rollback_v0.db"
    raw = sqlite3.connect(str(db_path))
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
                file_duration REAL DEFAULT 0.0,
                prescreen_status TEXT DEFAULT 'PENDING',
                prescreen_result TEXT,
                analysis_status TEXT DEFAULT 'PENDING',
                retry_count INTEGER DEFAULT 0,
                error_msg TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                has_audio INTEGER DEFAULT -1,
                duration_verified INTEGER DEFAULT 0,
                processing_fingerprint TEXT
            );
            CREATE TABLE segments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL,
                start_time REAL NOT NULL,
                end_time REAL NOT NULL,
                duration REAL NOT NULL,
                state TEXT NOT NULL,
                FOREIGN KEY (file_id) REFERENCES file_tasks(id) ON DELETE CASCADE,
                UNIQUE(file_id, start_time, end_time)
            );
            CREATE TABLE render_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                cam_index INTEGER NOT NULL,
                status TEXT DEFAULT 'PENDING',
                output_file TEXT,
                total_segments INTEGER DEFAULT 0,
                completed_batches INTEGER DEFAULT 0,
                error_msg TEXT,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(date, cam_index)
            );
            CREATE INDEX idx_segments_file ON segments(file_id);
            CREATE INDEX idx_segments_file_time ON segments(file_id, start_time, end_time);
            PRAGMA user_version = 0;
            """
        )
        raw.commit()
    finally:
        raw.close()

    real_connect = sqlite3.connect

    def deny_alter_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_authorizer(
            lambda action, *_: sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_ALTER_TABLE else sqlite3.SQLITE_OK
        )
        return conn

    monkeypatch.setattr("src.core.database.sqlite3.connect", deny_alter_connect)
    with pytest.raises(sqlite3.DatabaseError):
        VlogDatabase(db_path=db_path)

    # Verify full rollback: user_version still 0, both old indexes intact, zero new columns added
    check = real_connect(str(db_path))
    try:
        assert check.execute("PRAGMA user_version").fetchone()[0] == 0
        indexes = {r[0] for r in check.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert "idx_segments_file" in indexes
        assert "idx_segments_file_time" in indexes
        cols = {r[1] for r in check.execute("PRAGMA table_info(render_tasks)").fetchall()}
        assert "last_run_id" not in cols
    finally:
        check.close()


def test_readonly_database_does_not_migrate_or_mutate_v0_db(tmp_path):
    """VlogDatabase(..., read_only=True) opens v0 DB without bumping user_version or dropping indexes."""
    db_path = tmp_path / "ro_v0.db"
    raw = sqlite3.connect(str(db_path))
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
            PRAGMA user_version = 0;
            """
        )
        raw.commit()
    finally:
        raw.close()

    ro_db = VlogDatabase(db_path=db_path, read_only=True)
    try:
        assert get_date_cam_groups(ro_db) == [("20261110", 0)]
        assert get_date_cam_groups(ro_db, dates=[]) == []
        with pytest.raises(sqlite3.OperationalError):
            ro_db.conn.execute("DELETE FROM file_tasks")
    finally:
        ro_db.close()

    check = sqlite3.connect(str(db_path))
    try:
        assert check.execute("PRAGMA user_version").fetchone()[0] == 0
        indexes = {r[0] for r in check.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert "idx_segments_file" in indexes
    finally:
        check.close()


def test_runtime_temp_dir_cleanup_sweeps_runtime_while_preserving_batches(tmp_path, monkeypatch):
    """Ephemeral files in temp/runtime/ are swept on startup without touching resumable _batch*.mp4."""
    from src.core import utils
    monkeypatch.setattr(utils, "TEMP_DIR", tmp_path)

    batch_mp4 = tmp_path / "_batch0_20261110_cam0.mp4"
    batch_json = tmp_path / "_batch0_20261110_cam0.mp4.json"
    batch_mp4.write_bytes(b"valid-batch")
    batch_json.write_text('{"fingerprint": "abc"}', encoding="utf-8")

    rt_dir = utils.runtime_temp_dir(tmp_path)
    edl = rt_dir / "_edl_batch0_20261110_cam0.ffconcat"
    pipe_coarse = rt_dir / ".pipe_coarse_clip_1_2.log"
    pre_audio = rt_dir / ".concat_audio_20261110_cam0_1.m4a"
    for p in (edl, pipe_coarse, pre_audio):
        p.write_bytes(b"ephemeral")

    removed = utils.cleanup_temp_artifacts(clean_batches=False)
    assert removed >= 3
    assert batch_mp4.exists() and batch_json.exists()
    assert not edl.exists() and not pipe_coarse.exists() and not pre_audio.exists()

    removed_all = utils.cleanup_temp_artifacts(clean_batches=True)
    assert removed_all >= 2
    assert not batch_mp4.exists() and not batch_json.exists()


def test_migrate_root_rejects_registered_destination_without_partial_changes(tmp_path):
    from contextlib import closing
    with closing(VlogDatabase(tmp_path / "conflict.db")) as db:
        for location, name in (("old/a", "one"), ("old/b", "two"), ("new/b", "different")):
            db.add_file_task(str(tmp_path / location / (name + ".mp4")), 0, "20261110",
                             "20261110000000", "20261110000100", 60)
        before = list(db.conn.iterdump())
        with pytest.raises(ValueError, match="机位迁移冲突"):
            db.migrate_source_root(str(tmp_path / "old"), str(tmp_path / "new"))
        assert list(db.conn.iterdump()) == before


def test_scan_disconnected_mid_directory_preserves_full_chunks(tmp_path, monkeypatch):
    from contextlib import closing, nullcontext
    from types import SimpleNamespace
    from src.stages import scanner

    def entries(interrupt):
        for i in range(6):
            name = f"00_2026010101000{i}_2026010101010{i}.mp4"
            yield SimpleNamespace(name=name, path=str(tmp_path / name), is_file=lambda: True)
            if interrupt and i == 4:
                raise OSError("directory disconnected")
    monkeypatch.setattr(scanner, "SCAN_BATCH_SIZE", 2)
    monkeypatch.setattr(scanner, "load_config", lambda: {"recovery": {"scanner_freeze_minutes": 0}})
    with closing(VlogDatabase(tmp_path / "chunks.db")) as db:
        with monkeypatch.context() as ctx:
            ctx.setattr(scanner.os, "scandir", lambda _: nullcontext(entries(True)))
            with pytest.raises(OSError, match="directory disconnected"):
                scanner.scan_directory(db, str(tmp_path))
        assert db.conn.execute("SELECT COUNT(*) FROM file_tasks").fetchone()[0] == 4
        with monkeypatch.context() as ctx:
            ctx.setattr(scanner.os, "scandir", lambda _: nullcontext(entries(False)))
            assert scanner.scan_directory(db, str(tmp_path)) == scanner.ScanResult(2, 4, 0)


def test_v1_upgrade_persists_interrupted_reanalysis_until_delivery(tmp_path):
    from contextlib import closing
    from src.pipeline import filter_failed_groups
    path = tmp_path / "resume.db"
    key = ("20261110", 0)
    with closing(VlogDatabase(path)) as db:
        db.conn.execute("DROP TABLE pending_reanalysis")
        db.conn.execute("PRAGMA user_version = 1")
    with closing(VlogDatabase(path)) as db:
        db.begin_reanalysis(*key)
    with closing(VlogDatabase(path)) as db:
        assert filter_failed_groups(db, [key]) == [key]
        db.set_render_status(*key, "COMPLETED")
        assert filter_failed_groups(db, [key]) == [key]
        db.finish_reanalysis(*key)
        assert filter_failed_groups(db, [key]) == []


def test_reanalysis_preserves_manual_exclusion_and_reason(isolated_db):
    db = isolated_db
    for path in ("excluded.mp4", "retry.mp4"):
        db.add_file_task(path, 0, "20260901", "20260901000000", "20260901000100", 60)
        db.set_prescreen_result(path, "STATIC")
    db.exclude_file_task("excluded.mp4", reason="damaged media")
    db.begin_reanalysis("20260901", 0)
    excluded = db.get_file_task("excluded.mp4")
    assert excluded["prescreen_status"] == excluded["analysis_status"] == "SKIPPED_EXCLUDED"
    assert excluded["error_msg"] == "damaged media"
    assert db.get_file_task("retry.mp4")["prescreen_status"] == "PENDING"


def test_scan_directory_date_filter_and_known_paths_skip_stat(tmp_path, monkeypatch):
    from contextlib import closing, nullcontext
    from types import SimpleNamespace
    from src.stages import scanner

    d1 = "00_20261217080000_20261217080500.mp4"
    d2 = "00_20261218080000_20261218080500.mp4"
    for name in (d1, d2):
        (tmp_path / name).write_bytes(b"clip")

    monkeypatch.setattr(scanner, "load_config", lambda: {"recovery": {"skip_today": False, "scanner_freeze_minutes": 0}})
    with closing(VlogDatabase(tmp_path / "filter.db")) as db:
        # 显式指定 dates 时仅入库目标日期
        res = scanner.scan_directory(db, str(tmp_path), dates=["20261218"])
        assert res == scanner.ScanResult(added=1, skipped=1, frozen_pending=0)
        assert get_date_cam_groups(db) == [("20261218", 0)]

        # 重复扫描已入库文件时，即便开启 freeze_minutes，也不会对已知文件调用 entry.stat()
        stat_calls: list[str] = []

        def fake_entries():
            for name in (d1, d2):
                p = tmp_path / name
                real_stat = p.stat()
                def _stat(n=name, st=real_stat):
                    stat_calls.append(n)
                    return st
                yield SimpleNamespace(name=name, path=str(p), is_file=lambda: True, stat=_stat)

        monkeypatch.setattr(scanner, "load_config", lambda: {"recovery": {"skip_today": False, "scanner_freeze_minutes": 10}})
        with monkeypatch.context() as ctx:
            ctx.setattr(scanner.os, "scandir", lambda _: nullcontext(fake_entries()))
            res2 = scanner.scan_directory(db, str(tmp_path), dates=["20261218"])
        assert res2 == scanner.ScanResult(added=0, skipped=2, frozen_pending=0)
        assert stat_calls == []


def test_filter_input_dirs_for_camera(tmp_path):
    from contextlib import closing
    from src.stages.scanner import filter_input_dirs_for_camera

    dir_baby = str(tmp_path / "XiaomiCamera_01_B888805AA3CD")
    dir_living = str(tmp_path / "XiaomiCamera_00_B888806BD537")
    dirs = [dir_baby, dir_living]
    cfg = {
        "cameras": {
            "B888805AA3CD": {"alias": "baby_room", "profile": "baby_room"},
            "B888806BD537": {"alias": "living_room", "profile": "living_room"},
        }
    }
    assert filter_input_dirs_for_camera(dirs, "baby_room", config=cfg) == [dir_baby]
    assert filter_input_dirs_for_camera(dirs, "B888806BD537", config=cfg) == [dir_living]
    assert filter_input_dirs_for_camera(dirs, "unknown_cam", config=cfg) == dirs

    with closing(VlogDatabase(tmp_path / "cam_filter.db")) as db:
        db.add_file_task(f"{dir_baby}/00_20261218080000_20261218080500.mp4", 0, "20261218", "20261218080000", "20261218080500", 300)
        db.add_file_task(f"{dir_living}/00_20261218080000_20261218080500.mp4", 0, "20261218", "20261218080000", "20261218080500", 300)
        row = db.conn.execute("SELECT cam_index FROM camera_registry WHERE camera_id LIKE 'B888806BD537%'").fetchone()
        assert row is not None
        assert filter_input_dirs_for_camera(dirs, int(row["cam_index"]), db=db, config=cfg) == [dir_living]

    # 非 MAC 本地目录机位按索引收窄 + 非法日历日期文件名返回 None 不中止扫描
    local_a = str(tmp_path / "FrontDoor")
    local_b = str(tmp_path / "BackYard")
    with closing(VlogDatabase(tmp_path / "local_cam.db")) as db:
        db.add_file_task(f"{local_a}/00_20261218080000_20261218080500.mp4", 0, "20261218", "20261218080000", "20261218080500", 300)
        db.add_file_task(f"{local_b}/00_20261218080000_20261218080500.mp4", 0, "20261218", "20261218080000", "20261218080500", 300)
        row_b = db.conn.execute("SELECT cam_index FROM camera_registry WHERE camera_id LIKE '%backyard%'").fetchone()
        assert row_b is not None
        assert filter_input_dirs_for_camera([local_a, local_b], int(row_b["cam_index"]), db=db, config={}) == [local_b]

    assert parse_filename("00_20269999000000_20269999001000.mp4") is None
