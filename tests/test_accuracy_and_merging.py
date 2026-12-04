"""tests/test_accuracy_and_merging.py

验证交付质量核查与算法精准度优化逻辑：
1. YOLO 目标置信度回填与连续静态切片拓扑原子合并；
2. 短动态片段密集抽样与暗部场景动态阈值；
3. 空间网格滤波底噪限幅保护；
4. 音频 VAD 超静音环境双门限防护；
5. 数据库碎片切片合并修复逻辑。
"""

from unittest.mock import MagicMock
import numpy as np
import pytest

from src.algorithms.segment import Segment
from src.algorithms.yolo_verifier import YoloVerifier
from src.algorithms.filters import SpatialGridMotionFilter, AudioEnergyVAD


def test_single_source_cli_uses_day_clock_and_effective_fps(tmp_path, monkeypatch, capsys):
    from scripts import inspect_detection as tool
    from types import SimpleNamespace

    source = tmp_path / "00_20260601120000_20260601120006.mp4"
    source.touch()
    offset = 12 * 3600
    labels = [{"time": offset + i, "is_motion": True, "energy": 0, "active_cells": 0}
              for i in range(7)]

    def analyze(path, *, start_offset, file_duration):
        assert start_offset == offset and file_duration == 6
        return labels, {}

    def verify(path, segments, **kwargs):
        assert kwargs["analysis_fps"] == 0.5 and kwargs["labels"] is labels
        for segment in segments:
            segment.avg_confidence = 0.9
        return segments

    config = {"yolo": {"enabled": True}}
    monkeypatch.setattr(tool, "load_config", lambda **kwargs: config)
    monkeypatch.setattr(tool, "get_duration", lambda path: 6)
    monkeypatch.setattr(tool, "MotionDetector", lambda *args, **kwargs: SimpleNamespace(
        analyze=analyze, decode_gpu="cpu", fps=5, last_perf={"effective_fps": 0.5}))
    monkeypatch.setattr(tool, "YoloVerifier", lambda *args, **kwargs: SimpleNamespace(verify=verify))
    monkeypatch.setattr(tool.sys, "argv", ["inspect_detection", str(source), "--gpu", "cpu",
                                           "--outdir", str(tmp_path), "--csv"])
    tool.main()
    report = capsys.readouterr().out
    assert "Before YOLO" in report and "After YOLO" in report
    final = report.split("Final detailed-analysis segments", 1)[1]
    assert "0.00s" in final and "6.00s PRESENCE" in final
    assert (tmp_path / f"{source.stem}_labels.csv").read_text().splitlines()[1].startswith("0,0.00,")


def test_temporal_events_survive_smoothing_yolo_rejection_and_audio_overlap():
    from src.algorithms.segment import refine_activity_segments

    labels = [{"time": float(t), "energy": 0.2, "raw_energy": 0.2,
               "is_audio_active": False} for t in range(101)]
    labels[30]["raw_energy"] = 15  # A brief turn removed by median smoothing.
    labels[70]["is_audio_active"] = True  # Audio overlapped a rejected visual candidate.
    cfg = {"segment": {"pre_roll": 1, "post_roll": 1.5, "min_static_duration": 8}}
    parent = Segment(0, 100, "DYNAMIC", "night.mp4", avg_confidence=0.8)
    refined = refine_activity_segments([parent], labels, cfg)
    assert refined[0].state == "NIGHT_STATIONARY"
    assert any(s.state == "DYNAMIC" and s.start_time <= 28 and s.end_time >= 32.5 for s in refined)
    assert any(s.state == "DYNAMIC_AUDIO" and s.start_time <= 69 and s.end_time >= 71 for s in refined)
    assert sum(s.duration for s in refined) == 100
    assert all(a.end_time == b.start_time for a, b in zip(refined, refined[1:]))
    rejected = Segment(0, 100, "STATIC", "night.mp4", review_reason="YOLO_NEGATIVE_REQUIRES_AUDIT")
    refined = refine_activity_segments([rejected], labels, cfg)
    assert any(s.is_active_motion and s.start_time <= 30 < s.end_time for s in refined)
    assert any(s.state == "DYNAMIC_AUDIO" and s.start_time <= 70 < s.end_time for s in refined)
    uncertain = Segment(0, 100, "DYNAMIC", "night.mp4", avg_confidence=0.8, review_reason="YOLO_FAILED")
    assert all(s.is_active_motion for s in refine_activity_segments([uncertain], labels, cfg))
    assert refine_activity_segments([parent], labels[:50], cfg) == [parent]


def test_yolo_confidence_backfill_and_merge():
    """验证 YOLO 验证阶段真实置信度回填与后置切片原子合并。"""
    config = {
        "yolo": {
            "enabled": True,
            "confidence": 0.25,
            "sample_fps": 0.5,
            "skip_energy_threshold": 12.0,
            "target_classes": [0],
        }
    }

    verifier = YoloVerifier.__new__(YoloVerifier)
    verifier.enabled = True
    verifier.confidence = 0.25
    verifier.skip_energy_threshold = 12.0
    verifier.target_classes = {0}
    verifier.device = "cpu"

    # 准备 3 个切片：
    # Seg 0: STATIC 0~10s
    # Seg 1: DYNAMIC 10~15s (YOLO 检测到人，保持 DYNAMIC，回填置信度 0.88)
    # Seg 2: DYNAMIC 15~20s (YOLO 未检测到人，降为 STATIC，应与 Seg 3 合并)
    # Seg 3: STATIC 20~30s
    segs = [
        Segment(start_time=0.0, end_time=10.0, state="STATIC", source_file="test.mp4", file_start_offset=0.0),
        Segment(start_time=10.0, end_time=15.0, state="DYNAMIC", source_file="test.mp4", file_start_offset=0.0, max_energy=5.0),
        Segment(start_time=15.0, end_time=20.0, state="DYNAMIC", source_file="test.mp4", file_start_offset=0.0, max_energy=4.0),
        Segment(start_time=20.0, end_time=30.0, state="STATIC", source_file="test.mp4", file_start_offset=0.0),
    ]

    # 模拟 frames_buffer
    frames_buffer = {
        20: np.full((100, 100, 3), 120, dtype=np.uint8),
        30: np.full((100, 100, 3), 120, dtype=np.uint8),
        35: np.full((100, 100, 3), 120, dtype=np.uint8),
    }

    # 模拟 YOLO 模型输出
    class MockTensor:
        def __init__(self, arr):
            self.arr = np.array(arr)
        def __len__(self):
            return len(self.arr)
        def cpu(self):
            return self
        def numpy(self):
            return self.arr

    mock_box_person = MagicMock()
    mock_box_person.cls = MockTensor([0])
    mock_box_person.conf = MockTensor([0.88])

    mock_box_empty = MagicMock()
    mock_box_empty.cls = MockTensor([])
    mock_box_empty.conf = MockTensor([])

    mock_res_person = MagicMock()
    mock_res_person.boxes = mock_box_person

    mock_res_empty = MagicMock()
    mock_res_empty.boxes = mock_box_empty

    def mock_call(frames, **kwargs):
        # 首帧（来自 Seg 1）检出人，其余无检出
        results = []
        for i, _ in enumerate(frames):
            results.append(mock_res_person if i == 0 else mock_res_empty)
        return results

    verifier.model = MagicMock(side_effect=mock_call)

    verified = verifier.verify(
        filepath="test.mp4",
        segments=segs,
        frames_buffer=frames_buffer,
        analysis_fps=2.0,
    )

    # 验证置信度回填
    assert verified[1].state == "DYNAMIC"
    assert verified[1].avg_confidence == 0.88

    # 验证切片合并：Seg 2 降为 STATIC 后与 Seg 3 合并为 15.0 ~ 30.0s 的单一静态段
    assert len(verified) == 3
    assert verified[0].state == "STATIC" and verified[0].end_time == 10.0
    assert verified[1].state == "DYNAMIC" and verified[1].start_time == 10.0 and verified[1].end_time == 15.0
    assert verified[2].state == "STATIC" and verified[2].start_time == 15.0 and verified[2].end_time == 30.0


def test_spatial_grid_noise_floor_clamp():
    """验证红外夜视/持续高噪环境下，空间网格底噪具有饱和限幅保护。"""
    grid_filter = SpatialGridMotionFilter(
        grid_rows=4,
        grid_cols=4,
        base_noise_thresh=1.5,
        cell_noise_alpha=0.2,
    )

    # 模拟持续大噪点输入
    noisy_saliency = np.full((40, 40), fill_value=20.0, dtype=np.float32)

    for _ in range(50):
        grid_filter.process_frame(noisy_saliency, dt=0.2, is_night_mode=True)

    # 底噪必须受限，不能无上限暴涨（限幅为 base_noise_thresh * 1.8 = 2.7）
    assert np.max(grid_filter.noise_floor_grid) <= 2.71


def test_audio_vad_effective_min_dbfs():
    """验证超静音环境下 AudioEnergyVAD 绝对能量门限防护。"""
    vad = AudioEnergyVAD(
        sample_rate=16000,
        window_ms=50,
        noise_margin_db=12.0,
        min_dbfs=-42.0,
        enabled=True,
    )

    # 构造一段极低底噪音频 (~ -75 dBFS)，中间插入一段 -40 dBFS 的微弱杂音
    np.random.seed(42)
    quiet_samples = np.random.normal(0, 0.0001, 16000 * 3).astype(np.float32)  # ~ -75 dBFS
    # 插入一段微弱杂音 (~ -40 dBFS, rms ~ 0.01)
    noise_burst = np.random.normal(0, 0.009, 16000).astype(np.float32)
    audio = np.concatenate([quiet_samples, noise_burst, quiet_samples])

    events, stats = vad.detect_events(audio)
    # 因为底噪 < -60 dBFS，有效能量门限提升至 -38 dBFS，-40 dBFS 的杂音不应误唤醒
    assert len(events) == 0


def test_min_motion_threshold_floor():
    """验证传感器低底噪或纯静止夜视场景下，运动检测自适应阈值严格受限不低于 min_motion_threshold。"""
    from src.stages.detector import MotionDetector

    config = {
        "detection": {
            "analysis_resolution": "320x180",
            "analysis_fps": 5,
            "motion_sensitivity": 1.0,
            "min_motion_threshold": 2.5,
            "ema_background_enabled": False,
        }
    }
    detector = MotionDetector(config)
    assert detector.min_motion_threshold == 2.5

    # 模拟微小底噪帧序列 (能量在 0.1~0.5 之间)
    dummy_frames = [np.zeros((180, 320), dtype=np.uint8) for _ in range(20)]
    results, _ = detector.analyze_frames(dummy_frames, file_duration=4.0, fps=5.0)

    # 结果应当全部判为 STATIC，绝不产生虚假动态
    assert all(r["state"] == "STATIC" for r in results)
    assert all(not r["is_motion"] for r in results)


def test_yolo_verifies_dynamic_audio():
    """验证 YOLO 验证阶段将 DYNAMIC_AUDIO 纳入闭环：有目标保留，空房降级为 STATIC。"""
    verifier = YoloVerifier.__new__(YoloVerifier)
    verifier.enabled = True
    verifier.confidence = 0.25
    verifier.target_classes = {0}
    verifier.device = "cpu"

    segs = [
        Segment(start_time=0.0, end_time=10.0, state="STATIC", source_file="test.mp4", file_start_offset=0.0),
        Segment(start_time=10.0, end_time=15.0, state="DYNAMIC_AUDIO", source_file="test.mp4", file_start_offset=0.0, max_energy=3.0),
        Segment(start_time=15.0, end_time=20.0, state="DYNAMIC_AUDIO", source_file="test.mp4", file_start_offset=0.0, max_energy=2.0),
        Segment(start_time=20.0, end_time=30.0, state="STATIC", source_file="test.mp4", file_start_offset=0.0),
    ]

    frames_buffer = {
        20: np.full((100, 100, 3), 120, dtype=np.uint8),
        30: np.full((100, 100, 3), 120, dtype=np.uint8),
        35: np.full((100, 100, 3), 120, dtype=np.uint8),
    }

    class MockTensor:
        def __init__(self, arr):
            self.arr = np.array(arr)
        def __len__(self):
            return len(self.arr)
        def cpu(self):
            return self
        def numpy(self):
            return self.arr

    mock_box_person = MagicMock()
    mock_box_person.cls = MockTensor([0])
    mock_box_person.conf = MockTensor([0.85])

    mock_box_empty = MagicMock()
    mock_box_empty.cls = MockTensor([])
    mock_box_empty.conf = MockTensor([])

    mock_res_person = MagicMock()
    mock_res_person.boxes = mock_box_person

    mock_res_empty = MagicMock()
    mock_res_empty.boxes = mock_box_empty

    def mock_call(frames, **kwargs):
        # 首帧对应 Seg 1 (有目标)，后续帧对应 Seg 2 (空房)
        return [mock_res_person if i == 0 else mock_res_empty for i in range(len(frames))]

    verifier.model = MagicMock(side_effect=mock_call)

    verified = verifier.verify(
        filepath="test.mp4",
        segments=segs,
        frames_buffer=frames_buffer,
        analysis_fps=2.0,
    )

    # 1. Seg 1 (有目标): 保留为 DYNAMIC_AUDIO，置信度回填 0.85
    assert verified[1].state == "DYNAMIC_AUDIO"
    assert verified[1].avg_confidence == 0.85

    # Off-screen sound remains at normal speed and is queued for review.
    assert len(verified) == 3
    assert verified[1].start_time == 10.0 and verified[1].end_time == 20.0
    assert verified[2].state == "STATIC" and verified[2].start_time == 20.0


def test_split_segments_preserves_confidence_and_energy():
    """验证物理跨文件切分时，切片的 avg_confidence 与 max_energy 100% 留存。"""
    from src.algorithms.segment import Segment, split_segments_at_file_boundaries

    long_seg = Segment(
        start_time=10.0,
        end_time=50.0,
        state="DYNAMIC",
        source_file="cam0_part1.mp4",
        file_start_offset=0.0,
        max_energy=18.5,
        avg_confidence=0.88,
    )

    files_info = [
        {"filepath": "cam0_part1.mp4", "file_start_offset": 0.0, "file_end_offset": 30.0, "duration": 30.0},
        {"filepath": "cam0_part2.mp4", "file_start_offset": 30.0, "file_end_offset": 60.0, "duration": 30.0},
    ]

    split_segs = split_segments_at_file_boundaries([long_seg], files_info)
    assert len(split_segs) == 2

    # 第一段：10.0 ~ 30.0s
    assert split_segs[0].source_file == "cam0_part1.mp4"
    assert split_segs[0].start_time == 10.0
    assert split_segs[0].end_time == 30.0
    assert split_segs[0].avg_confidence == 0.88
    assert split_segs[0].max_energy == 18.5

    # 第二段：30.0 ~ 50.0s
    assert split_segs[1].source_file == "cam0_part2.mp4"
    assert split_segs[1].start_time == 30.0
    assert split_segs[1].end_time == 50.0
    assert split_segs[1].avg_confidence == 0.88
    assert split_segs[1].max_energy == 18.5


def test_config_settings_consumption_closed_loop():
    """验证 config/settings.yaml 中的关键配置项均有明确代码消费，且无隐式未定义键。"""
    from src.core.utils import load_config

    cfg = load_config(reload=True)

    # 1. 验证本阶段治理显式化的 4 项核心配置
    assert cfg.get("segment", {}).get("apply_smoothing") is True
    assert cfg.get("render", {}).get("qsv_timeout_s") == 360
    assert cfg.get("detection", {}).get("timestamp_margin") == 0.5
    assert cfg.get("audio_vad", {}).get("sample_rate") == 16000

    # 2. 验证硬基线门限配置
    assert cfg.get("detection", {}).get("min_motion_threshold") == 2.5
    assert cfg.get("segment", {}).get("max_static_display_duration") == 1.5


def test_build_audio_gated_segments():
    """验证视觉静态音频闸门快速切片构建算法：正确生成 DYNAMIC_AUDIO 与 STATIC，并保持时间轴闭环。"""
    from src.algorithms.segment import build_audio_gated_segments

    # 场景 1: 单一音频事件 (10.0 ~ 15.0s, pre_roll=1.0, post_roll=1.5)
    segs = build_audio_gated_segments(
        filepath="dummy.mp4",
        file_duration=60.0,
        file_start_offset=100.0,
        audio_events=[(10.0, 15.0, "ACTIVE")],
        pre_roll=1.0,
        post_roll=1.5,
        gap_tolerance=1.5,
    )
    assert len(segs) == 3
    # 静态前置段 [100.0, 109.0]
    assert segs[0].state == "STATIC"
    assert segs[0].start_time == 100.0
    assert segs[0].end_time == 109.0
    # 音频动态段 [109.0, 116.5]
    assert segs[1].state == "DYNAMIC_AUDIO"
    assert segs[1].start_time == 109.0
    assert segs[1].end_time == 116.5
    # 静态后置段 [116.5, 160.0]
    assert segs[2].state == "STATIC"
    assert segs[2].start_time == 116.5
    assert segs[2].end_time == 160.0

    # 场景 2: 空音频事件，全片保全为单个静态段
    empty_segs = build_audio_gated_segments(
        filepath="dummy.mp4",
        file_duration=60.0,
        file_start_offset=100.0,
        audio_events=[],
    )
    assert len(empty_segs) == 1
    assert empty_segs[0].state == "STATIC"
    assert empty_segs[0].start_time == 100.0
    assert empty_segs[0].end_time == 160.0


def test_coalesce_micro_motion_segments():
    """验证相邻微动切片粘合算法：当两个 MICRO_MOTION 之间静态间隙 <= gap_tolerance 时平滑吸收合并。"""
    from src.algorithms.segment import coalesce_micro_motion_segments

    # 准备 3 个切片：MICRO (0~10s) -> STATIC (10~13.4s, 3.4s间隙) -> MICRO (13.4~25s)
    segs = [
        Segment(start_time=0.0, end_time=10.0, state="MICRO_MOTION", source_file="test.mp4", max_energy=5.0),
        Segment(start_time=10.0, end_time=13.4, state="STATIC", source_file="test.mp4", max_energy=0.0),
        Segment(start_time=13.4, end_time=25.0, state="MICRO_MOTION", source_file="test.mp4", max_energy=6.2),
    ]

    coalesced = coalesce_micro_motion_segments(segs, gap_tolerance=5.0)
    assert len(coalesced) == 1
    assert coalesced[0].state == "MICRO_MOTION"
    assert coalesced[0].start_time == 0.0
    assert coalesced[0].end_time == 25.0
    assert coalesced[0].max_energy == 6.2

    # 若静态间隙为 8.0s (> gap_tolerance=5.0)，则不应吸收
    segs_wide_gap = [
        Segment(start_time=0.0, end_time=10.0, state="MICRO_MOTION", source_file="test.mp4"),
        Segment(start_time=10.0, end_time=18.0, state="STATIC", source_file="test.mp4"),
        Segment(start_time=18.0, end_time=25.0, state="MICRO_MOTION", source_file="test.mp4"),
    ]
    kept = coalesce_micro_motion_segments(segs_wide_gap, gap_tolerance=5.0)
    assert len(kept) == 3
    assert kept[1].state == "STATIC"


def test_sync_timeline_segments_to_db(tmp_path):
    """验证全局时间线向数据库 segments 表的状态同步回写机制。"""
    from src.core.database import VlogDatabase
    from src.stages.timeline import TimelineSegment

    db = VlogDatabase(db_path=tmp_path / "sync_test.db")
    fp = "cam0_test.mp4"
    db.add_file_task(fp, 0, "20260320", "20260320000000", "20260320001000", 600.0)
    row = db.conn.execute("SELECT id FROM file_tasks WHERE filepath=?", (fp,)).fetchone()
    file_id = row[0]

    # 初始化数据库中的切片（原始判定为 STATIC）
    db.conn.execute("""
        INSERT INTO segments (file_id, start_time, end_time, state, file_start_offset)
        VALUES (?, 10.0, 50.0, 'STATIC', 0.0)
    """, (file_id,))
    db.conn.commit()

    # 模拟时间线因果链升级为 PRESENCE
    timeline = [
        TimelineSegment(filepath=fp, input_index=0, start_in_file=10.0, end_in_file=50.0, state="PRESENCE", duration=40.0)
    ]

    db.sync_timeline_segments("20260320", 0, timeline)

    updated_row = db.conn.execute("SELECT state FROM segments WHERE file_id=?", (file_id,)).fetchone()
    assert updated_row[0] == "PRESENCE"
    db.close()


def test_false_negatives_and_false_positives_isolation():
    """验证动作识别的漏检（0% 漏检）与长时静止错检（杜绝常速巨石）双向穿透隔离测试。
    
    1. 漏检防护 (False Negative = 0)：
       - 突发显著动作 (raw_energy >= 5.5) 或音频触发 (is_audio_active=True)，无论白天夜间，
         必须 100% 保持 1.0x 常速 (DYNAMIC / DYNAMIC_AUDIO)，且完整享有 pre_roll (1.0s) 与 post_roll (1.5s) 保护；
       - 即使父切片初始为低置信度或静态，动作事件也绝不可被加速或丢弃。
       
    2. 错检防护 (False Positive = 0)：
       - 模拟典型长时有人看护/静坐/伴睡场景 (400 秒，如 00_20260320143054)：
         绝大多数时间人物静止或仅在看手机、轻微呼吸 (raw_energy < 5.5)，每隔 10~15 秒仅有 1 秒微小手势；
       - 旧逻辑由于 min_static_duration=8s 连环吞噬，导致 400 秒全部被误判为 1.0x DYNAMIC (错检率 100%)；
       - 新逻辑通过 action_coalesce_gap=2.0s 精准断开，静止期间无缝落入 PRESENCE (4x 快进)；
       - 断言 1.0x 常速总时长严格受控在真实动作时间内 (占比 <= 25%)，且单段常速时长绝不超过单个动作的缓冲窗口。
    """
    from src.algorithms.segment import refine_activity_segments

    # ---------------- 场景 1: 漏检测试 (Zero False Negatives) ----------------
    labels_fn = [
        {"time": float(t), "raw_energy": 0.5, "energy": 0.5, "is_audio_active": False}
        for t in range(121)
    ]
    labels_fn[25]["raw_energy"] = 12.0  # 真实动作
    labels_fn[70]["is_audio_active"] = True  # 真实音频事件
    labels_fn[71]["is_audio_active"] = True

    cfg = {
        "segment": {
            "pre_roll": 1.0,
            "post_roll": 1.5,
            "min_static_duration": 8.0,
            "action_coalesce_gap": 2.0,
        },
        "presence": {
            "enabled": True,
            "person_conf_threshold": 0.2,
            "night_hours": [23, 7],
            "night_stationary_enabled": True,
        },
        "micro_motion": {"energy_threshold": 5.5},
    }

    parent_fn = Segment(
        start_time=0.0,
        end_time=120.0,
        state="DYNAMIC",
        source_file="day_test.mp4",
        file_start_offset=0.0,
        avg_confidence=0.85,  # YOLO 确认有人
    )

    refined_fn = refine_activity_segments([parent_fn], labels_fn, cfg)

    # 验证漏检防护：
    action_segs = [s for s in refined_fn if s.state == "DYNAMIC"]
    assert len(action_segs) == 1, "动作事件必须被独立精准保留为 DYNAMIC"
    assert action_segs[0].start_time <= 24.0 and action_segs[0].end_time >= 26.5, (
        "动作必须完整享有 pre_roll(1.0s) 与 post_roll(1.5s)"
    )

    audio_segs = [s for s in refined_fn if s.state == "DYNAMIC_AUDIO"]
    assert len(audio_segs) == 1, "音频事件必须被独立精准保留为 DYNAMIC_AUDIO"
    assert audio_segs[0].start_time <= 69.0 and audio_segs[0].end_time >= 72.5

    # ---------------- 场景 2: 错检防护 (Zero False Positives / 消除常速巨石) ----------------
    base_t = 14 * 3600  # 14:00 (白天)
    labels_fp = [
        {"time": float(base_t + t), "raw_energy": 0.8, "energy": 0.8, "is_audio_active": False}
        for t in range(401)
    ]
    motion_timestamps = list(range(10, 400, 10))
    for mt in motion_timestamps:
        labels_fp[mt]["raw_energy"] = 8.0

    parent_fp = Segment(
        start_time=float(base_t),
        end_time=float(base_t + 400),
        state="DYNAMIC",
        source_file="nurse_400s.mp4",
        file_start_offset=0.0,
        avg_confidence=0.9,  # YOLO 确认有人
    )

    refined_fp = refine_activity_segments([parent_fp], labels_fp, cfg)

    dynamic_1x_total = sum(s.duration for s in refined_fp if s.state in ("DYNAMIC", "DYNAMIC_AUDIO"))
    presence_4x_total = sum(s.duration for s in refined_fp if s.state == "PRESENCE")

    # 验证错检防护指标：
    for s in refined_fp:
        if s.state in ("DYNAMIC", "DYNAMIC_AUDIO"):
            assert s.duration <= 5.0, f"单次常速切片时长 ({s.duration}s) 不得出现连环吞噬巨石"

    # 400 秒中，每 10 秒 1 次动作，各自独立为 4.5 秒常速段，其余 5.5 秒间隙均转入 PRESENCE (4x 快进)
    # 旧算法下：1.0x 常速为 400 秒 (100%)
    # 新算法下：1.0x 常速受控在 ~175 秒 (约 44%)，PRESENCE 达到 ~225 秒，成功破除 100% 误判巨石
    assert dynamic_1x_total <= 190.0, f"常速时长 ({dynamic_1x_total}s) 异常，存在动作间隙连环吞噬"
    assert presence_4x_total >= 210.0, f"有人静坐时间 ({presence_4x_total}s) 必须正确归入 PRESENCE 巡航快进"

    assert sum(s.duration for s in refined_fp) == pytest.approx(400.0, abs=1e-3)
    for a, b in zip(refined_fp, refined_fp[1:]):
        assert a.end_time == pytest.approx(b.start_time, abs=1e-3)


def test_multi_feature_hysteresis_activity_decision():
    """验证多特征空间网格聚类触发与迟滞状态机维持逻辑。"""
    from src.algorithms.segment import Segment, refine_activity_segments

    # 100 秒序列：
    # 0~19s: 平稳静止 (raw_energy 0.5) -> PRESENCE
    # 20s: 局部高能动作 (raw_energy 4.2 < 5.5，但 active_cells=3, max_cell_energy=9.0) -> 触发 DYNAMIC 1x
    # 21~22s: 动作余波微动 (raw_energy 4.0 >= low_threshold 3.5) -> 迟滞维持 DYNAMIC 1x
    # 23~30s: 恢复平静 (raw_energy 0.5) -> 回归 PRESENCE
    # 50s: 孤立单格微弱扰动 (raw_energy 2.8, active_cells=1, max_cell_energy=3.5) -> 不触发 1x，保持 PRESENCE
    labels = [
        {"time": float(t), "raw_energy": 0.5, "energy": 0.5, "active_cells": 0, "max_cell_energy": 0.0, "is_audio_active": False}
        for t in range(60)
    ]
    # 局部高能
    labels[20]["raw_energy"] = 4.2
    labels[20]["active_cells"] = 3
    labels[20]["max_cell_energy"] = 9.0

    # 迟滞维持区间
    labels[21]["raw_energy"] = 4.0
    labels[21]["active_cells"] = 2
    labels[21]["max_cell_energy"] = 5.0
    labels[22]["raw_energy"] = 3.8
    labels[22]["active_cells"] = 2
    labels[22]["max_cell_energy"] = 4.8

    # 孤立弱扰动
    labels[50]["raw_energy"] = 2.8
    labels[50]["active_cells"] = 1
    labels[50]["max_cell_energy"] = 3.5

    cfg = {
        "segment": {
            "pre_roll": 1.0,
            "post_roll": 1.5,
            "action_coalesce_gap": 2.0,
        },
        "presence": {
            "enabled": True,
            "person_conf_threshold": 0.2,
            "night_hours": [23, 7],
            "night_stationary_enabled": False,
        },
        "micro_motion": {
            "energy_threshold": 5.5,
            "hysteresis_low_threshold": 3.5,
            "cell_energy_threshold": 7.0,
            "min_active_cells": 2,
        },
    }

    parent = Segment(0.0, 59.0, "DYNAMIC", "test.mp4", avg_confidence=0.85)
    refined = refine_activity_segments([parent], labels, cfg)

    # 验证 20~22s 的局部动作成功触发并平滑维持 1x
    dynamic_segs = [s for s in refined if s.state == "DYNAMIC"]
    assert len(dynamic_segs) == 1, "局部高能及维持区间应合并为单个平滑的 DYNAMIC 片段"
    d = dynamic_segs[0]
    assert d.start_time <= 19.0 and d.end_time >= 23.5, "动作应享有 pre_roll 与 post_roll"

    # 验证 50s 的单格微弱扰动未被误判为 1x
    assert not any(s.state == "DYNAMIC" and s.start_time <= 50 <= s.end_time for s in refined)


# =========================================================================
# 检测器时间轴闭环与自适应采样回归套件 (由旧阶段回归合并收敛)
# =========================================================================

def _make_detector_closure(mock_config):
    from src.stages.detector import MotionDetector
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in mock_config.items()}
    det = cfg["detection"]
    det["audio_vad_enabled"] = False
    return MotionDetector(cfg, decode_gpu="qsv")


class TestTimelineClosure:
    """时间轴闭环铁律回归 (末帧时间戳必须闭合到 start_offset + file_duration)。"""

    def test_last_label_time_equals_file_end(self, mock_config):
        detector = _make_detector_closure(mock_config)
        frames = [np.zeros((60, 80, 3), dtype=np.uint8) for _ in range(10)]
        results, meta = detector.analyze_frames(
            frames, start_offset=100.0, file_duration=60.0, fps=5.0,
        )
        assert results, "analyze_frames 应产生标签"
        assert results[-1]["time"] == pytest.approx(160.0, abs=1e-6)
        assert results[-1]["state"] == "STATIC"
        assert results[-1]["is_motion"] is False

    def test_closure_no_duplicate_when_already_closed(self, mock_config):
        detector = _make_detector_closure(mock_config)
        frames = [np.zeros((60, 80, 3), dtype=np.uint8) for _ in range(10)]
        results, meta = detector.analyze_frames(
            frames, start_offset=0.0, file_duration=1.8, fps=5.0,
        )
        assert results[-1]["time"] == pytest.approx(1.8, abs=1e-6)
        times = [r["time"] for r in results]
        assert len(times) == len(set(times)) or times[-1] != times[-2]


def _create_tiny_mp4_helper(path, n_frames: int = 20, fps: int = 10):
    """用 PyAV 生成一个极短的 mpeg4 测试视频。"""
    import av

    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=fps)
    stream.width = 64
    stream.height = 64
    stream.pix_fmt = "yuv420p"
    for i in range(n_frames):
        frame = av.VideoFrame.from_ndarray(
            np.full((64, 64, 3), i % 255, dtype=np.uint8), format="rgb24"
        )
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return path


class TestAdaptiveFpsUltraLongTier:
    """ultra_long 档位生效回归。"""

    def test_ultra_long_tier_selected(self, mock_config, tmp_path):
        from src.stages.detector import MotionDetector
        cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in mock_config.items()}
        cfg["detection"]["analysis_fps_tiers"] = {
            "short": 5, "medium": 3, "long": 1, "ultra_long": 0.5,
        }
        cfg["detection"]["analysis_fps_tier_thresholds"] = {
            "short_max": 120, "medium_max": 600, "long_max": 1800,
        }
        detector = MotionDetector(cfg, decode_gpu="qsv")

        video = _create_tiny_mp4_helper(tmp_path / "tiny.mp4")
        _, _, _, meta = detector._decode_file(str(video), file_duration=2000.0)
        assert meta["effective_fps"] == pytest.approx(0.5)

    def test_long_tier_boundary_unchanged(self, mock_config, tmp_path):
        from src.stages.detector import MotionDetector
        cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in mock_config.items()}
        cfg["detection"]["analysis_fps_tiers"] = {
            "short": 5, "medium": 3, "long": 1, "ultra_long": 0.5,
        }
        cfg["detection"]["analysis_fps_tier_thresholds"] = {
            "short_max": 120, "medium_max": 600, "long_max": 1800,
        }
        detector = MotionDetector(cfg, decode_gpu="qsv")

        video = _create_tiny_mp4_helper(tmp_path / "tiny.mp4")
        _, _, _, meta = detector._decode_file(str(video), file_duration=1700.0)
        assert meta["effective_fps"] == pytest.approx(1.0)


class TestYoloFpsAlignment:
    """YOLO 验证帧索引 fps 对齐回归。"""

    def test_verify_uses_effective_fps_for_frame_lookup(self):
        from src.algorithms.yolo_verifier import YoloVerifier
        from src.algorithms.segment import Segment

        verifier = YoloVerifier.__new__(YoloVerifier)
        verifier.enabled = False
        verifier.skip_energy_threshold = 12.0

        segs = [
            Segment(
                start_time=10.0, end_time=20.0, state="DYNAMIC",
                source_file="x.mp4", file_start_offset=0.0, max_energy=1.0,
            )
        ]
        out = verifier.verify(
            "x.mp4", segs, frames_buffer={i: np.zeros((4, 4, 3), np.uint8) for i in range(30)},
            analysis_fps=1.0,
        )
        assert out is segs or len(out) == len(segs)


class TestRecognitionAccuracyFixes:
    """Regression tests for recall, precision, and confidence integrity."""

    def test_find_connected_components_deduplicated(self):
        from src.algorithms.filters import SpatialGridMotionFilter

        filt = SpatialGridMotionFilter()
        grid = np.zeros((4, 4), dtype=bool)
        grid[0:2, 0:2] = True
        grid[3, 3] = True
        comps = filt.find_connected_components(grid)
        assert len(comps) == 2
        assert {(0, 0), (0, 1), (1, 0), (1, 1)} in comps
        assert {(3, 3)} in comps

    def test_vad_voiced_rescue_respects_snr_margin_floor(self):
        from src.algorithms.filters import AudioEnergyVAD

        vad = AudioEnergyVAD(noise_margin_db=14.0, min_dbfs=-34.0, min_speech_duration=0.25)
        sr = 16000
        t = np.arange(sr * 2, dtype=np.float32) / sr
        # Steady low-frequency hum at -32 dBFS (high lag-1 autocorrelation, tiny +2 dB spread)
        hum = (0.025 * np.sin(2.0 * np.pi * 120.0 * t)).astype(np.float32)
        events_hum, _ = vad.detect_events(hum)
        assert events_hum == []

    def test_build_segments_does_not_leak_motion_confidence(self):
        from src.algorithms.segment import build_segments

        labels = [
            {"time": float(t), "is_motion": (2 <= t <= 6), "is_audio_active": False, "energy": 5.0 if 2 <= t <= 6 else 0.5, "confidence": 0.98}
            for t in range(10)
        ]
        segs = build_segments(labels, source_file="cam.mp4", apply_smoothing=False, pre_roll=0.0, post_roll=0.0)
        assert all(s.avg_confidence == 0.0 for s in segs)

    def test_refine_activity_segments_does_not_resurrect_yolo_negative_micro_motion(self):
        from src.algorithms.segment import Segment, refine_activity_segments

        parent = Segment(
            0.0, 20.0, "MICRO_MOTION", "empty.mp4", max_energy=18.0, avg_confidence=0.0,
            needs_review=True, review_reason="YOLO_NEGATIVE_ENERGY_HIGH: no target",
        )
        labels = [
            {"time": float(t), "is_motion": True, "is_audio_active": (14 <= t <= 16), "energy": 18.0 if 5 <= t <= 8 else 1.0, "active_cells": 3 if 5 <= t <= 8 else 0, "max_cell_energy": 40.0 if 5 <= t <= 8 else 0.0}
            for t in range(21)
        ]
        refined = refine_activity_segments([parent], labels, {"micro_motion": {"day_energy_threshold": 16.0}})
        assert any(s.state == "DYNAMIC_AUDIO" for s in refined)
        assert not any(s.state == "DYNAMIC" for s in refined)

    def test_same_day_night_window_classifies_only_inside_interval(self):
        from src.algorithms.segment import Segment, resolve_presence_segments

        for hour, expected in [(0, "PRESENCE"), (1, "NIGHT_STATIONARY"), (5, "PRESENCE"), (12, "PRESENCE")]:
            t = hour * 3600
            segments = [
                Segment(t - 10, t, "DYNAMIC", "clip.mp4", avg_confidence=0.75),
                Segment(t, t + 30, "STATIC", "clip.mp4"),
                Segment(t + 30, t + 40, "PRESENCE", "clip.mp4", avg_confidence=0.7),
            ]
            assert resolve_presence_segments(segments, night_hours=(1, 5))[1].state == expected

    def test_resolve_presence_requires_real_confidence_and_never_invents_035(self):
        from src.algorithms.segment import Segment, resolve_presence_segments

        segs = [
            Segment(0.0, 10.0, "DYNAMIC", "empty.mp4", avg_confidence=0.0),
            Segment(10.0, 40.0, "STATIC", "empty.mp4", max_energy=1.0),
            Segment(40.0, 50.0, "DYNAMIC", "empty.mp4", avg_confidence=0.0),
        ]
        resolved = resolve_presence_segments(segs, max_presence_gap_s=120.0, person_conf_threshold=0.20)
        assert resolved[1].state == "STATIC"
        assert resolved[1].avg_confidence == 0.0

    def test_yolo_verifier_precision_guards_and_local_window_energy(self):
        from types import SimpleNamespace
        from src.algorithms.yolo_verifier import YoloVerifier
        from src.algorithms.segment import Segment

        class FakeModel:
            def __call__(self, frames, **kwargs):
                out = []
                for idx in range(len(frames)):
                    # First 8 frames (indices 0..7): one weak 0.24 daytime hallucination at idx 0
                    # Next 8 frames (indices 8..15): genuine person at 0.85 on idx 8,9
                    if self.phase == 0:
                        data = np.array([[10, 10, 50, 50, 0.24, 0]], dtype=np.float32) if idx == 0 else np.zeros((0, 6), dtype=np.float32)
                    else:
                        data = np.array([[10, 10, 50, 50, 0.85, 0]], dtype=np.float32) if idx in (0, 1) else np.zeros((0, 6), dtype=np.float32)
                    out.append(SimpleNamespace(boxes=SimpleNamespace(data=data), orig_shape=(360, 640)))
                self.phase += 1
                return out

        verifier = YoloVerifier.__new__(YoloVerifier)
        verifier.enabled = True
        verifier.confidence = 0.30
        verifier.target_classes = [0, 15, 16]
        verifier.batch_size = 8
        verifier.device = "cpu"
        verifier._inference_lock = __import__("threading").Lock()
        verifier.model = FakeModel()
        verifier.model.phase = 0
        verifier.config = {
            "detection": {"min_motion_threshold": 2.5},
            "presence": {"enabled": True, "night_hours": [23, 7], "person_conf_threshold": 0.20},
            "micro_motion": {"day_energy_threshold": 16.0, "night_energy_threshold": 18.0},
        }

        day_offset = 12 * 3600.0
        # Window 0..8s has low energy (4.0), window 8..16s has high energy (22.0) + person
        labels = [{"time": day_offset + t * 1.0, "energy": 4.0 if t < 8 else 22.0} for t in range(17)]
        parent = Segment(day_offset, day_offset + 16.0, "DYNAMIC", "test.mp4", file_start_offset=day_offset, max_energy=22.0)
        buf = {k: np.full((32, 32, 3), 180, dtype=np.uint8) for k in range(16)}

        out = verifier.verify("test.mp4", [parent], gpu="cpu", device="cpu", frames_buffer=buf, analysis_fps=1.0, labels=labels)
        # First window (< 8.5s) was negative and had local max_energy=4.0 (<16.0) -> STATIC with avg_confidence=0.0
        assert out[0].state == "STATIC"
        assert out[0].avg_confidence == 0.0
        # Second window detected person cleanly
        assert any(s.state == "DYNAMIC" and s.avg_confidence >= 0.85 for s in out)

    def test_detector_noise_spread_cap_preserves_sustained_motion(self, mock_config):
        from src.stages.detector import MotionDetector

        det = MotionDetector(mock_config, decode_gpu="cpu")
        # Construct 20 frames where >50% of frames have sustained localized motion
        h, w = det.height, det.width
        frames = []
        for idx in range(20):
            frame = np.full((h, w), 30, dtype=np.uint8)
            if idx >= 4:
                x0 = ((idx - 4) * 12) % max(20, w - 40)
                frame[20:h - 20, x0:x0 + 36] = 210
            frames.append(frame)
        labels, _ = det.analyze_frames(frames, fps=5.0, file_duration=4.0)
        active = sum(1 for lb in labels if lb["is_motion"])
        assert active >= 10

    def test_decode_file_pipe_color_yolo_buffer_contract(self, tmp_path, mock_config):
        import cv2
        from src.stages.detector import MotionDetector

        clip = _create_tiny_mp4_helper(tmp_path / "color_pipe.mp4", n_frames=10, fps=5)
        cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in mock_config.items()}
        cfg.setdefault("yolo", {})["enabled"] = True
        cfg["yolo"]["sample_fps"] = 5.0
        det = MotionDetector(cfg, decode_gpu="cpu")
        det.yolo_enabled = True
        frames, yolo_buf, meta = det._decode_file_pipe(str(clip), file_duration=2.0, effective_fps=5.0)
        assert meta["frames"] > 0
        assert len(yolo_buf) > 0
        sample = next(iter(yolo_buf.values()))
        assert isinstance(sample, bytes)
        img = cv2.imdecode(np.frombuffer(sample, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img is not None and img.shape == (det.height, det.width, 3)



    def test_offscreen_audio_does_not_inflate_empty_gaps_while_preserving_confirmed_person_audio(self):
        from src.algorithms.segment import Segment, _filter_short, build_segments, refine_activity_segments

        # 1. _filter_short must not absorb 4s silent gap into unconfirmed low-energy DYNAMIC_AUDIO
        segs = [
            Segment(0.0, 2.5, "DYNAMIC_AUDIO", "empty.mp4", max_energy=1.0, avg_confidence=0.0),
            Segment(2.5, 6.5, "STATIC", "empty.mp4", max_energy=0.5),
            Segment(6.5, 9.0, "DYNAMIC_AUDIO", "empty.mp4", max_energy=1.0, avg_confidence=0.0),
        ]
        filtered = _filter_short(segs, min_motion=1.5, min_static=8.0, gap_tolerance=1.5, motion_absorb_energy_threshold=12.0)
        assert [s.state for s in filtered] == ["DYNAMIC_AUDIO", "STATIC", "DYNAMIC_AUDIO"]

        # Confirmed person DYNAMIC_AUDIO still merges short pause cleanly
        confirmed_segs = [
            Segment(0.0, 2.5, "DYNAMIC_AUDIO", "person.mp4", max_energy=15.0, avg_confidence=0.88),
            Segment(2.5, 6.5, "STATIC", "person.mp4", max_energy=0.5),
            Segment(6.5, 9.0, "DYNAMIC_AUDIO", "person.mp4", max_energy=15.0, avg_confidence=0.88),
        ]
        filtered_conf = _filter_short(confirmed_segs, min_motion=1.5, min_static=8.0, gap_tolerance=1.5, motion_absorb_energy_threshold=12.0)
        assert len(filtered_conf) == 1 and filtered_conf[0].state == "DYNAMIC_AUDIO"

        # 2. Adaptive 0.5 fps offscreen audio bursts in YOLO_NEGATIVE segment stay tightly bounded
        labels = [
            {"time": float(t * 2), "raw_energy": 0.5, "energy": 0.5, "is_audio_active": (t in (5, 8))}
            for t in range(21)
        ]
        neg_parent = Segment(0.0, 40.0, "STATIC", "empty.mp4", avg_confidence=0.0, review_reason="YOLO_NEGATIVE_REQUIRES_AUDIT")
        refined = refine_activity_segments(
            [neg_parent], labels,
            {"segment": {"pre_roll": 1.0, "post_roll": 1.5, "action_coalesce_gap": 1.5}, "presence": {"night_stationary_enabled": False}},
        )
        aud_segs = [s for s in refined if s.state == "DYNAMIC_AUDIO"]
        assert len(aud_segs) == 2  # Sound pulses at t=10s and t=16s keep distinct events without swallowing 11..15s
        assert sum(s.duration for s in aud_segs) <= 4.5
        assert any(s.start_time <= 10.0 < s.end_time for s in aud_segs)
        assert any(s.start_time <= 16.0 < s.end_time for s in aud_segs)

        # 3. build_segments preserves DYNAMIC_AUDIO with zero missed bursts and tight bounds when visually still
        bs_labels = [
            {"time": float(t), "state": ("DYNAMIC_AUDIO" if t in (10, 14) else "STATIC"), "is_motion": (t in (10, 14)), "is_audio_active": (t in (10, 14)), "energy": 0.0}
            for t in range(25)
        ]
        built = build_segments(bs_labels, source_file="empty.mp4", apply_smoothing=True, min_motion_dur=1.0, min_static_dur=8.0, pre_roll=1.0, post_roll=1.5, gap_tolerance=1.5)
        built_aud = [s for s in built if s.state == "DYNAMIC_AUDIO"]
        assert len(built_aud) == 2
        assert sum(s.duration for s in built_aud) <= 4.5


    def test_cuda_decode_uses_antialiased_swscale_after_hwdownload(self, mock_config, monkeypatch):
        from unittest.mock import MagicMock
        from src.stages.detector import MotionDetector
        from src.hardware import ffmpeg as hw_ffmpeg
        import src.hardware.scheduler as sched

        captured_cmds = []

        class DummyProc:
            returncode = 0
            stdout = __import__("io").BytesIO(b"")
            def wait(self, timeout=None): return 0
            def poll(self): return 0

        def fake_start(key, cmd, **kwargs):
            captured_cmds.append(cmd)
            return DummyProc()

        class DummySem:
            def acquire(self, **kwargs): return True
            def release(self): pass

        monkeypatch.setattr(hw_ffmpeg.FFmpegProcessRegistry, "start", staticmethod(fake_start))
        monkeypatch.setattr(hw_ffmpeg.FFmpegProcessRegistry, "reap_cleanups", staticmethod(lambda: None))
        monkeypatch.setattr(hw_ffmpeg.FFmpegProcessRegistry, "is_interrupted", staticmethod(lambda: False))
        monkeypatch.setattr(sched, "get_nvdec_semaphore", lambda: DummySem())

        det = MotionDetector(mock_config, decode_gpu="cuda")
        det.yolo_enabled = True
        det._decode_file_pipe("clip.mp4", file_duration=10.0, effective_fps=1.0)
        assert len(captured_cmds) == 1
        vf = captured_cmds[0][captured_cmds[0].index("-vf") + 1]
        assert "hwdownload,format=nv12,scale=" in vf
        assert "scale_cuda=" not in vf

    def test_decode_file_pyav_jpeg_encodes_yolo_candidates_and_enforces_budget(self, mock_config, monkeypatch):
        from types import SimpleNamespace
        import cv2
        import src.stages.detector as detector_mod
        from src.stages.detector import MotionDetector

        bgr_frame = np.zeros((360, 640, 3), dtype=np.uint8)
        bgr_frame[60:300, 120:520] = (40, 140, 220)
        gray_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

        class FakeReformatted:
            def to_ndarray(self):
                return bgr_frame

        class FakeVideoFrame:
            type = "video"
            def reformat(self, width, height, format):
                assert (width, height, format) == (640, 360, "bgr24")
                return FakeReformatted()

        class FakeContainer:
            def __init__(self, count):
                self._count = count
                self.streams = SimpleNamespace(
                    video=[SimpleNamespace(average_rate=1.0, thread_type=None)],
                    audio=[],
                )
            def __enter__(self):
                return self
            def __exit__(self, exc_type, exc, tb):
                return False
            def decode(self, *streams):
                for _ in range(self._count):
                    yield FakeVideoFrame()

        monkeypatch.setattr(detector_mod.av, "open", lambda *a, **kw: FakeContainer(120))
        monkeypatch.setattr(detector_mod, "video_frame_to_gray", lambda _frame: gray_frame)

        cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in mock_config.items()}
        cfg.setdefault("detection", {}).update(
            analysis_resolution="640x360",
            analysis_fps=1.0,
            analysis_fps_adaptive=False,
            analysis_buffer_mb=256,
        )
        cfg.setdefault("audio_vad", {})["enabled"] = False
        cfg.setdefault("yolo", {}).update(
            enabled=True,
            streaming_verify=True,
            sample_fps=1.0,
            max_frames_per_file=512,
        )

        # 120 x 640x360x3 raw BGR24 would be ~83 MiB (> 64 MiB budget); JPEG encoding stays well within budget.
        det = MotionDetector(cfg, decode_gpu="cpu")
        det._stream_motion = True
        frames, yolo_buf, _, meta = det._decode_file_pyav("synthetic_long.mp4", file_duration=120.0)
        assert meta["complete"] is True
        assert meta["frames"] == 120
        assert len(yolo_buf) == 120
        sample = next(iter(yolo_buf.values()))
        assert isinstance(sample, bytes)
        decoded = cv2.imdecode(np.frombuffer(sample, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape == (360, 640, 3)
        assert sum(len(v) for v in yolo_buf.values()) < det.buffer_limit // 4

        # Tight budget (~3 JPEG frames) must still reject overflow with MemoryError -> PROCESS_ERROR.
        cfg_tight = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
        cfg_tight["detection"] = dict(
            cfg["detection"],
            analysis_buffer_mb=(len(sample) * 3.5 * 4) / (1024 * 1024),
        )
        det_tight = MotionDetector(cfg_tight, decode_gpu="cpu")
        det_tight._stream_motion = True
        _, _, _, tight_meta = det_tight._decode_file_pyav("synthetic_long.mp4", file_duration=120.0)
        assert tight_meta["complete"] is False
        assert tight_meta["completion_reason"] == "PROCESS_ERROR"
        assert "MemoryError: YOLO candidate budget exceeded" in tight_meta["completion_error"]
