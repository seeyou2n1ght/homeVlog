# HomeVlog

**本地优先的家庭监控与居家录像智能浓缩系统。**

HomeVlog 将长时监控录像按日期与机位自动浓缩为每日 Vlog（MP4），同步生成源时间映射、交付元数据及可选字幕（默认 `generate_subtitles: false`）。全部检测、识别与转码均在本机完成，不上传任何家庭视频至云端。

---

## 核心能力

- **确定性多模态浓缩**：结合视觉运动能量、音频 VAD 与本地 YOLO 目标识别，按统一时间轴将全天静态/低活时段智能加速、高光动态片段原速保留。
- **多机位场景预设**：按摄像头 MAC 自动绑定预设（`baby_room` / `living_room` / `outdoor_corridor`），支持机位别名与灵敏度微调。
- **异构硬件流水线**：流式重叠执行预筛、精析与批次渲染，支持 NVIDIA CUDA/NVENC + Intel QSV 协同调度，也支持纯 CPU 软件模式（`pipeline.render_gpu_policy: cpu_only`）。
- **容错与断点续跑**：针对 NAS/SMB 波动、损坏切片与运行中断设计；已验收批次可跨中断复用，交付资产采用备份事务替换并保留恢复现场。
- **轻量增量扫描与精简终端**：启动前内存去重已知路径，支持按 `--date` / `--cam` 过滤扫描与 `--no-scan` 直跑；自动预分流历史已交付归档组，终端仅聚焦本次待处理任务。

---

## 快速开始

需要 **Python 3.12+**、**[uv](https://docs.astral.sh/uv/)**，以及 PATH 中的 **FFmpeg / ffprobe**。启用硬件加速时驱动与 FFmpeg 需支持对应 NVENC/QSV；纯软件模式需支持 `libx264`。PyTorch 沿用项目锁定的 CUDA 环境。

### 1. 安装依赖并配置目录

```powershell
uv sync --locked
```

在 [config/settings.yaml](config/settings.yaml) 中配置 `paths.input_dirs`（支持 NAS UNC 路径与多机位目录列表）与本地 `yolo.model_path`（默认 `models/yolo11m.pt`）。扫描器仅枚举输入目录直接文件，识别形如 `00_20260321080000_20260321081000.mp4` 的命名。

### 2. 环境体检与素材扫描

```powershell
uv run python main.py --doctor
uv run python main.py --scan
```

### 3. 预览计划并运行

```powershell
uv run python main.py --dry-run --date 20260321 --cam 0
uv run python main.py --date 20260321 --cam 0 --no-tui
```

省略日期/机位筛选时会自动扫描并处理全部未交付归档组。任务库默认位于 `data/vlog.db`，成片与伴生元数据输出至 `output/`。

---

## 常用 CLI 操作

| 目的 | 追加到 `uv run python main.py` 的参数 |
| --- | --- |
| 查看最近进度或导出失败清单 | `--status --days 7` 或 `--status --failed --json` |
| 查看全部历史归档 | `--status --all`（默认展开失败/待处理及最近 14 天，其余折叠） |
| 按日期/机位处理 | `--date 20260321 --cam baby_room`（机位支持编号、别名或 MAC 后缀） |
| 跳过目录扫描直接处理 | `--no-scan`（基于任务库已有记录执行；可与 `--date` / `--failed` 组合） |
| 仅分析不渲染 | `--cam 0 --no-render`（等价于 `--stage analyze`） |
| 重试失败组或中断重析 | `--failed` 或 `--failed --reanalyze` |
| 重析并覆盖已交付组 | `--date 20260321 --cam 0 --reanalyze --force-render` |
| 排除损坏原片 | `--exclude "Z:\cam\broken.mp4" --exclude-reason CORRUPT` |
| 迁移任务库源目录前缀 | `--migrate-root "Z:\OldNas" "Y:\NewNas"`（同步更新配置中的输入目录） |
| 指定自定义配置或输入目录 | `--config config/settings.yaml --input-dir D:\CameraBackup` |

- `--date`、`--date-range`、`--days` 三选一；显式指定日期或机位扫描时仅入库目标范围的新切片。完整参数见 `uv run python main.py --help`。
- `--status` 与 `--dry-run` 严格使用只读连接，不扫描也不修改数据库。其中 `archived_offline` 表示已确认成片路径缺失，`archive_unchecked` 表示折叠或暂未核实。

---

## 边界与非目标

- **纯本地处理**：家庭录像与模型推理完全在本地运行，不提供云端上传或远端托管服务。
- **关键帧采样召回边界**：粗筛与稀疏采样可能漏掉极短事件，原始录像始终是最终复核依据。
- **确定性算法管线**：时间轴完全由算法与配置规则生成，人工复核覆盖与主动学习工作台已退役。
- **数据库是交付事实源**：`data/vlog.db` 中的 `COMPLETED` 记录保护历史交付不被覆盖；将成片移走离线归档后仍须保留数据库，覆盖重做须显式传入 `--force-render`。

---

## 恢复与故障排查

- **交付中断与断点续跑**：中断后直接重跑同一命令即可复用通过校验的批次；交付替换中断时保留 `.delivery_backup_*` 供下次自动恢复。默认成功交付后清理本轮批次，如需保留调试批次可设 `render.cleanup_batches_on_success: false`（`--clean-temp` 会清理恢复用批次）。
- **交付期间补录同日素材**：提交前检测到源集合变化会中止发布并保留有效批次，重跑即纳入新素材；若在 `COMPLETED` 提交后才入库新切片，普通运行会跳过并告警，需传 `--force-render` 纳入。
- **旧版数据库迁移**：兼容的 v0/v1 库在写模式打开时自动升至 v2；若提示 `Legacy HomeVlog database`，请先备份移出旧库（保留已有成片），再重新扫描建库。
- **成片独立核对**：交付完成后可执行 `uv run python scripts/verify_cold_run_audit.py <YYYYMMDD>` 核对媒体身份、包时钟与实际接缝。

---

## 项目文档

- Agent 协作与不变量指南：[AGENTS.md](AGENTS.md)
- 系统架构与模块契约：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- 架构决策记录（ADRs）：[docs/DECISIONS.md](docs/DECISIONS.md)
- 测试与验收规范：[docs/TESTING.md](docs/TESTING.md)
- 性能基线与测量口径：[docs/BENCHMARK.md](docs/BENCHMARK.md)
- 当前进度与验证范围：[docs/PROGRESS.md](docs/PROGRESS.md)
