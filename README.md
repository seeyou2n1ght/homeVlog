# HomeVlog

将家庭摄像头录像按日期和机位浓缩为 MP4，同时生成字幕、源时间映射和交付元数据。运动、声音及人物检测共同决定时间轴。关键帧采样可能漏掉短事件，原始录像仍是复核依据。

## 从扫描到交付

需要 Python 3.12+、uv，以及 PATH 中的 FFmpeg 和 ffprobe。使用 Intel QSV 或 NVIDIA CUDA/NVENC 时，FFmpeg 构建和驱动须支持对应硬件。软件流水线可在配置中指定 `pipeline.render_gpu_policy: cpu_only`，FFmpeg 需支持 libx264。PyTorch 沿用项目锁定的 CUDA 环境。

1. 在 [settings.yaml](config/settings.yaml) 设置 `paths.input_dirs` 和本地 `yolo.model_path`（默认 `models/yolo11m.pt`）。
2. 扫描器只枚举输入目录的直接文件，接受如 `00_20260321080000_20260321081000.mp4` 的名称。机位按目录 MAC 或路径及通道登记，首次运行可从扫描结果取得编号。
3. 以下示例先登记素材，再预览并处理一个日期机位。省略筛选条件会处理所有待办组。

```powershell
uv sync --locked
uv run python main.py --doctor
uv run python main.py --scan
uv run python main.py --dry-run --date 20260321 --cam 0
uv run python main.py --date 20260321 --cam 0 --no-tui
```

数据库默认在 `data/vlog.db`，交付包在 `output/`。`--status` 和 `--dry-run` 只读已登记数据。兼容的 v0/v1 库在写模式打开时升至 v2。若启动明确提示 `Legacy HomeVlog database`，先备份并移出旧库，保留已有交付，再重新扫描建库。

## 常用操作

| 目的 | 追加到 `uv run python main.py` 的参数 |
| --- | --- |
| 查看最近七天或导出失败清单 | `--status --days 7` 或 `--status --failed --json` |
| 查看全部归档 | `--status --all`。默认保留最近 14 个有记录的日期，较早的已完成组折叠 |
| 只分析一个机位 | `--cam 0 --no-render`。机位也可用已登记的配置别名或 MAC 后缀 |
| 继续失败组 | `--failed`。中断的重析可用原参数配合 `--failed --reanalyze` 继续 |
| 重析并覆盖已交付组 | `--date 20260321 --cam 0 --reanalyze --force-render` |
| 排除损坏原片 | `--exclude "Z:\cam\broken.mp4" --exclude-reason CORRUPT`。整日重析保留排除状态和原因 |
| 迁移任务库中的源路径 | `--migrate-root "Z:\OldNas" "Y:\NewNas"`。另在配置中指定新扫描目录 |
| 使用其他配置或输入目录 | `--config config/settings.yaml --input-dir D:\CameraBackup` |

`--date`、`--date-range`、`--days` 三选一。用 `--help` 查看全部参数。归档状态中，`archived_offline` 表示已确认成片路径缺失，`archive_unchecked` 表示折叠或暂时无法核实。

## 恢复与验收

- 数据库中的 `COMPLETED` 保留历史交付事实，移走成片后普通运行会跳过该组。归档时同时备份数据库和交付包。重析前可用 `--dry-run --reanalyze` 检查哪些组需要覆盖授权。
- 交付提交前补录同日素材会中止本轮发布。重新运行该日期机位即可纳入新增素材，并复用仍通过校验的批次。完成记录提交后才登记的素材按历史交付规则处理，需 `--force-render` 才能纳入。
- 中断后重新运行可复用通过校验的批次。默认成功交付后清理本轮批次，保留调试批次可设置 `render.cleanup_batches_on_success: false`。`--clean-temp` 会删除恢复用的批次。交付中断时保留 `.delivery_backup_*` 与恢复记录。
- 独立核对成片用 `uv run python scripts/verify_cold_run_audit.py <YYYYMMDD>`。测试命令、适用范围和整日性能对照分别见[测试](docs/TESTING.md)和[性能记录](docs/BENCHMARK.md)。

[当前状态与验证范围](docs/PROGRESS.md) · [架构与运行契约](docs/ARCHITECTURE.md) · [历史决策](docs/DECISIONS.md)
