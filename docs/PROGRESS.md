# 项目状态

## 当前目标

已完成 2026-12-01 两轮核心性能与韧性优化（高分段渲染、预筛防阻塞、Stage-Once 共享有界暂存、流式音频预编码拼接、身份读取保护与 AAC 尾包时钟复核）及全仓文档清理，准备提交推送并采集千兆恢复后的整日冷跑基线。

## 2026-12-01 优化、韧性与验证摘要

- **高分段渲染与预筛防阻塞**：`src/stages/timeline.py` 改为 2 层窗口音频树及分组音频组级 `atrim` 窗口，`src/stages/renderer.py` 为 `night-sparse dual-edl` 增加高碎片熔断（`>64` 段或 `>12` 稀疏跨度），消除高分段退化与无进度卡死；`src/stages/prescreen.py` / `src/pipeline.py` 仅在状态分歧时等待前源先验，解除预筛连环阻塞。
- **跨阶段共享暂存、流式预编码拼接与音频取消对齐（[ADR0094](DECISIONS.md)）**：分析入口顺序暂存源切片至有界 8 GiB LRU / 引用计数缓存供分析视频/音频、粗扫/窗口与渲染复用；`_decode_audio_pipe` 与 `_join_audio_reader` 对齐超时预算并支持 `cancel_event` 主动终止；`StreamingAudioConcatEncoder` 随队首验收批次后台预编码连续 AAC，使 `final_concat` 优先走 `-c:v copy -c:a copy +faststart`（异常自动回退全量重编）；同步优化 YOLO 帧亮度直方图统计（`_fast_frame_luma`）、修复 Tier-2 遥测双计及 `concat_output_files` 显式配置透传。
- **身份保护与启动/内存优化（[ADR0093](DECISIONS.md)）**：身份读取失败保留已有分析结果；优化 `add_file_task` / 启动汇总查询、单批 `faststart` 复制及长片关键帧粗扫流式内存（`157.80 MiB -> 13.26 MiB`）；完成本地上下文路由脚本（`scripts/agent_context*.py`）。
- **AAC 尾包时钟复核**：FFmpeg 9.1 在 AAC 末包标记的 `discard_padding` 与三个时钟用例的原始差值完全相同（48 kHz 为 800 个采样，44.1 kHz 为 80 个）。验收按采样时间基扣除末包明确标记的填充，逐包 PTS、DTS 和连续性继续精确核对。六份本地已交付成片也符合这一规则，末包填充为 352 至 640 个采样。
- **实测证据与已证伪方向**：详细对照数据及已证伪项（CPU 粗扫、下探 `iframe_min_file_duration=600s`、HEVC `3 QSV` 分析并发、`-aac_coder fast`）见 [BENCHMARK](BENCHMARK.md)。
- **自动化验证**：`ruff check`、`compileall` 零告警；`pytest tests/` 全量通过（1,076 passed，6 项 `HOMEVLOG_HARDWARE_TESTS` 硬件专项按预期跳过）。

## 已验证交付状态

- **2026-11-23 生产交付恢复**：此前失败的 cam1 三天已通过整日交付与独立接缝复核。20260605 批次 46、20260811 批次 61、20260817 批次 2 各重建一批，分别复用 114、130、151 批；最终视频帧数为 272,660、483,349、545,012。恢复沿用原分析结果。此后三个原始源文件经原 NV/QSV 后端隔离复验均达到计划帧数。批次验收与子帧尾段规则见 ADR0091。
- **架构形态**：纯命令行确定性视频浓缩流水线（`main.py` -> `src/stages/` / `src/hardware/` / `src/algorithms/` / `src/core/` / `src/ui/`），无 Web 审核台或历史兼容 Shim。
- **最新版本基准（`20260326 / cam0`，130 源 / 1,439.9 分钟 / 零缓存冷跑）**：
  - 端到端壁钟 **`29.75 分钟`（`1,785.19s` / `48.40×` 实时）**，产出 `5,555.78 MB`（`5.8×` 浓缩），对比第 2 轮基线（`1,873.53s` / `46.11×`）再降 **`88.34s`（`-4.7%`）**、累计较初始基线（`2,234.6s` / `38.66×`）缩短 **`449.4s`（`-20.1%`）**；证据：`logs/perf/perf_20260326_cam0_20261115_052353.json`。
  - 主阶段工时：`prescreen` 130 项 `1,171.60s`（均 `9.01s`）、`analysis` 116 项 `5,094.05s`（均 `43.91s`，`-50.6%`）、`render` 130 批 `3,166.45s`（均 `24.36s`，`-14.7%`）、渲染尾段 **`38.80s`**（`-84.8%`）、`final_concat` **`96.48s`**；异构编队均衡：`nv_0` 52 批（`91.1%`）、`nv_1` 62 批（`90.7%`）、`qsv_0` 16 批（均耗时 `8.47s`，无全解码长批误窃）。
  - 成片完整性核验（`uv run python scripts/verify_cold_run_audit.py 20260326`）：**PASS** — `296,919` 包时钟误差 `<= 1 tick`、129/129 接缝 0 断裂、元数据亮点事件 `875` 个。
- **历史跨日参考基线（`20260320 / cam0`，142 源）**：冷跑 `2,193.52s`（`36m33s` / `40.73×` 实时），详见 [BENCHMARK](BENCHMARK.md)。
- **最新实跑与修复验证（2026-11-15–16 生产批跑、离线熔断与交付收尾优化）**：
  - 结合 `20260320`–`20260327` 连续多日实跑日志定位并修复 `hevc_qsv` 缺少 `-bf 0` 导致的异构接缝 DTS 畸形与 `20260321` 结尾校验失败（同步升级 `render_fingerprint` 至 `v4`、对齐 `valid_video` `math.isclose` 容差边界）；
  - 修复 `Monitor.reset()` 未随 `dump_perf()` 跨天清零、分离 `qsv_upstream_yields` 与 `qsv_steal_rejected` 计数，并补充 `cleanup_temp_artifacts` 对 `temp/.task_locks/batch-*.lock` 及交付提交后陈旧 `.concat_failures/` 诊断目录的自动清理；
  - 排查 `2026-11-16` 凌晨 SMB 失联事故并修复三处隐患：`companion.build_delivery_mapping()` 对 UNC 路径免 `.resolve()` 触网（顺带整数化时钟校验并复用时长省去二次 `ffprobe`，实测 `20260414` 提速 `6.92s -> 2.48s`）、`prescreen._prescreen_keyframes()` 修复 `first_frame` `UnboundLocalError`，以及跨日与单日 `InputStorageUnavailable` 早停熔断（避免未处理任务被刷成 `FAILED`）；
  - 闭合 `render_tail` 尾段 `t_nv_eta * 0.8 < lightest <= 180s` 调度死区，并经 `verify_cold_run_audit.py` 修复交付 `20260321`（`410,609` 包 0 异常）与 `20260415`（`275,692` 包 0 异常）；同时经同机实测证伪 4 路并肩渲染、`ana_0(CPU)` 替代 CUDA 与 `4.01s GOP` 仅解关键帧方案，详见 [BENCHMARK](BENCHMARK.md)。
- **识别精度专项审计与长静止浓缩升级（2026-11-16，[ADR0089](DECISIONS.md#adr0089全彩-640x360-yolo-管道直通高精确率分段门控与长时静止对数封顶浓缩2026-11-16)）**：
  - 将分析管道升级为 `640x360` `yuvj420p` 单遍复用（Y 平面做灰度运动跟踪，BGR JPEG 送 YOLO），同步修复置信度泄漏、白天漫射/噪音误判 1x `DYNAMIC`/`MICRO_MOTION`/`PRESENCE`、`p20` 噪声门限劫持与长片盲区；
  - 启用 `segment.adaptive_stationary_speed: true` 对数封顶浓缩：基于生产库 `20260326`/`20260321` 对比验证，静止与巡航展示耗时分别压缩 `-29.4m` 与 `-31.9m`（其中 `NIGHT_STATIONARY` 由 `27.7m -> 10.1m`、`26.0m -> 12.2m`），同时保持原有音画时钟闭合与关键帧跳过路径一致。
  - **7 日全量重跑校验与二次收敛（2026-11-17，[ADR0090](DECISIONS.md#adr0090cuda-分析解码抗锯齿下采样统一与无视觉纯音频切片边界收紧2026-11-17)）**：`20260320`–`20260326` 交付成片时长下降 `-23.2% ~ -36.1%`（`20260326` 降至 `155.1m / 9.28x`，包时钟误差 `<= 1 tick`）；随后定位并修复 `scale_cuda` 下采样莫尔条纹跨硬件偏差（切换 `hwdownload,format=nv12,scale=` 后 `CUDA` 与 `QSV` 结果完全一致且误检归零）及无视觉 `DYNAMIC_AUDIO` 前后滚/静音吞并膨胀。
- **当时的自动化验证**：`ruff check`、`compileall` 与 `pytest tests/` 全量通过（6 项 `HOMEVLOG_HARDWARE_TESTS` 硬件专项按预期跳过）；`main.py --doctor` 全项就绪。

## 当前生产默认约束与配置基线

- **关键帧预筛选与精析并发**：`detection.iframe_min_file_duration: 1800.0`、`detection.iframe_fallback_active_ratio: 0.45`；`detection.analysis_max_workers: 3`（1 CUDA + 2 QSV，[ADR0088](DECISIONS.md#adr0088分析并发度收敛全解码渲染权重校准与中间批产物精简2026-11-15)）、`detection.cpu_analysis_workers: 0`（实测多路 CPU 分析线程推高负载且导致整日性能回退）。
- **异构渲染与交付**：`render.nv_tail_concurrency: 3` 配合 `render.nv_tail_use_cpu_decode: true`（[ADR0087](DECISIONS.md)）；`render.cleanup_batches_on_success: true` 交付后自动清理本次临时批次；中间 `batch_*.mp4` 不做 `-movflags +faststart`，仅最终拼接产出前置 MOOV；`output.audio.concat_codec: "aac"`（保证 `< 1 tick` A/V 时钟闭合）。
- **目录与维护约定**：临时运行产物（`temp/`、`logs/`、`data/`）及 `scratch/` 已从交付态剥离；诊断与验证入口为 `main.py --doctor`、`main.py --status`、`scripts/analyze_perf.py`、`scripts/benchmark_day.py`、`scripts/verify_cold_run_audit.py` 与 `scripts/inspect_detection.py`。

## 下一步动作

- 如需针对特定生产日重算并覆盖已交付成片，使用 `uv run python main.py --date <YYYYMMDD> --reanalyze --force-render`。
- 若部署至新主机或更换 GPU/驱动，先运行 `uv run python main.py --doctor` 并核对 `config/settings.yaml` 路径及显存预算。
