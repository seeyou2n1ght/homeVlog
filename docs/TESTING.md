# 测试与验收

## 执行

先运行受影响子系统的专项。阶段提交涉及多个子系统时，再运行一次全库。沿用 uv 锁定的 PyTorch 环境。

```powershell
uv run ruff check main.py src scripts tests
uv run python -m compileall -q main.py src scripts tests
uv run python -m pytest tests/ -q --durations=10
```

在具备对应硬件的 PowerShell 会话中设置 `$env:HOMEVLOG_HARDWARE_TESTS = '1'` 后执行测试，即可包含硬件专项。合成端到端测试使用软件 FFmpeg，数据库、媒体、批次和遥测由 `tests/conftest.py` 隔离到临时目录。

## Behavioral verification requirement

并发、FFmpeg、时间轴、恢复、持久化和硬件调度变更须验证对应的运行行为。优先扩展现有子系统测试，共用夹具和合成媒体。

| 范围 | 需要观察的结果 |
| --- | --- |
| 扫描与持久化 | 目录中断后保留已提交批次，重复扫描去重，零字节与访问失败分别处理；重析保留人工排除及原因 |
| 预筛与精析 | 灰度取值、迟到短事件、解码完成度、前片依赖与换源失效 |
| 时间轴与渲染 | 共享展示计划、整数帧与采样时钟、真实声音起止、叠字和实际批次接缝 |
| 并发与恢复 | 许可恰好归还一次，终止未确认时保留租约，失败或中断后可恢复批次和交付包 |
| 合成端到端 | 多机位扫描、动静判定、软件编码、伴生资产、遥测与重跑复用；提交前从第二连接补录同日素材，首次回滚后重试纳入 |

## 实机交付

新主机或驱动变更后先执行 `uv run python main.py --doctor`。整日交付后用 `uv run python scripts/verify_cold_run_audit.py <YYYYMMDD>` 核对媒体身份、交付时的包时钟记录、输出帧覆盖和实际接缝。整日耗时需固定输入、配置与缓存条件；识别质量和真实 SMB 故障恢复各需对应的实测证据。[性能测量与历史基线](BENCHMARK.md)
