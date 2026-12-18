# HomeVlog Agent Guide

Global invariants and context routing for HomeVlog (local-first surveillance & home video condensation pipeline). Keep this file under 80 lines; load linked docs only when triggered.

## Trade-off Priority
1. Final timeline correctness
2. Recoverability and resumability (tolerate NAS instability, damaged media, seek failures, interruptions)
3. Bounded hardware and I/O usage
4. End-to-end pipeline makespan (distinguish wall-clock from aggregate worker time)
5. Implementation simplicity

## Core Invariants
- **Deterministic timeline & condensation**: Rendering, subtitles, source-time mapping, and display durations `MUST` derive from `timeline.compute_display_plans()`. Condensation is 100% deterministic algorithmic (manual review overrides and active-learning loops are retired).
- **Single-pass & in-memory**: Reuse decoded data across consumers; keep intermediate candidate frames in memory instead of stage-to-stage temporary image files.
- **Fault-tolerant & transactional delivery**: Isolated failures follow `diagnose → record → safely degrade/skip → continue` only when timeline, batch, and delivery integrity remain intact. Rendered batches are transactional and resumable; incomplete output `MUST NOT` look complete.
- **Managed concurrency & FFmpeg lifecycle**: All hardware/I/O concurrency `MUST` go through the existing scheduler abstractions. Long-running FFmpeg subprocesses `MUST` participate in the repository process lifecycle and terminate cleanly.
- **Safety & environment boundaries**: Use `uv` and preserve the locked CUDA-enabled PyTorch environment (never downgrade to CPU-only unless explicitly asked). Never upload family videos to the cloud. Preserve unrelated user changes; inspect diffs before editing and diagnose ambiguous Git state before destructive operations.

## Verification (Single Source of Truth)
- Lint & syntax: `uv run ruff check main.py src scripts tests` and `uv run python -m compileall -q main.py src scripts tests`
- Tests: run affected subsystem tests first, then `uv run python -m pytest tests/ -q --durations=10` (set `$env:HOMEVLOG_HARDWARE_TESTS = '1'` on capable hosts for hardware smoke)
- Identify the verification path before editing code; verify no existing abstraction already covers a new responsibility.

## Load On Demand
Hooks inject relevant context automatically; on a new checkout run `python scripts/install_agent_context.py --host codex` (or `agy` / `claude`). When no injection is visible, load only what applies:
- Current milestone state or non-trivial work -> `docs/PROGRESS.md`
- Scanner / lazy metadata -> `docs/ARCHITECTURE.md` (Metadata Contract)
- Configuration changes -> `docs/ARCHITECTURE.md` (Configuration Contract)
- Analysis, hardware scheduling, FFmpeg, timeline, rendering, or persistence -> matching section in `docs/ARCHITECTURE.md` + applicable ADRs in `docs/DECISIONS.md`
- Verification, behavioral fixtures, or hardware limits -> `docs/TESTING.md`
- Performance claims or baselines -> `docs/BENCHMARK.md`
- User CLI usage, defaults, or troubleshooting -> `README.md`

## Doc Sync Triggers
- Changed CLI flags, defaults, setup/recovery steps, or product boundaries -> update `README.md`
- Changed subsystem architecture, data contracts, or schemas -> update `docs/ARCHITECTURE.md`
- Made a durable architectural trade-off -> append an ADR to `docs/DECISIONS.md`
- Changed current milestone status or open unverified gaps -> update `docs/PROGRESS.md`
- Changed performance baselines or measurement conditions -> update `docs/BENCHMARK.md`
- Do not create dated one-off benchmark docs or update docs merely to record routine work.

## Completion
A task is complete only when affected behavior has relevant verification passing with current output and zero regressions. Report checks run, failures, and unverified gaps truthfully.
