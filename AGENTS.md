# HomeVlog

HomeVlog processes long-duration surveillance and home video into condensed daily Vlogs.

When making engineering trade-offs, prioritize:

1. final timeline correctness;
2. recoverability and resumability;
3. bounded hardware and I/O usage;
4. end-to-end pipeline makespan;
5. implementation simplicity.

The system is expected to tolerate NAS instability, damaged media, seek failures, interrupted execution, and heterogeneous hardware.

These constraints apply across the repository unless explicitly replaced by a recorded architecture decision.

### Single-Pass Analysis

Avoid independent full decode pipelines for consumers that can reuse existing decoded data.

### In-Memory Intermediate Frames

Intermediate candidate frames should remain in memory whenever practical.

Do not introduce large numbers of temporary image files as stage-to-stage transport.

### Fault-Tolerant Processing

Isolated media or processing failures should normally:

```text
diagnose → record → safely degrade/skip → continue
```

Do not silently continue when timeline correctness, batch integrity, or final output integrity may be affected.

### Deterministic Timeline

Rendering, subtitles, source-time mapping, and display duration must derive from the shared timeline model.

`timeline.compute_display_plans()` is the authoritative display-plan entry point.

### Controlled Hardware Concurrency

Hardware resources must be managed through the existing scheduler abstractions.

Do not introduce independent concurrency control that bypasses the scheduler.

### Managed FFmpeg Lifecycle

Long-running FFmpeg subprocesses must participate in the repository process lifecycle and be cleanly terminable.

### Resumable Rendering

Rendered batches are transactional work units.

Incomplete output must never be indistinguishable from valid completed output.

### Deterministic Algorithmic Condensation

The final timeline is 100% derived from deterministic algorithmic classification, sensor metrics (motion energy, VAD, YOLO confidence), and configured condensation rules.

Manual review overrides and active-learning feedback loops are retired.

### Performance

Optimize for end-to-end pipeline makespan rather than maximizing utilization of an individual worker or device.

Distinguish wall-clock time from aggregate worker time when evaluating performance.

## Scope and environment

Avoid:
- unrelated refactors during feature or bug-fix work;
- opportunistic cleanup outside the affected subsystem;
- bypassing scheduler, timeline, configuration, persistence, or lifecycle abstractions for local convenience.

Preserve unrelated user modifications.

Use `uv` for the project environment and dependency execution.

Do not replace the configured CUDA-enabled PyTorch environment with a CPU-only build unless explicitly required.

Do not discard, overwrite, reset, stash, or revert unrelated user work.

If repository state is ambiguous, preserve the current state and diagnose before destructive Git operations.

Agent transcripts or tool history may be used as recovery evidence, but they are not a substitute for Git-tracked project state.

## Context routes

Repository documentation is authoritative for persistent project knowledge. Hooks inject relevant guidance for supported tool calls; when no injection is visible, use these routes. Do not load the entire architecture or decision history by default.

| Task | Context |
| --- | --- |
| Non-trivial project work or current state | `docs/PROGRESS.md` |
| Scanner or lazy metadata | `docs/ARCHITECTURE.md`: Metadata Contract; Agent guidance: metadata changes |
| Configuration | `docs/ARCHITECTURE.md`: Configuration Contract; Agent guidance: configuration changes |
| Analysis/prescreen, hardware scheduling, FFmpeg, timeline, rendering or persistence | Matching subsystem sections in `docs/ARCHITECTURE.md`; applicable dated ADRs in `docs/DECISIONS.md` |
| Verification or writing tests | `docs/TESTING.md` (commands, behavioral evidence, fixtures and hardware limitations) |
| Performance claim | `docs/BENCHMARK.md` (workload, machine and baseline); architecture Performance Measurement Contract |
| Structural or cross-module change | `docs/ARCHITECTURE.md`: Architectural Change Boundary; Agent guidance: ADR boundaries; applicable ADRs |
| Editing project documentation | `docs/ARCHITECTURE.md`: Agent guidance: documentation maintenance |

Do not create dated one-off benchmark documents unless explicitly required.
Do not duplicate detailed implementation rules here unless they apply broadly across multiple subsystems.

On a new checkout, install local routing with `python scripts/install_agent_context.py --host codex` (or `agy` / `claude`). Review the Codex hook in the client.

## Completion

Affected behavior has relevant verification evidence; no known regression or incomplete intermediate state is left unreported. Report checks, failures and verification gaps. Current state belongs in `docs/PROGRESS.md`, changed architecture in `docs/ARCHITECTURE.md`, durable decisions in `docs/DECISIONS.md`, and changed performance evidence in `docs/BENCHMARK.md`.

Do not update documentation merely to record that routine work occurred.
Persist information that a future agent would otherwise have to rediscover.
Recurring harness issues may be proposed; changes remain within the authorized scope.

Identify the verification path before changing code.

Before introducing a new abstraction or repository structure, verify that the same responsibility is not already implemented elsewhere.

Before modifying or reverting a file with existing changes, inspect the current diff.
