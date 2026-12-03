"""异构硬件自适应调度器与硬件并发信号量控制模块.

负责管理：
1. Intel UHD 770 (QSV) 与 NVIDIA RTX 3060Ti (NVDEC/NVENC/Tensor Core) 的算力解耦与动态协同；
2. 硬件并发信号量隔离 (NV, QSV, Disk I/O) 与槽位生命周期管理。
"""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import logging
import threading
import time

from src.core.config import load_config
from src.hardware.ffmpeg import FFmpegProcessRegistry

logger = logging.getLogger("homevlog")

_disk_semaphore: threading.Semaphore | None = None
_nv_semaphore: threading.Semaphore | None = None
_qsv_semaphore: threading.Semaphore | None = None
_io_lock = threading.Lock()
_nvml_initialized: bool = False
_nvml_lock = threading.Lock()


def _interrupted():
    return FFmpegProcessRegistry.is_interrupted()


def _acquire_native(sem, timeout, cancel_event=None):
    deadline = time.monotonic() + timeout
    while not _interrupted() and not (cancel_event and cancel_event.is_set()):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        if sem.acquire(timeout=min(.5, remaining)):
            return True
    return False


class FileBudget:
    """Atomic weighted admission avoids deadlock between multi-input render jobs."""
    resource_name = "input I/O"
    def __init__(self, limit):
        self.limit = max(1, int(limit))
        self.available = self.limit
        self.condition = threading.Condition()
        from collections import deque
        self.waiters = deque()

    def acquire(self, timeout=30.0, weight=1, *, cancel_event=None):
        if weight > self.limit:
            raise ValueError("Batch exceeds max_io_concurrency; reduce batch_max_files")
        with self.condition:
            ticket = object()
            self.waiters.append(ticket)
        try:
            deadline = time.monotonic() + timeout
            while True:
                # Deferred cleanup holds Registry while releasing this budget.
                # Query cancellation before acquiring its condition, never in
                # the opposite order, so cancellation and recovery can finish.
                if _interrupted() or (cancel_event and cancel_event.is_set()):
                    return False
                with self.condition:
                    if self.waiters[0] is ticket and self.available >= weight:
                        self.available -= weight
                        return True
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self.condition.wait(timeout=min(.5, remaining))
        finally:
            with self.condition:
                self.waiters.remove(ticket)
                self.condition.notify_all()

    def release(self, weight=1):
        with self.condition:
            if self.available + weight > self.limit:
                raise ValueError("I/O budget released twice")
            self.available += weight
            self.condition.notify_all()


class VideoLease:
    """Acquire hardware then shared file I/O in the same order on every video path."""
    def __init__(self, hardware, inputs=1):
        self.hardware = hardware
        self.disk = None
        self.inputs = max(1, inputs)

    def acquire(self, timeout=30.0, *, cancel_event=None):
        deadline = time.monotonic() + timeout
        self.resource_name = getattr(self.hardware, "resource_name", "video hardware")
        if not _acquire_native(self.hardware, timeout, cancel_event):
            return False
        self.disk = get_disk_semaphore()
        self.resource_name = f"input I/O ({self.inputs} files)"
        try:
            options = {"cancel_event": cancel_event} if cancel_event is not None else {}
            if self.disk.acquire(timeout=max(0, deadline-time.monotonic()), weight=self.inputs, **options):
                return True
        except BaseException:
            self.hardware.release()
            raise
        self.hardware.release()
        return False

    def release(self):
        try:
            self.disk.release(weight=self.inputs)
        finally:
            self.hardware.release()


def get_nv_vram_info(gpu_index: int = 0) -> dict[str, int] | None:
    """获取指定 NVIDIA GPU 当前物理显存信息 (MB)。

    返回 None 表示系统无 NVIDIA GPU、驱动未加载或 NVML 探测不可用。
    成功时返回 {"total_mb": int, "used_mb": int, "free_mb": int}。
    """
    global _nvml_initialized
    try:
        import pynvml
        with _nvml_lock:
            if not _nvml_initialized:
                pynvml.nvmlInit()
                _nvml_initialized = True
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return {
            "total_mb": int(mem.total / 1024 / 1024),
            "used_mb": int(mem.used / 1024 / 1024),
            "free_mb": int(mem.free / 1024 / 1024),
        }
    except Exception:
        return None


def get_nv_vram_free_mb(gpu_index: int = 0) -> int | None:
    """获取指定 NVIDIA GPU 当前物理可用空闲显存 (MB)。"""
    info = get_nv_vram_info(gpu_index)
    if info is not None:
        return info["free_mb"]
    return None


def get_nv_vram_used_mb(gpu_index: int = 0) -> int | None:
    """获取指定 NVIDIA GPU 当前物理已用显存 (MB)。

    返回 None 表示系统无 NVIDIA GPU、驱动未加载或 NVML 探测不可用。
    """
    info = get_nv_vram_info(gpu_index)
    if info is not None:
        return info["used_mb"]
    return None


def acquire_with_retry(
    sem: threading.Semaphore,
    timeout: float = 30.0,
    retries: int = 3,
    *, cancel_event=None,
) -> bool:
    """带超时与重试的信号量获取（AGENTS.md 铁律：禁止无限阻塞的 acquire）。

    防止 prescreen 与 analysis 争用 QSV/NV 信号量时发生死锁：
    单次 acquire 限时 `timeout` 秒，最多尝试 `retries` 次。

    Args:
        sem: 目标信号量。
        timeout: 单次 acquire 超时秒数（推荐 30s）。
        retries: 最大尝试次数（含首次，推荐 3 次）。

    Returns:
        True: 成功持有信号量，调用方必须在 finally 块中恰好 release 一次。
        False: 重试耗尽仍未获取，调用方应走各自的失败返回路径。
    """
    max_attempts = max(1, int(retries))
    options = {"cancel_event": cancel_event} if cancel_event is not None else {}
    for attempt in range(1, max_attempts + 1):
        if _interrupted() or (cancel_event and cancel_event.is_set()):
            return False
        acquired = (sem.acquire(timeout=timeout, **options) if isinstance(sem, (FileBudget, VideoLease))
                    else _acquire_native(sem, timeout, cancel_event))
        if acquired:
            return True
        if _interrupted() or (cancel_event and cancel_event.is_set()):
            return False
        logger.warning(
            "semaphore acquire timeout: %s after %.1fs (attempt %d/%d)",
            getattr(sem, "resource_name", type(sem).__name__), timeout, attempt, max_attempts,
        )
    logger.error("semaphore acquire failed after %d attempts", max_attempts)
    return False


_nvenc_semaphore = None
_nvdec_semaphore = None

class _NvTailCapacity:
    """Own one temporary slot; closing never releases an active media lease."""

    def __init__(self, budget):
        self._budget = budget

    def close(self):
        self._budget._retire_tail_capacity(self)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


class NvencSemaphore(threading.Semaphore):
    """Keep normal admission unchanged and lend one slot to a drained tail.

    Callers must establish that upstream work is finished before borrowing.
    Retirement debt preserves outstanding leases, including Registry-owned
    deferred cleanup, without blocking scope exit or leaking capacity next day.
    """

    def __init__(self, value=2):
        super().__init__(value)
        self._base_capacity = value
        self._tail_owner = None
        self._retirement_debt = 0

    def try_tail_capacity(self, target=3):
        with self._cond:
            if (self._base_capacity != 2 or target != 3
                    or self._tail_owner is not None or self._retirement_debt):
                return None
            owner = _NvTailCapacity(self)
            self._tail_owner = owner
            self._value += 1
            self._cond.notify()
            return owner

    def _retire_tail_capacity(self, owner):
        with self._cond:
            if self._tail_owner is not owner:
                return
            self._tail_owner = None
            if self._value:
                self._value -= 1
            else:
                self._retirement_debt = 1

    def release(self, n=1):
        if n < 1:
            raise ValueError('n must be one or more')
        with self._cond:
            retired = min(n, self._retirement_debt)
            self._retirement_debt -= retired
            available = n - retired
            self._value += available
            self._cond.notify(available)


@contextmanager
def nv_tail_capacity(enabled=True):
    """Temporarily lend a third NV slot after the caller's upstream barrier."""
    owner = get_nvenc_semaphore().try_tail_capacity() if enabled else None
    try:
        yield owner is not None
    finally:
        if owner is not None:
            owner.close()


def reset_semaphores() -> None:
    """重置缓存的信号量，支持热重载配置或单元测试隔离。"""
    global _disk_semaphore, _nv_semaphore, _nvenc_semaphore, _nvdec_semaphore, _qsv_semaphore, _qsv_render_semaphore
    with _io_lock:
        _disk_semaphore = None
        _nv_semaphore = None
        _nvenc_semaphore = None
        _nvdec_semaphore = None
        _qsv_semaphore = None
        _qsv_render_semaphore = None


def get_disk_semaphore() -> threading.Semaphore:
    """获取磁盘 I/O 并发信号量。"""
    global _disk_semaphore
    if _disk_semaphore is None:
        with _io_lock:
            if _disk_semaphore is None:
                config = load_config()
                limit = config.get("hardware", {}).get("max_io_concurrency", 8)
                _disk_semaphore = FileBudget(limit)
    return _disk_semaphore


def get_nvenc_semaphore() -> threading.Semaphore:
    """获取专供 NVENC 渲染 Worker 使用的并发信号量 (默认上限 2)。"""
    global _nvenc_semaphore
    if _nvenc_semaphore is None:
        with _io_lock:
            if _nvenc_semaphore is None:
                config = load_config()
                limit = config.get("hardware", {}).get("max_nv_concurrency", 2)
                _nvenc_semaphore = NvencSemaphore(limit)
                _nvenc_semaphore.resource_name = "NVENC hardware"
    return _nvenc_semaphore


def get_nvdec_semaphore() -> threading.Semaphore:
    """获取专供 NVDEC 分析 Worker 使用的并发信号量 (默认上限 1，与 NVENC 物理解耦)。"""
    global _nvdec_semaphore
    if _nvdec_semaphore is None:
        with _io_lock:
            if _nvdec_semaphore is None:
                config = load_config()
                sched_cfg = config.get("scheduler", {})
                hw_cfg = config.get("hardware", {})
                limit = sched_cfg.get("max_nv_decoders", hw_cfg.get("max_nv_decoders", 1))
                _nvdec_semaphore = threading.Semaphore(limit)
                _nvdec_semaphore.resource_name = "NVDEC hardware"
    return _nvdec_semaphore


def get_nv_semaphore() -> threading.Semaphore:
    """向后兼容别名，返回 NVENC 渲染信号量。"""
    return get_nvenc_semaphore()


_qsv_render_semaphore = None

def get_qsv_semaphore() -> threading.Semaphore:
    """获取 Intel QSV 硬件分析解码并发信号量 (默认上限 max_qsv_concurrency - 1，保留通道供渲染)。"""
    global _qsv_semaphore
    if _qsv_semaphore is None:
        with _io_lock:
            if _qsv_semaphore is None:
                config = load_config()
                hw_cfg = config.get("hardware", {})
                total_limit = hw_cfg.get("max_qsv_concurrency", 8)
                limit = hw_cfg.get("max_qsv_analysis_concurrency", max(1, total_limit - 1))
                _qsv_semaphore = threading.Semaphore(limit)
                _qsv_semaphore.resource_name = "QSV analysis hardware"
    return _qsv_semaphore


def get_qsv_render_semaphore() -> threading.Semaphore:
    """获取 Intel QSV 硬件渲染专用并发信号量 (独立通道，避免分析解码打满导致渲染排队超时)。"""
    global _qsv_render_semaphore
    if _qsv_render_semaphore is None:
        with _io_lock:
            if _qsv_render_semaphore is None:
                config = load_config()
                limit = config.get("hardware", {}).get("max_qsv_render_concurrency", 1)
                _qsv_render_semaphore = threading.Semaphore(limit)
                _qsv_render_semaphore.resource_name = "QSV render hardware"
    return _qsv_render_semaphore


class WorkStealingManager:
    """
    异构硬件自适应工作窃取调度器 (Heterogeneous Adaptive Work-Stealing Scheduler)
    
    协调 Intel UHD 770 (QSV) 与 NVIDIA RTX 3060Ti (NVDEC/NVENC/Tensor Core) 的算力解耦与动态协同：
    - NORMAL_DECOUPLED: Prescreen & Analysis 默认 100% 走 QSV，3060Ti 专职 YOLO 与 NVENC 渲染。
    - COOPERATIVE_BURST: 当 analysis_queue 积压超过高水位 (watermark_high) 且 3060Ti 未渲染时，
      动态调度 NVDEC ("cuda") 协同解码抽干队列。
    - RENDER_PREEMPTION_YIELD: 当 Pass 2 NVENC 批次渲染启动时，强制让步 NVDEC，
      所有新增分析任务降级回 QSV，杜绝 NVENC 会话超限与显存/PCIe带宽争用。
    """

    def __init__(self, config: dict | None = None):
        if config is None:
            config = load_config()
        self.config = config

        sched_cfg = config.get("scheduler", {})
        hw_cfg = config.get("hardware", {})

        self.watermark_high: int = sched_cfg.get("watermark_high", 10)
        self.watermark_low: int = sched_cfg.get("watermark_low", 3)
        self.nvdec_cooperative: bool = sched_cfg.get("nvdec_cooperative", True)
        self.max_nv_decoders: int = sched_cfg.get(
            "max_nv_decoders",
            hw_cfg.get("max_nv_decoders", 1),
        )
        self.heavy_duration_s: float = float(sched_cfg.get("heavy_file_duration_s", 600.0))
        self.heavy_nvdec_wait_s: float = float(sched_cfg.get("heavy_nvdec_wait_s", 0.0))
        self.device: str = hw_cfg.get("device", "cuda:0")
        self.cold_start_burst: bool = sched_cfg.get("cold_start_burst", False)
        self.cooperative_during_render: bool = sched_cfg.get("cooperative_during_render", False)
        self.vram_watermark_mb: int = sched_cfg.get(
            "vram_watermark_mb",
            hw_cfg.get("vram_watermark_mb", 6200),
        )
        self._vram_probe_fn = get_nv_vram_used_mb
        self._last_vram_warn_time = 0.0

        # R2: 尾段自适应工作窃取 (Work Stealing) 配置绑定
        self.steal_enabled: bool = bool(
            sched_cfg.get("steal_enabled", sched_cfg.get("work_stealing_enabled", True))
        )
        self.steal_backlog_threshold: int = int(sched_cfg.get("steal_backlog_threshold", 2))
        self.steal_vram_margin_mb: int = int(sched_cfg.get("steal_vram_margin_mb", 3072))
        self.steal_sublongest_max_duration: float = float(
            sched_cfg.get("steal_sublongest_max_duration", self.heavy_duration_s)
        )
        self.steal_sublongest_min_duration: float = float(
            sched_cfg.get("steal_sublongest_min_duration", 300.0)
        )
        self._vram_info_fn = get_nv_vram_info
        self._vram_margin_probe_fn = get_nv_vram_free_mb
        self.heavy_tasks_cleared: bool = True

        self._lock = threading.Lock()
        self._slot_condition = threading.Condition(self._lock)
        self._render_active_count = 0
        self._active_nv_decoders = 0
        self._state = "NORMAL_DECOUPLED"

    def set_vram_probe_fn(self, fn) -> None:
        """设置显存探测函数（支持单元测试注入 Mock）。"""
        with self._lock:
            self._vram_probe_fn = fn

    def set_vram_info_fn(self, fn) -> None:
        """设置显存信息探测函数（支持单元测试注入 Mock）。"""
        with self._lock:
            self._vram_info_fn = fn

    def set_vram_margin_probe_fn(self, fn) -> None:
        """设置显存裕度探测函数（支持单元测试注入 Mock）。"""
        with self._lock:
            self._vram_margin_probe_fn = fn

    def is_vram_under_pressure(self) -> bool:
        """检测当前显卡物理显存是否超过安全水位线。"""
        if self._vram_probe_fn is None:
            return False
        try:
            used_mb = self._vram_probe_fn()
            if used_mb is not None and used_mb >= self.vram_watermark_mb:
                now = time.monotonic()
                if now - getattr(self, "_last_vram_warn_time", 0.0) >= 60.0:
                    self._last_vram_warn_time = now
                    logger.warning(
                        "WorkStealing: VRAM usage (%d MB) exceeded watermark (%d MB), yielding NVDEC decode to QSV to prevent OOM (dGPU YOLO & NVENC remain active)",
                        used_mb,
                        self.vram_watermark_mb,
                    )
                return True
        except Exception as e:
            logger.debug("WorkStealing: VRAM probe error: %s", e)
        return False

    def has_vram_headroom(self) -> bool:
        """Admit optional extra work only with a valid sample below the watermark.

        Unlike ordinary decode fallback, an unavailable probe must not authorize
        an additional NV render worker. This is an admission check, not a lease.
        """
        import math

        probe = self._vram_probe_fn
        if probe is None:
            return False
        try:
            used_mb = probe()
            return (used_mb is not None and math.isfinite(used_mb)
                    and 0 <= used_mb < self.vram_watermark_mb)
        except Exception as exc:
            logger.debug("WorkStealing: extra NV admission probe failed: %s", exc)
            return False

    def has_vram_margin(self, min_margin_mb: int = 3072, gpu_index: int = 0) -> bool:
        """查询 NVIDIA GPU 物理可用显存裕度是否满足工作窃取准入门限。

        返回 True 当且仅当：
        1. 物理剩余可用显存 >= min_margin_mb (默认 3072 MB)；
        2. 当前已用显存 < vram_watermark_mb (默认 6200 MB)；
        3. 探测采样值有效且非 NaN/Inf。
        若探测不可用、抛出异常或返回 None，则保守返回 False。
        """
        import math

        margin_fn = getattr(self, "_vram_margin_probe_fn", None)
        used_fn = getattr(self, "_vram_probe_fn", None)
        info_fn = getattr(self, "_vram_info_fn", None)

        if margin_fn is None and used_fn is None:
            return False

        free_mb = None
        used_mb = None

        if margin_fn is not None:
            try:
                try:
                    sample = margin_fn(gpu_index=gpu_index)
                except TypeError:
                    sample = margin_fn()
                if sample is not None:
                    if isinstance(sample, dict):
                        free_mb = sample.get("free_mb")
                        if "used_mb" in sample and used_mb is None:
                            used_mb = sample.get("used_mb")
                    elif isinstance(sample, (int, float)):
                        free_mb = float(sample)
            except Exception as exc:
                logger.debug("WorkStealing: VRAM margin probe error: %s", exc)
                return False

        if free_mb is None and info_fn is not None:
            try:
                try:
                    info = info_fn(gpu_index=gpu_index)
                except TypeError:
                    info = info_fn()
                if info is not None and isinstance(info, dict):
                    free_mb = info.get("free_mb")
                    if "used_mb" in info and used_mb is None:
                        used_mb = info.get("used_mb")
            except Exception as exc:
                logger.debug("WorkStealing: VRAM info probe error: %s", exc)
                return False

        if used_fn is not None:
            try:
                try:
                    u_sample = used_fn(gpu_index=gpu_index)
                except TypeError:
                    u_sample = used_fn()
                if u_sample is not None and isinstance(u_sample, (int, float)):
                    used_mb = float(u_sample)
            except Exception as exc:
                logger.debug("WorkStealing: VRAM used probe error: %s", exc)
                return False

        if free_mb is None and used_mb is not None:
            total_mb = getattr(self, "vram_total_mb", 8192)
            free_mb = total_mb - used_mb

        if free_mb is None or not math.isfinite(free_mb):
            return False

        if free_mb < min_margin_mb:
            return False

        if used_mb is not None:
            if not math.isfinite(used_mb):
                return False
            if used_mb >= self.vram_watermark_mb:
                return False

        return True

    def can_worker_0_steal(
        self,
        queue_size: int,
        heavy_tasks_cleared: bool = True,
    ) -> bool:
        """评估 Worker 0 尾段工作窃取五道门限准入策略 (Five-Gate Admission):
        Gate 1: 启用开关 (steal_enabled)；
        Gate 2: 夜间重任务已出清 (heavy_tasks_cleared is True)；
        Gate 3: Worker 0 NVDEC 算力空闲 (active_nv_decoders < max_nv_decoders)；
        Gate 4: QSV 队列积压超过门限 (queue_size >= steal_backlog_threshold)；
        Gate 5: 物理空闲显存裕度充沛 (has_vram_margin(steal_vram_margin_mb))。
        """
        with self._lock:
            if not getattr(self, "steal_enabled", True):
                return False
            if not heavy_tasks_cleared:
                return False
            if self._active_nv_decoders >= self.max_nv_decoders:
                return False
            if queue_size < getattr(self, "steal_backlog_threshold", 2):
                return False
            margin_mb = getattr(self, "steal_vram_margin_mb", 3072)
            if not self.has_vram_margin(margin_mb):
                return False
            return True

    def can_steal_analysis_task(
        self,
        queue_size: int,
        heavy_tasks_cleared: bool = True,
    ) -> bool:
        """Alias for can_worker_0_steal."""
        return self.can_worker_0_steal(queue_size, heavy_tasks_cleared=heavy_tasks_cleared)

    def enable_cold_start_burst(self) -> None:
        """激活冷启动破冰模式：在渲染任务就绪前优先调用 NVDEC 协同解码冲刷队列。"""
        with self._lock:
            self.cold_start_burst = True

    def disable_cold_start_burst(self) -> None:
        """停用冷启动破冰模式，回归常规水位线管控。"""
        with self._lock:
            self.cold_start_burst = False

    def register_render_start(self) -> None:
        """Pass 2 NVENC 渲染批次开始信号。"""
        with self._lock:
            self._render_active_count += 1
            self.cold_start_burst = False
            if not self.cooperative_during_render:
                self._state = "RENDER_PREEMPTION_YIELD"

    def register_render_end(self) -> None:
        """Pass 2 NVENC 渲染批次结束信号：恢复 NVDEC 工作窃取能力。"""
        with self._lock:
            self._render_active_count = max(0, self._render_active_count - 1)
            if self._render_active_count == 0:
                self._state = "NORMAL_DECOUPLED"

    @property
    def is_render_active(self) -> bool:
        with self._lock:
            return self._render_active_count > 0

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def active_nv_decoders(self) -> int:
        with self._lock:
            return self._active_nv_decoders

    def get_analysis_device(
        self,
        queue_size: int = 0,
        is_render_active: bool | None = None,
        prescreen_idle: bool = False,
        file_duration: float = 0.0,
        is_stolen: bool = False,
    ) -> str:
        """
        根据队列水位、渲染状态与任务负载成本 (file_duration) 决策当前分析任务的解码硬件设备。
        
        返回值: "qsv" | "cuda"
        """
        with self._lock:
            # R2: 工作窃取专属通道 (Tail Work Stealing)
            # 若任务已被窃取（次长切片），在显存安全且 NVDEC 算力空闲时授权 CUDA 解码，
            # 绝对不进入 RENDER_PREEMPTION_YIELD 让步逻辑！
            if is_stolen:
                if self.is_vram_under_pressure():
                    self._state = "VRAM_PRESSURE_YIELD"
                    return "qsv"
                if self._active_nv_decoders < self.max_nv_decoders:
                    self._state = "TAIL_WORK_STEALING"
                    return "cuda"
                return "qsv"

            render_active = (
                is_render_active if is_render_active is not None else (self._render_active_count > 0)
            )

            is_heavy = (file_duration >= self.heavy_duration_s)

            if prescreen_idle and not is_heavy:
                self._state = "NORMAL_DECOUPLED"
                return "qsv"

            if not self.nvdec_cooperative or "cuda" not in self.device.lower():
                self._state = "NORMAL_DECOUPLED"
                return "qsv"

            # 显存物理安全防御：已用显存超警戒线时强制让步 QSV
            if self.is_vram_under_pressure():
                self._state = "VRAM_PRESSURE_YIELD"
                return "qsv"

            # 重型文件成本感知优先路由 (ADR0080):
            # 55分钟夜间巨型文件在 NVDEC 上快 5.35x (94s vs QSV 505s)，优先派往 CUDA 释放 QSV
            if is_heavy:
                if self._active_nv_decoders < self.max_nv_decoders:
                    self._state = "COOPERATIVE_BURST" if not render_active else "COOPERATIVE_RENDER_COEXIST"
                    return "cuda"
                if render_active and not self.cooperative_during_render:
                    self._state = "RENDER_PREEMPTION_YIELD"
                    return "qsv"
                return "cuda"

            # 渲染进行中分支：开启协同且显存安全时，采用滞回控制 (Hysteresis) 借调 NVDEC 槽位，避免频繁让步抖动
            if render_active:
                if self.cooperative_during_render:
                    in_coop = (self._state == "COOPERATIVE_RENDER_COEXIST")
                    should_coop = (queue_size >= self.watermark_high) or (in_coop and queue_size > self.watermark_low)
                    if should_coop:
                        self._state = "COOPERATIVE_RENDER_COEXIST"
                        if self._active_nv_decoders < self.max_nv_decoders:
                            return "cuda"
                        return "qsv"
                self._state = "RENDER_PREEMPTION_YIELD"
                return "qsv"

            # 冷启动破冰协同条件：显式启用了 cold_start_burst 且队列有一定积压 (> watermark_low) 且无渲染运行
            is_cold_burst = (
                self.cold_start_burst
                and self._render_active_count == 0
                and queue_size > self.watermark_low
            )
            is_queue_backlog = (queue_size >= self.watermark_high)

            if is_cold_burst or is_queue_backlog:
                if self._active_nv_decoders < self.max_nv_decoders:
                    self._state = "COOPERATIVE_BURST"
                    return "cuda"
                else:
                    return "qsv"
            elif queue_size <= self.watermark_low:
                self._state = "NORMAL_DECOUPLED"
                return "qsv"
            else:
                if self._state in ("COOPERATIVE_BURST", "COOPERATIVE_RENDER_COEXIST") and self._active_nv_decoders < self.max_nv_decoders:
                    return "cuda"
                return "qsv"

    def acquire_nvdec_slot(self, timeout: float = 0.0, is_stolen: bool = False) -> bool:
        """尝试占用一个 NVDEC 解码协同槽位。若 timeout > 0，在槽位满时等待释放。"""
        deadline = time.monotonic() + timeout if timeout > 0 else 0.0
        with self._slot_condition:
            while True:
                if not is_stolen and self._render_active_count > 0 and not self.cooperative_during_render:
                    return False
                if self.is_vram_under_pressure():
                    self._state = "VRAM_PRESSURE_YIELD"
                    return False
                if self._active_nv_decoders < self.max_nv_decoders:
                    self._active_nv_decoders += 1
                    return True
                if timeout <= 0:
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._slot_condition.wait(timeout=min(remaining, 1.0))

    def release_nvdec_slot(self) -> None:
        """释放 NVDEC 解码协同槽位。"""
        with self._slot_condition:
            self._active_nv_decoders = max(0, self._active_nv_decoders - 1)
            self._slot_condition.notify_all()

    @contextmanager
    def lease_device(
        self,
        queue_size: int = 0,
        prescreen_idle: bool = False,
        file_duration: float = 0.0,
        is_stolen: bool = False,
    ):
        """上下文管理器：自动决策解码设备并在使用 CUDA 时安全管理 NVDEC 槽位生命周期。"""
        is_heavy = (file_duration >= self.heavy_duration_s)
        # 重型文件等待 NVDEC 槽位释放（NVDEC 100s 远快于 QSV 800s）；轻型文件不等待即刻让步 QSV
        timeout = float(getattr(self, "heavy_nvdec_wait_s", 120.0)) if is_heavy else 0.0
        device = self.get_analysis_device(
            queue_size,
            prescreen_idle=prescreen_idle,
            file_duration=file_duration,
            is_stolen=is_stolen,
        )
        acquired_slot = False
        if device == "cuda":
            if self.acquire_nvdec_slot(timeout=timeout, is_stolen=is_stolen):
                acquired_slot = True
            else:
                device = "qsv"
        try:
            yield device
        finally:
            if acquired_slot:
                self.release_nvdec_slot()
            if is_stolen:
                with self._lock:
                    if self._active_nv_decoders == 0:
                        if self._render_active_count > 0:
                            self._state = "COOPERATIVE_RENDER_COEXIST" if self.cooperative_during_render else "RENDER_PREEMPTION_YIELD"
                        else:
                            self._state = "NORMAL_DECOUPLED"


@dataclass
class RenderBatchItem:
    """渲染批次载荷元数据。"""
    b_idx: int
    files: list[str]
    dynamic_duration: float
    sequence: int = 0


class DualEndedBatchQueue:
    """线程安全的双端批次调度队列：
    支持 NVENC 从队首按 LPT (最长优先) 消费最重任务，
    支持 QSV 从队尾按 SPT (最短优先) 在安全门限内逆向窃取轻中度任务。
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._items: deque[RenderBatchItem] = deque()
        self._seq = 0

    def put(self, b_idx: int, files: list[str], dynamic_duration: float) -> None:
        """插入批次，保持按 dynamic_duration 降序排列 (动态时长相同则按 sequence 升序)。"""
        with self._lock:
            self._seq += 1
            item = RenderBatchItem(
                b_idx=b_idx,
                files=list(files),
                dynamic_duration=float(dynamic_duration),
                sequence=self._seq,
            )
            inserted = False
            for idx, existing in enumerate(self._items):
                if item.dynamic_duration > existing.dynamic_duration:
                    self._items.insert(idx, item)
                    inserted = True
                    break
                elif item.dynamic_duration == existing.dynamic_duration:
                    if item.sequence < existing.sequence:
                        self._items.insert(idx, item)
                        inserted = True
                        break
            if not inserted:
                self._items.append(item)
            self._not_empty.notify()

    def pop_heaviest(self, timeout: float = 0.5, *, preferred_batch: int | None = None) -> RenderBatchItem | None:
        """NVENC 消费入口：从队首取出动态时长最大的批次 (LPT)。"""
        with self._not_empty:
            deadline = time.monotonic() + timeout
            while not self._items:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._not_empty.wait(timeout=min(0.5, remaining))
            if preferred_batch is not None:
                for item in self._items:
                    if item.b_idx == preferred_batch:
                        self._items.remove(item)
                        return item
            return self._items.popleft()

    def steal_lightest(self, max_dynamic_s: float, eligible_fn=None) -> RenderBatchItem | None:
        """QSV 窃取入口：若队尾最轻批次的动态时长 <= max_dynamic_s，则逆向窃取 (SPT)。"""
        with self._lock:
            if not self._items:
                return None
            tail = self._items[-1]
            if tail.dynamic_duration <= max_dynamic_s and (eligible_fn is None or eligible_fn(tail)):
                return self._items.pop()
            return None

    def lightest_dynamic_duration(self) -> float | None:
        """Inspect eligibility without removing or reordering a queued batch."""
        with self._lock:
            return self._items[-1].dynamic_duration if self._items else None

    def notify_all(self) -> None:
        """唤醒所有等待中的 worker。"""
        with self._not_empty:
            self._not_empty.notify_all()

    def qsize(self) -> int:
        with self._lock:
            return len(self._items)

    def empty(self) -> bool:
        with self._lock:
            return len(self._items) == 0

