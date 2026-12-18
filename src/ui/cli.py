"""HomeVlog 命令行参数构建与规范化模块 (CLI Parser & Argument Normalization).

特性：
- 结构化参数分组 (Target, Pipeline, Diagnostics, Maintenance, UI/Logging)；
- 智能日期容差：自动将 YYYY-MM-DD 归一化为 YYYYMMDD；
- 日期范围与相对日期支持：--date-range (START..END) 与 --days N；
- 规划预览支持 (--dry-run)；
- 状态查看与系统诊断入参支持 (--status, --doctor)。
"""

import argparse
import datetime
import re
from typing import Optional


def normalize_date_string(date_str: str) -> str:
    """将多种常见日期格式归一化为标准 8 位数字格式 YYYYMMDD。
    
    支持格式：
    - 20260320 -> 20260320
    - 2026-03-20 -> 20260320
    - 2026/03/20 -> 20260320
    - 2026.03.20 -> 20260320
    """
    clean = re.sub(r"[-_/\.]", "", date_str.strip())
    if len(clean) == 8 and clean.isdigit():
        # 简单校验合法日期
        try:
            datetime.datetime.strptime(clean, "%Y%m%d")
            return clean
        except ValueError:
            raise ValueError(f"无效的日期数值: {date_str}")
    raise ValueError(f"无法识别的日期格式: '{date_str}', 请使用 YYYYMMDD 或 YYYY-MM-DD")


def parse_date_range(range_str: str) -> list[str]:
    """解析日期范围字符串，支持 'START..END'、'START:END' 或 'START-END'（若为8位-8位）。
    
    返回连续的 YYYYMMDD 列表（闭区间）。
    """
    parts = re.split(r"\.\.|:|(?:(?<=\d{8})-(?=\d{8}))", range_str.strip())
    if len(parts) != 2:
        raise ValueError(f"无效的日期范围表达式: '{range_str}'，正确格式例如: 20260320..20260325")

    start_date = normalize_date_string(parts[0])
    end_date = normalize_date_string(parts[1])

    dt_start = datetime.datetime.strptime(start_date, "%Y%m%d")
    dt_end = datetime.datetime.strptime(end_date, "%Y%m%d")

    if dt_start > dt_end:
        dt_start, dt_end = dt_end, dt_start

    dates = []
    curr = dt_start
    while curr <= dt_end:
        dates.append(curr.strftime("%Y%m%d"))
        curr += datetime.timedelta(days=1)
    return dates


def get_recent_dates(num_days: int, base_date: Optional[datetime.date] = None) -> list[str]:
    """获取以 base_date（默认今天）为基准前推 num_days 天的 YYYYMMDD 列表。"""
    if num_days <= 0:
        return []
    base = base_date or datetime.date.today()
    dates = []
    for i in range(num_days - 1, -1, -1):
        d = base - datetime.timedelta(days=i)
        dates.append(d.strftime("%Y%m%d"))
    return dates


def _positive_int(value: str) -> int:
    try:
        num = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"无效的整数参数: '{value}'") from exc
    if num < 1:
        raise argparse.ArgumentTypeError(f"参数必须为 >= 1 的正整数，收到: {value}")
    return num


class FormattedHelpFormatter(argparse.HelpFormatter):
    """优化后的命令行帮助格式化器，具备更清晰的列宽和排版。"""
    def __init__(self, prog):
        super().__init__(prog, max_help_position=32, width=100)


def build_arg_parser() -> argparse.ArgumentParser:
    """构建分组清晰、体验友好的 HomeVlog 统一命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="🎬 HomeVlog — 家庭监控素材智能浓缩与异构渲染系统",
        formatter_class=FormattedHelpFormatter,
        add_help=True,
    )

    # 1. 目标范围过滤
    group_target = parser.add_argument_group("🎯 目标范围过滤 (Target Selection)")
    date_group = group_target.add_mutually_exclusive_group()
    date_group.add_argument(
        "--date",
        type=str,
        default=None,
        metavar="YYYYMMDD",
        help="指定处理或查看单个日期 (支持 YYYYMMDD 或 YYYY-MM-DD)",
    )
    date_group.add_argument(
        "--date-range",
        type=str,
        default=None,
        metavar="START..END",
        help="指定处理或查看日期范围 (例如: 20260320..20260324)",
    )
    date_group.add_argument(
        "--days",
        type=_positive_int,
        default=None,
        metavar="N",
        help="处理或查看最近 N 天的素材 (N >= 1，例如: --days 7)",
    )
    group_target.add_argument(
        "--cam",
        type=str,
        default=None,
        metavar="CAM",
        help="指定监控机位 (支持逻辑编号如 0/1、配置别名如 baby_room，或 MAC 地址)",
    )
    group_target.add_argument(
        "--failed",
        action="store_true",
        help="仅筛选或重跑存在失败记录的日期机位组 (渲染 FAILED 或含失败切片)",
    )
    group_target.add_argument(
        "--input-dir",
        action="append",
        default=None,
        metavar="PATH",
        help="覆盖 settings.yaml 中的 paths.input_dirs (支持多次指定多个目录)",
    )

    # 2. 流水线阶段与运行控制
    group_pipeline = parser.add_argument_group("⚙️ 流水线阶段控制 (Pipeline & Execution)")
    group_pipeline.add_argument(
        "--stage",
        type=str,
        choices=["all", "analyze"],
        default="all",
        help="指定执行阶段: all(完整流程), analyze(预筛与精析，不渲染)",
    )
    group_pipeline.add_argument(
        "--no-render",
        "--skip-render",
        action="store_true",
        dest="no_render",
        help="跳过 Pass 2 视频渲染 (等价于 --stage analyze)",
    )
    group_pipeline.add_argument(
        "--force-render",
        action="store_true",
        help="重新处理已完成日期（可复用有效批次）；默认跳过已交付记录，即使成片已移走",
    )
    group_pipeline.add_argument(
        "--dry-run",
        action="store_true",
        help="只读规划预览模式：基于当前任务库展示每个日期机位的计划动作，不写入数据库也不转码",
    )
    group_pipeline.add_argument(
        "--skip-corrupt",
        action="store_true",
        help="当遇到不可读或损坏原片时安全降级跳过，允许继续该日剩余正常素材的浓缩交付",
    )
    group_pipeline.add_argument(
        "--no-scan",
        action="store_true",
        help="跳过启动时的输入目录扫描，直接基于任务库已有记录执行",
    )

    # 3. 状态速查与系统诊断
    group_diag = parser.add_argument_group("📊 状态速查与诊断 (Status & Diagnostics)")
    group_diag.add_argument(
        "--status",
        action="store_true",
        help="展示数据库内归档处理进度总览 (默认展示失败、待处理及最近 14 天；配合 --all 查看全量)",
    )
    group_diag.add_argument(
        "--all",
        action="store_true",
        dest="show_all",
        help="配合 --status 展开全部历史归档记录（不折叠 14 天以前已完成日期）",
    )
    group_diag.add_argument(
        "--scan",
        action="store_true",
        help="仅执行输入目录扫描入库并输出切片统计，不执行后续处理",
    )
    group_diag.add_argument(
        "--doctor",
        action="store_true",
        help="执行系统与硬件环境体检 (FFmpeg硬件编解码/CUDA/显存/NAS延迟/模型权重)",
    )
    group_diag.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="以机器可读 JSON 格式输出（适用于 --status、--doctor、--dry-run、--exclude、--migrate-root）",
    )

    # 4. 维护与缓存重置
    group_maint = parser.add_argument_group("🧹 运维与缓存重置 (Maintenance & Cleanup)")
    group_maint.add_argument(
        "--clean-temp",
        action="store_true",
        help="清理临时渲染批次视频与临时脚本 (可独立运行)",
    )
    group_maint.add_argument(
        "--reanalyze",
        action="store_true",
        help="重置指定日期/机位的分析缓存并重新精析；若该日已交付，须同时传 --force-render",
    )
    group_maint.add_argument(
        "--exclude",
        type=str,
        default=None,
        metavar="FILEPATH",
        help="将指定异常/损坏原片标记为 SKIPPED_EXCLUDED，避免阻断全日交付",
    )
    group_maint.add_argument(
        "--exclude-reason",
        type=str,
        default="MANUAL_EXCLUDED",
        metavar="REASON",
        help="配合 --exclude 记录排除原因（默认 MANUAL_EXCLUDED）",
    )
    group_maint.add_argument(
        "--migrate-root",
        nargs=2,
        default=None,
        metavar=("OLD_PREFIX", "NEW_PREFIX"),
        help="批量迁移任务库中的源目录路径前缀（如 NAS 更换 IP 或盘符）",
    )

    # 5. 终端交互与系统配置
    group_ui = parser.add_argument_group("🖥️ 终端显示与系统配置 (UI & Configuration)")
    group_ui.add_argument(
        "--config",
        type=str,
        default=None,
        metavar="PATH",
        help="指定自定义 settings.yaml 配置文件路径",
    )
    group_ui.add_argument(
        "--no-tui",
        "--plain",
        action="store_true",
        dest="no_tui",
        help="禁用动态 Live 仪表盘，启用纯文本流式心跳日志 (适合无头/后台运行)",
    )
    group_ui.add_argument(
        "--debug",
        action="store_true",
        help="开启详细 DEBUG 级日志输出",
    )

    return parser


def resolve_cli_dates(args: argparse.Namespace) -> list[str]:
    """根据 CLI 参数解析出规范化的待处理日期列表。"""
    dates = []
    if getattr(args, "date", None):
        dates.append(normalize_date_string(args.date))
    elif getattr(args, "date_range", None):
        dates.extend(parse_date_range(args.date_range))
    elif getattr(args, "days", None) is not None:
        days = int(args.days)
        if days < 1:
            raise ValueError(f"--days 必须为 >= 1 的正整数，收到: {days}")
        dates.extend(get_recent_dates(days))
    return sorted(list(set(dates)))


def resolve_cli_camera(cam_spec: str | int | None, db=None, config: dict | None = None) -> int | None:
    """Resolve --cam accepting integer index, camera alias (e.g. baby_room), or MAC/suffix.

    Non-numeric camera specs are resolved strictly against `db.camera_registry` so an
    unregistered alias in settings.yaml can never alias onto a different camera's index.
    """
    if cam_spec is None:
        return None
    if isinstance(cam_spec, int):
        return cam_spec
    text = str(cam_spec).strip()
    if not text:
        raise ValueError("机位标识不能为空")
    if text.isdigit():
        return int(text)

    token = text.casefold()
    cfg_cameras = (config or {}).get("cameras", {}) or {}
    mac_candidates = {
        str(mac).strip().casefold()
        for mac, settings in cfg_cameras.items()
        if isinstance(settings, dict) and token in {
            str(settings.get("alias", "")).strip().casefold(),
            str(settings.get("profile", "")).strip().casefold(),
        }
    }
    if db is not None and not db.is_closed:
        rows = db.conn.execute("SELECT camera_id, cam_index FROM camera_registry ORDER BY cam_index")
        matched_indices = []
        for row in rows:
            identity = str(row["camera_id"]).casefold()
            mac, _, _channel = identity.rpartition(":channel")
            if mac_candidates:
                matches = mac in mac_candidates
            else:
                matches = token in (mac, identity) or (
                    re.fullmatch(r"[a-f0-9]{4,12}", token) and
                    re.fullmatch(r"[a-f0-9]{12}", mac) and mac.endswith(token)
                )
            if matches:
                matched_indices.append(int(row["cam_index"]))
        if len(matched_indices) == 1:
            return matched_indices[0]
        if len(matched_indices) > 1:
            raise ValueError(f"机位标识 '{cam_spec}' 匹配到多个机位编号 {matched_indices}，请指定唯一机位")

    if mac_candidates:
        raise ValueError(
            f"机位 '{cam_spec}' 已在配置中定义，但在当前任务库 camera_registry 中尚未登记；"
            "请先运行 `uv run python main.py --scan` 登记该机位，或直接指定数字机位编号"
        )

    known = [
        f"{cfg.get('alias') or mac}({mac})"
        for mac, cfg in cfg_cameras.items()
        if isinstance(cfg, dict)
    ]
    hint = f"（已配置机位: {', '.join(known)}）" if known else ""
    raise ValueError(f"无法识别的机位标识: '{cam_spec}'{hint}")
