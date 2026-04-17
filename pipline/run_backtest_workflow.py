#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单因子回测自动化工作流 (Single-Factor Backtest Pipeline)
=========================================================

给定原始因子序列、股票池和回测区间，自动串联八步完整流程：

    Step 0  数据合并        ─ 合并行业数据 + 合并市值数据（为中性化做准备）
    Step 1  因子预处理      ─ 3MAD缓尾 → Z-Score标准化 → 市值/行业中性化
    Step 2  生成拟交割单    ─ 月度因子截面 × 股票池 allow_flag × 调仓日历
                             ⚠ --start/--end 限定调仓日历范围，避免加载全量历史
    Step 3  生成真实交割单  ─ trade_mask_flag 过滤（停牌/零成交/涨停板）
    Step 4  添加分组标签    ─ 按 factor_rank 等分为 N 组（默认十分位）
    Step 5  回填价格与收益  ─ 复权收盘价 + 月持仓收益率
    Step 6  回测分析        ─ 分组净值曲线、IC/RankIC/IR 汇总输出
    Step 7  可视化          ─ 生成交互式分组净值 HTML 图

    [可选] Step 4-Batch  ─ 对 max_stocks_per_group∈[0,10,25,50,100,200,500]
                           批量重跑 Step 6+7，输出对比汇总表

输出目录结构（均落地到 --out-base/<task_name>/）：
    factor_with_industry.parquet       ← Step 0 行业合并结果
    factor_with_mv.parquet             ← Step 0 市值合并结果
    factor_<name>_<steps>.parquet      ← Step 1 预处理结果
    paper_delivery_order.parquet
    paper_delivery_order.log
    paper_delivery_order_summary.csv
    real_delivery_order.parquet
    real_order_summary.csv
    real_delivery_order_with_group.parquet
    real_delivery_order_with_group_adjclose.parquet
    analysis/
        group_nav_curve.csv
        ic_rankic_timeseries.csv
        ic_summary.csv
    group_nav_curve.html
    [--batch 时] analysis_batch/
        cap_0/   cap_10/   cap_25/   ...

用法示例::

    # 全量运行（默认禁用中性化，因子无行业/市值列）
    python run_backtest_workflow.py \\
        --factor  "E:/path/to/factor_raw.parquet" \\
        --factor-col "Factor_A021" \\
        --pool    "E:/path/to/stock_pool.parquet" \\
        --start   "2015-01-01" \\
        --end     "2024-12-31"

    # 启用中性化（自动合并行业+市值）
    python run_backtest_workflow.py \\
        --factor "E:/path/to/factor_raw.parquet" \\
        --factor-col "Factor_A021" \\
        --pool    "E:/path/to/stock_pool.parquet" \\
        --start   "2015-01-01" \\
        --end     "2024-12-31" \\
        --enable-merge-industry yes \\
        --enable-merge-mv yes \\
        --enable-neutral yes

    # 仅合并行业，不合并市值
    python run_backtest_workflow.py ... --enable-merge-industry yes --enable-neutral no

    # 断点续跑：跳过前 4 步，直接从 Step 5 开始
    python run_backtest_workflow.py ... --skip-to 5

    # 批量分析不同持仓上限
    python run_backtest_workflow.py ... --batch-caps

注意事项:
    - Step 0 合并行业/市值数据为可选；若启用中性化但因子文件已包含 lncap/ind_code，
      可不启用 Step 0 合并，直接设置 --enable-neutral yes。
    - Step 1 中性化需因子文件含 lncap（市值列）与 ind_code（行业列）；
      可通过 Step 0 自动合并，或手动预处理后传入。
    - Step 5 依赖 --price-dir 目录下的日行情 pickle 文件（命名规则：YYYYMMDD.pickle）。
    - build_real_delivery_order.py 需从 dealdeal/ 目录运行，脚本已自动处理。
"""

import argparse
import datetime
import os
import subprocess
import sys
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# 目录常量（相对于 function_breakdown/）
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent
FACTOR_ENG_DIR = BASE_DIR / "factor_engineering"
DEALDEAL_DIR = BASE_DIR / "dealdeal"
BACKTEST_DIR = BASE_DIR / "back_test"
PLOT_DIR = BASE_DIR / "plot"
DEFAULT_OUT_BASE = BASE_DIR / "output"
CALENDAR_PY = BASE_DIR / "trade_calender" / "load_calendar.py"

DEFAULT_PRICE_DIR = Path(
    r"E:\1_basement\quant_research\data\中国A股日行情_AShareEODPrices"
)


# ─────────────────────────────────────────────────────────────────────────────
# CLI 定义
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数。

    返回:
        argparse.Namespace: 包含全部配置项的参数对象。
    """
    p = argparse.ArgumentParser(
        description="单因子回测自动化工作流（因子预处理 → 交割单 → 回测 → 绘图）",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # ─── 必填 ───
    req = p.add_argument_group("必填参数")
    req.add_argument(
        "--factor",
        required=True,
        help="因子原始序列文件路径（parquet 或 csv）\n必须包含 code、date、<factor-col> 三列",
    )
    req.add_argument(
        "--factor-col",
        required=True,
        help="因子值列名，例如 Factor_A021",
    )
    req.add_argument(
        "--pool",
        required=True,
        help="股票池文件路径（parquet）\n必须包含 code、date、allow_flag 列",
    )
    req.add_argument(
        "--start",
        required=True,
        help="回测开始日期，格式 YYYY-MM-DD\n同时用于限定 Step 2 调仓日历范围",
    )
    req.add_argument(
        "--end",
        required=True,
        help="回测结束日期，格式 YYYY-MM-DD\n同时用于限定 Step 2 调仓日历范围",
    )

    # ─── 可选 ───
    opt = p.add_argument_group("可选参数")
    opt.add_argument(
        "--factor-name",
        default=None,
        help="因子简称（用于文件命名/图表标题），默认与 --factor-col 相同",
    )
    opt.add_argument(
        "--price-dir",
        default=str(DEFAULT_PRICE_DIR),
        help=f"日行情数据目录（每日一个 YYYYMMDD.pickle 文件）\n默认: {DEFAULT_PRICE_DIR}",
    )
    opt.add_argument(
        "--out-base",
        default=str(DEFAULT_OUT_BASE),
        help=f"输出根目录，结果将写入 <out-base>/<task-name>/\n默认: {DEFAULT_OUT_BASE}",
    )
    opt.add_argument(
        "--name", default=None, help="任务名称（即输出子目录名），默认自动生成"
    )
    opt.add_argument(
        "--buyday",
        default="month_start",
        help="买入日规则（默认 month_start = 次月初第一个交易日）",
    )
    opt.add_argument(
        "--sellday",
        default="month_end",
        help="卖出日规则（默认 month_end = 当月末最后一个交易日）",
    )
    opt.add_argument(
        "--n-groups", type=int, default=10, help="因子分组数量（默认 10，即十分位）"
    )
    opt.add_argument(
        "--max-stocks-per-group",
        type=int,
        default=0,
        help="Step 6 分析时每组最多保留的股票数（0 = 不限制，默认 0）",
    )
    opt.add_argument(
        "--skip-to",
        type=int,
        default=0,
        choices=range(0, 8),
        metavar="N (0-7)",
        help="从第 N 步开始，跳过前 N-1 步（断点续跑）\n"
        "默认 0 = 从 Step 0（数据合并）开始",
    )
    opt.add_argument(
        "--batch-caps",
        action="store_true",
        default=True,
        help="Step 4 完成后，对不同持仓上限（0,10,25...350）进行批量分析（固定必跑项目）。",
    )

    # ─── 因子预处理参数（Step 1）───
    pre = p.add_argument_group("Step 0 数据合并参数（为中性化准备）")
    pre.add_argument(
        "--enable-merge-industry",
        choices=["yes", "no"],
        default="no",
        help="是否合并行业数据（用于中性化，默认 no）\n自动合并申万行业分类到因子文件",
    )
    pre.add_argument(
        "--enable-merge-mv",
        choices=["yes", "no"],
        default="no",
        help="是否合并市值数据（用于中性化，默认 no）\n"
        "自动合并对数市值 lncap 到因子文件",
    )

    pre2 = p.add_argument_group("Step 1 因子预处理参数")
    pre2.add_argument(
        "--enable-mad3",
        choices=["yes", "no"],
        default="yes",
        help="是否启用 3-MAD 缓尾（默认 yes）",
    )
    pre2.add_argument(
        "--enable-zscore",
        choices=["yes", "no"],
        default="yes",
        help="是否启用截面 Z-Score 标准化（默认 yes）",
    )
    pre2.add_argument(
        "--zscore-method",
        choices=["cross_sectional", "time_series", "global"],
        default="cross_sectional",
        help="Z-Score 方法（默认 cross_sectional）",
    )
    pre2.add_argument(
        "--enable-neutral",
        choices=["yes", "no"],
        default="yes",
        help="是否启用市值/行业中性化（默认 yes）\n"
        "[!] 需因子文件包含 --mv-col 和 --ind-col 所指定的列",
    )
    pre2.add_argument(
        "--mv-col", default="lncap", help="市值列名（默认 lncap，用于中性化）"
    )
    pre2.add_argument(
        "--ind-col", default="ind_code", help="行业列名（默认 ind_code，用于中性化）"
    )

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────


def _banner(msg: str) -> None:
    """打印带边框的步骤标题行。"""
    bar = "─" * 64
    print(f"\n┌{bar}┐")
    print(f"│  {msg:<62}│")
    print(f"└{bar}┘")


def _log(icon: str, msg: str) -> None:
    """打印带图标的单行日志。"""
    print(f"  {icon}  {msg}")


def safe_run(
    cmd: list,
    step_label: str,
    cwd: str = None,
    extra_pythonpath: str = None,
) -> None:
    """
    安全执行子进程命令；非零退出码则抛出 RuntimeError。

    参数:
        cmd              (list):   命令与参数列表（传给 subprocess.run）。
        step_label       (str):    步骤名称，失败时写入错误消息。
        cwd              (str):    子进程工作目录；None 表示继承当前目录。
        extra_pythonpath (str):    追加至 PYTHONPATH 的路径；用于本地模块导入。

    异常:
        RuntimeError: 子进程退出码非零时抛出。
    """
    env = os.environ.copy()
    # 强制所有子进程使用 UTF-8 输出编码，避免 Windows GBK 终端无法编码 Unicode 符号
    env["PYTHONIOENCODING"] = "utf-8"
    if extra_pythonpath:
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{extra_pythonpath}{os.pathsep}{existing}"
            if existing
            else extra_pythonpath
        )

    cmd_str = " ".join(str(c) for c in cmd)
    _log("[>]", f"CMD: {cmd_str}")

    result = subprocess.run(cmd, cwd=cwd, env=env)

    if result.returncode != 0:
        raise RuntimeError(
            f"[FAILED] {step_label} 退出码={result.returncode}\n  命令: {cmd_str}"
        )
    _log("[*]", f"{step_label} 完成")


def _preprocessed_path(
    task_dir: Path, factor_name: str, args: argparse.Namespace
) -> Path:
    """
    根据启用的预处理步骤推算 factor_orchestrate_all.py 的输出文件路径。

    factor_orchestrate_all.py 按已应用步骤拼接文件名：
        factor_{factor_name}_{step1}_{step2}_{step3}.parquet
    例如启用全部三步时输出 factor_{name}_mad3_zscore_neutral.parquet。
    若所有步骤均关闭则输出 factor_{name}_raw.parquet。

    参数:
        task_dir   (Path):               任务输出目录。
        factor_name (str):               因子简称（对应 --factor-name）。
        args        (argparse.Namespace): CLI 参数对象。

    返回:
        Path: 预处理结果的完整文件路径。
    """
    steps = []
    if args.enable_mad3 == "yes":
        steps.append("mad3")
    if args.enable_zscore == "yes":
        steps.append("zscore")
    if args.enable_neutral == "yes":
        steps.append("neutral")
    tag = "_".join(steps) if steps else "raw"
    return task_dir / f"factor_{factor_name}_{tag}.parquet"


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────


def main() -> int:
    """
    主执行入口，按序调度七步回测工作流，并可选批量 cap 分析。

    流程:
        1. 解析参数，确定任务目录及各中间文件路径。
        2. 依据 --skip-to 决定从第几步开始执行。
        3. 逐步通过 subprocess 调用对应脚本，失败则立即终止并报错。
        4. 若 --batch-caps，在 Step 4 后额外触发批量分析。
        5. 全部步骤完成后打印汇总报告。

    返回:
        int: 0 表示成功，1 表示异常。
    """
    args = parse_args()

    factor_path = Path(args.factor).resolve()
    pool_path = Path(args.pool).resolve()
    factor_col = args.factor_col
    factor_name = args.factor_name or factor_col
    out_base = Path(args.out_base)
    skip = args.skip_to

    # ── 确定任务名与输出目录 ──
    if args.name:
        task_name = args.name
    else:
        date_tag = f"{args.start.replace('-', '')}_{args.end.replace('-', '')}"
        pool_tag = pool_path.stem[:24]
        task_name = f"{factor_name}__{pool_tag}__{date_tag}"

    task_dir = out_base / task_name
    task_dir.mkdir(parents=True, exist_ok=True)

    # ── 中间文件路径 ──
    preprocessed_factor = _preprocessed_path(task_dir, factor_name, args)
    paper_order = task_dir / "paper_delivery_order.parquet"
    paper_log = task_dir / "paper_delivery_order.log"
    paper_summary = task_dir / "paper_delivery_order_summary.csv"
    real_order = task_dir / "real_delivery_order.parquet"
    real_order_summary = task_dir / "real_order_summary.csv"
    grouped_order = task_dir / "real_delivery_order_with_group.parquet"
    enriched_order = task_dir / "real_delivery_order_with_group_adjclose.parquet"
    analysis_dir = task_dir / "analysis"
    nav_csv = analysis_dir / "group_nav_curve.csv"
    ic_summary_csv = analysis_dir / "ic_summary.csv"
    plot_html = task_dir / "group_nav_curve.html"

    # ── 任务摘要 ──
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _banner(f"单因子回测工作流  [{ts}]")
    _log("[*]", f"任务名     : {task_name}")
    _log("[*]", f"因子文件   : {factor_path}")
    _log("[*]", f"因子列     : {factor_col}  →  简称: {factor_name}")
    _log("[*]", f"股票池     : {pool_path}")
    _log("[*]", f"回测区间   : {args.start} ~ {args.end}")
    _log("[*]", f"输出目录   : {task_dir}")
    _log("[>]", f"从第 {skip} 步开始执行")

    # ══════════════════════════════════════════════════════════════════════════
    # Step 0  数据合并（行业+市值，为中性化做准备）
    # ══════════════════════════════════════════════════════════════════════════
    merged_factor = factor_path  # 默认使用原始因子文件
    if skip <= 0:
        _banner("Step 0  数据合并（行业/市值，为中性化准备）")

        # Step 0a: 合并行业数据
        if args.enable_merge_industry == "yes":
            _log("[i]", "合并行业数据 (ind_code, ind_name)")
            merged_industry = task_dir / "factor_with_industry.parquet"
            safe_run(
                [
                    sys.executable,
                    str(FACTOR_ENG_DIR / "merge_industry_data.py"),
                    "--factor-path",
                    str(factor_path),
                    "--output",
                    str(merged_industry),
                ],
                step_label="Step 0 - 合并行业数据",
            )
            merged_factor = merged_industry
        else:
            _log("[>]", "跳过行业合并")

        # Step 0b: 合并市值数据
        if args.enable_merge_mv == "yes":
            _log("[i]", "合并市值数据 (lncap)")
            merged_mv = task_dir / "factor_with_mv.parquet"
            # 如果已经合并过行业，则使用带行业的文件；否则使用原始文件
            input_for_mv = (
                merged_factor if args.enable_merge_industry == "yes" else factor_path
            )
            safe_run(
                [
                    sys.executable,
                    str(FACTOR_ENG_DIR / "merge_market_cap.py"),
                    "--factor-path",
                    str(input_for_mv),
                    "--output",
                    str(merged_mv),
                ],
                step_label="Step 0 - 合并市值数据",
            )
            merged_factor = merged_mv
        else:
            _log("[>]", "跳过市值合并")

        # 检查合并后的因子是否包含中性化所需的列
        import pandas as pd

        df_check = pd.read_parquet(merged_factor)
        missing_cols = []
        if args.enable_neutral == "yes":
            if args.mv_col not in df_check.columns:
                missing_cols.append(args.mv_col)
            if args.ind_col not in df_check.columns:
                missing_cols.append(args.ind_col)
            if missing_cols:
                _log("[!]", f"警告：中性化需要但因子缺少列: {missing_cols}")
        _log("[*]", f"合并后因子: {merged_factor.name}")
    else:
        # skip > 0 时，merged_factor 可能未被正确初始化，需要根据 Step 0 是否启用动态判断
        if args.enable_merge_industry == "yes" and args.enable_merge_mv == "yes":
            merged_factor = task_dir / "factor_with_mv.parquet"
        elif args.enable_merge_industry == "yes":
            merged_factor = task_dir / "factor_with_industry.parquet"
        else:
            merged_factor = factor_path
        _log("[>]", f"Step 0 跳过  →  使用: {merged_factor}")

    # ══════════════════════════════════════════════════════════════════════════
    # Step 1  因子预处理（MAD缓尾 → Z-Score → 市值/行业中性化）
    # ══════════════════════════════════════════════════════════════════════════
    if skip <= 1:
        _banner("Step 1  因子预处理（MAD → Z-Score → 中性化）")
        _log(
            "[i]",
            f"MAD缓尾={args.enable_mad3}  Z-Score={args.enable_zscore}"
            f"  中性化={args.enable_neutral}",
        )

        # 优先使用合并后的因子文件（如果 Step 0 执行过），否则使用原始因子
        # 当 skip > 0 时，需要重新判断 merged_factor 的正确路径
        if skip <= 0:
            input_for_step1 = (
                merged_factor if merged_factor != factor_path else factor_path
            )
        else:
            # 断点续跑时，根据 Step 0 配置确定正确的输入文件
            if args.enable_merge_industry == "yes" and args.enable_merge_mv == "yes":
                input_for_step1 = task_dir / "factor_with_mv.parquet"
            elif args.enable_merge_industry == "yes":
                input_for_step1 = task_dir / "factor_with_industry.parquet"
            else:
                input_for_step1 = factor_path
            if not input_for_step1.exists():
                input_for_step1 = factor_path

        safe_run(
            [
                sys.executable,
                str(FACTOR_ENG_DIR / "factor_orchestrate_all.py"),
                "--input",
                str(input_for_step1),
                "--factor-col",
                factor_col,
                "--factor-name",
                factor_name,
                "--output-dir",
                str(task_dir),
                "--enable-mad3",
                args.enable_mad3,
                "--enable-zscore",
                args.enable_zscore,
                "--zscore-method",
                args.zscore_method,
                "--enable-neutral",
                args.enable_neutral,
                "--mv-col",
                args.mv_col,
                "--ind-col",
                args.ind_col,
                "--keep-intermediate",
                "no",
            ],
            step_label="Step 1 - 因子预处理",
        )

        if not preprocessed_factor.exists():
            raise FileNotFoundError(
                f"预期预处理输出文件不存在: {preprocessed_factor}\n"
                f"请检查 factor_orchestrate_all.py 是否正常运行，或调整 --enable-* 参数。"
            )

        # 转换日期格式：从 datetime64 转换为 int64 (YYYYMMDD)，以兼容后续脚本
        _log("[i]", "转换日期格式为 YYYYMMDD 整数格式")
        import pandas as pd

        df = pd.read_parquet(preprocessed_factor)
        if df["date"].dtype == "datetime64[ns]":
            df["date"] = (
                df["date"].dt.year * 10000
                + df["date"].dt.month * 100
                + df["date"].dt.day
            ).astype("int64")
            df.to_parquet(preprocessed_factor, index=False)
            _log("[*]", f"日期格式转换完成")

        _log("[*]", f"预处理输出: {preprocessed_factor.name}")
    else:
        _log("[>]", f"Step 1 跳过  →  使用: {preprocessed_factor}")
        if not preprocessed_factor.exists():
            _log("[!]", f"预处理文件未找到，改用原始因子: {factor_path}")
            preprocessed_factor = factor_path

    # ══════════════════════════════════════════════════════════════════════════
    # Step 2  生成拟交割单
    #         ⚠ 传入 --start/--end 限定调仓日历范围，避免加载全量历史数据
    # ══════════════════════════════════════════════════════════════════════════
    if skip <= 2:
        _banner("Step 2  生成拟交割单（因子截面 × 股票池 allow_flag × 调仓日历）")
        _log("[i]", f"买入规则={args.buyday}  卖出规则={args.sellday}")
        _log("[i]", f"日历范围={args.start} ~ {args.end}（由 --start/--end 控制）")

        safe_run(
            [
                sys.executable,
                str(DEALDEAL_DIR / "build_factor_delivery_order.py"),
                "--factor",
                str(preprocessed_factor),
                "--pool",
                str(pool_path),
                "--calendar-py",
                str(CALENDAR_PY),
                "--output",
                str(paper_order),
                "--log",
                str(paper_log),
                "--factor-col",
                factor_col,
                "--buyday",
                args.buyday,
                "--sellday",
                args.sellday,
                "--start",
                args.start,  # ← 限定调仓日历起止
                "--end",
                args.end,  # ← 限定调仓日历起止
            ],
            step_label="Step 2 - 生成拟交割单",
        )
    else:
        _log("[>]", f"Step 2 跳过  →  使用: {paper_order}")

    # ══════════════════════════════════════════════════════════════════════════
    # Step 3  生成真实交割单（trade_mask_flag：停牌/零成交/涨停板三重过滤）
    #
    # ⚠  build_real_delivery_order.py 通过本地 import 加载 trade_mask_flag.py，
    #    因此必须以 dealdeal/ 为工作目录运行，并将其加入 PYTHONPATH。
    # ══════════════════════════════════════════════════════════════════════════
    if skip <= 3:
        _banner("Step 3  生成真实交割单（停牌/零成交/涨停板过滤）")

        safe_run(
            [
                sys.executable,
                str(DEALDEAL_DIR / "build_real_delivery_order.py"),
                "--paper-order",
                str(paper_order),
                "--pool",
                str(pool_path),
                "--output",
                str(real_order),
                "--summary",
                str(real_order_summary),
            ],
            step_label="Step 3 - 生成真实交割单",
            cwd=str(DEALDEAL_DIR),
            extra_pythonpath=str(DEALDEAL_DIR),
        )
    else:
        _log("[>]", f"Step 3 跳过  →  使用: {real_order}")

    # ══════════════════════════════════════════════════════════════════════════
    # Step 4  添加十分位分组标签
    #         按每期截面内的 factor_rank 均分为 N 组（group_id = 1 最高）
    # ══════════════════════════════════════════════════════════════════════════
    if skip <= 4:
        _banner(f"Step 4  添加分组标签（{args.n_groups} 等分，group_id 1=最高分位）")

        cmd4 = [
            sys.executable,
            str(BACKTEST_DIR / "add_decile_group_from_rank.py"),
            "--input",
            str(real_order),
            "--output",
            str(grouped_order),
            "--n-groups",
            str(args.n_groups),
        ]

        # --batch-caps：Step 4 完成后自动批量跑 Step 6+7（需 Step 5 已完成）
        # 此处仅传 --batch 标记；enriched_order 在 Step 5 后才存在，
        # 所以批量分析由本 pipeline 在 Step 5 之后单独触发（见下方）。
        safe_run(cmd4, step_label="Step 4 - 添加分组标签")
    else:
        _log("[>]", f"Step 4 跳过  →  使用: {grouped_order}")

    # ══════════════════════════════════════════════════════════════════════════
    # Step 5  回填复权收盘价及月持仓收益率
    #         月收益率公式：(buy_month_end_adj_close / buy_date_adj_close) - 1
    # ══════════════════════════════════════════════════════════════════════════
    if skip <= 5:
        _banner("Step 5  回填复权收盘价及月持仓收益率")
        _log("[i]", f"价格目录: {args.price_dir}")

        safe_run(
            [
                sys.executable,
                str(BACKTEST_DIR / "enrich_real_order_adj_close.py"),
                "--order",
                str(grouped_order),
                "--price-dir",
                args.price_dir,
                "--output",
                str(enriched_order),
            ],
            step_label="Step 5 - 回填复权价格与月收益",
        )
    else:
        _log("[>]", f"Step 5 跳过  →  使用: {enriched_order}")

    # ══════════════════════════════════════════════════════════════════════════
    # Step 6  分组净值与 IC 回测分析 (引入双轨)
    # ══════════════════════════════════════════════════════════════════════════
    if skip <= 6:
        _banner("Step 6  分组净值与 IC/RankIC/IR 回测分析 (Scheme1 & Scheme2)")
        for scheme, ret_col in [("Scheme1", "monthly_return_scheme1"), ("Scheme2", "monthly_return_scheme2")]:
            scheme_analysis_dir = task_dir / f"analysis_{scheme.lower()}"
            scheme_analysis_dir.mkdir(parents=True, exist_ok=True)

            cmd6 = [
                sys.executable,
                str(BACKTEST_DIR / "analyze_group_nav_and_ic.py"),
                "--input",
                str(enriched_order),
                "--out-dir",
                str(scheme_analysis_dir),
                "--ret-col",
                ret_col,
                "--start",
                args.start,
                "--end",
                args.end,
            ]
            if args.max_stocks_per_group > 0:
                cmd6 += ["--max-stocks-per-group", str(args.max_stocks_per_group)]

            safe_run(cmd6, step_label=f"Step 6 - 分组净值与IC分析 ({scheme})")
    else:
        _log("[>]", f"Step 6 跳过  →  使用 analysis_scheme1/ 和 analysis_scheme2/")

    # ══════════════════════════════════════════════════════════════════════════
    # Step 7  绘制交互式分组净值曲线图（HTML）
    # ══════════════════════════════════════════════════════════════════════════
    if skip <= 7:
        _banner("Step 7  绘制交互式分组净值曲线图（HTML） (Scheme1 & Scheme2)")
        for scheme in ["Scheme1", "Scheme2"]:
            scheme_nav_csv = task_dir / f"analysis_{scheme.lower()}" / "group_nav_curve.csv"
            scheme_plot_html = task_dir / f"group_nav_curve_{scheme.lower()}.html"

            chart_title = (
                f"Factor [{factor_name}] [{scheme}] NAV Curve | {args.start} → {args.end}"
            )
            safe_run(
                [
                    sys.executable,
                    str(PLOT_DIR / "plot_group_nav_curve.py"),
                    "--input",
                    str(scheme_nav_csv),
                    "--output",
                    str(scheme_plot_html),
                    "--title",
                    chart_title,
                ],
                step_label=f"Step 7 - 分组净值曲线绘图 ({scheme})",
            )

    # ══════════════════════════════════════════════════════════════════════════
    # Step 4-Batch（必跑运行）：批量跑不同持仓上限的 Step 6+7
    # ══════════════════════════════════════════════════════════════════════════
    _banner("Batch  批量分析（必须运行，梯度：0~350）")
    batch_out_dir = task_dir / "analysis_batch"

    safe_run(
        [
                sys.executable,
                str(BACKTEST_DIR / "add_decile_group_from_rank.py"),
                "--input",
                str(real_order),
                "--output",
                str(grouped_order),
                "--n-groups",
                str(args.n_groups),
                "--batch",
                "--enriched-input",
                str(enriched_order),
                "--batch-out-dir",
                str(batch_out_dir),
                "--start",
                args.start,
                "--end",
                args.end,
                "--factor-title",
                factor_name,
            ],
            step_label="Step 4-Batch - 批量 cap 分析",
        )

    # ── 完成汇总 ──
    _banner("[DONE]  全部步骤完成")
    _log("[*]", f"任务目录         : {task_dir}")
    _log("[*]", f"预处理因子       : {preprocessed_factor.name}")
    _log("[*]", f"拟交割单         : {paper_order.name}")
    _log("[*]", f"真实交割单       : {real_order.name}")
    _log("[*]", f"含分组交割单     : {grouped_order.name}")
    _log("[*]", f"含收益交割单     : {enriched_order.name}")
    _log("[*]", f"回测分析目录     : analysis_scheme1/ 和 analysis_scheme2/")
    _log("[*]", f"IC 汇总          : analysis_scheme*/ic_summary.csv")
    _log("[*]", f"批量 cap 结果    : analysis_batch/")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
