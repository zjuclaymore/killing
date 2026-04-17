#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_ORDER = Path(
    r"E:\1_basement\quant_research\back_test\sigle_factor_test\function_breakdown\back_test\factor_A021_real_delivery_order_with_group.parquet"
)
DEFAULT_PRICE_DIR = Path(
    r"E:\1_basement\quant_research\data\中国A股日行情_AShareEODPrices"
)
DEFAULT_OUTPUT = Path(
    r"E:\1_basement\quant_research\back_test\sigle_factor_test\function_breakdown\back_test\factor_A021_real_delivery_order_with_group_adjclose.parquet"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="为真实交割单回填两套收益率（Scheme 1: 月首交割，Scheme 2: 月末交割）"
    )
    parser.add_argument("--order", type=str, default=str(DEFAULT_ORDER), help="真实交割单 parquet")
    parser.add_argument("--price-dir", type=str, default=str(DEFAULT_PRICE_DIR), help="中国A股日行情目录")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT), help="输出 parquet")
    return parser.parse_args()


def code_to_wind(code: str) -> str:
    c = str(code).zfill(6)
    if c.startswith(("8", "4")) or c.startswith("92"):
        return f"{c}.BJ"
    if c.startswith(("5", "6", "9")):
        return f"{c}.SH"
    return f"{c}.SZ"


def load_adj_close_for_date(price_dir: Path, ymd: int) -> pd.DataFrame:
    p = price_dir / f"{ymd}.pickle"
    if not p.exists():
        return pd.DataFrame(columns=["Wind代码", "adj_close"])

    df = pd.read_pickle(p)
    need = ["Wind代码", "复权收盘价(元)"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"价格文件缺少必要列 {miss}: {p}")

    out = df[["Wind代码", "复权收盘价(元)"]].copy()
    out = out.rename(columns={"复权收盘价(元)": "adj_close"})
    out["Wind代码"] = out["Wind代码"].astype(str).str.upper()
    out = out.dropna(subset=["Wind代码", "adj_close"]).drop_duplicates("Wind代码", keep="last")
    return out


def build_ym_calendar_map(trade_dates: pd.Series) -> pd.DataFrame:
    d = pd.to_datetime(trade_dates.astype(str), format="%Y%m%d", errors="coerce").dropna().sort_values()
    df = pd.DataFrame({"trade_date": d, "ym": d.dt.to_period("M").astype(str)})

    # 获取每个月的开头和结尾
    m_start = df.groupby("ym", as_index=False)["trade_date"].min().rename(columns={"trade_date": "m_start"})
    m_end = df.groupby("ym", as_index=False)["trade_date"].max().rename(columns={"trade_date": "m_end"})

    cal = pd.merge(m_start, m_end, on="ym").sort_values("ym").reset_index(drop=True)
    cal["m_start_int"] = cal["m_start"].dt.strftime("%Y%m%d").astype(int)
    cal["m_end_int"] = cal["m_end"].dt.strftime("%Y%m%d").astype(int)

    # 偏移计算未来的交易日（避免按自然月直接+1的错位问题，通过 shift 即保证取到实际的下一个有交易的月份）
    cal["next_ym_m_start_int"] = cal["m_start_int"].shift(-1).astype("Int64")
    cal["next_ym_m_end_int"] = cal["m_end_int"].shift(-1).astype("Int64")
    cal["next_next_ym_m_start_int"] = cal["m_start_int"].shift(-2).astype("Int64")

    return cal[["ym", "m_end_int", "next_ym_m_start_int", "next_ym_m_end_int", "next_next_ym_m_start_int"]]


def main() -> int:
    args = parse_args()
    order_path = Path(args.order)
    price_dir = Path(args.price_dir)
    output_path = Path(args.output)

    if not order_path.exists():
        raise FileNotFoundError(f"交割单不存在: {order_path}")
    if not price_dir.exists():
        raise FileNotFoundError(f"价格目录不存在: {price_dir}")

    order = pd.read_parquet(order_path)
    req = ["code", "year_month"]
    miss = [c for c in req if c not in order.columns]
    if miss:
        raise ValueError(f"交割单缺少必要列: {miss}")

    order = order.copy()
    order["code"] = order["code"].astype(str).str.zfill(6)
    order["Wind代码"] = order["code"].map(code_to_wind)

    # 用目录中文件名作为交易日全集，计算每个月的日历边界
    trade_dates = pd.Series([p.stem for p in price_dir.glob("*.pickle") if p.stem.isdigit()])
    month_cal = build_ym_calendar_map(pd.to_numeric(trade_dates, errors="coerce").dropna().astype(int))

    # 根据因子的截面月份（year_month）获取该月及其后续的交易日历
    order = order.merge(month_cal, left_on="year_month", right_on="ym", how="left")

    s1_buy_dates = order["next_ym_m_start_int"].dropna().astype(int).unique().tolist()
    s1_sell_dates = order["next_next_ym_m_start_int"].dropna().astype(int).unique().tolist()
    s2_buy_dates = order["m_end_int"].dropna().astype(int).unique().tolist()
    s2_sell_dates = order["next_ym_m_end_int"].dropna().astype(int).unique().tolist()

    all_dates = sorted(set(s1_buy_dates + s1_sell_dates + s2_buy_dates + s2_sell_dates))
    price_map = {}
    for d in all_dates:
        price_map[d] = load_adj_close_for_date(price_dir, d)

    def extract_prices(dates_needed, rename_col, out_col_date):
        parts = []
        for d in dates_needed:
            px = price_map[d].copy()
            if px.empty:
                continue
            px[out_col_date] = d
            px = px.rename(columns={"adj_close": rename_col})
            parts.append(px[["Wind代码", out_col_date, rename_col]])
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["Wind代码", out_col_date, rename_col])

    df_s1_buy = extract_prices(s1_buy_dates, "s1_buy_px", "next_ym_m_start_int")
    df_s1_sell = extract_prices(s1_sell_dates, "s1_sell_px", "next_next_ym_m_start_int")
    df_s2_buy = extract_prices(s2_buy_dates, "s2_buy_px", "m_end_int")
    df_s2_sell = extract_prices(s2_sell_dates, "s2_sell_px", "next_ym_m_end_int")

    out = order.merge(df_s1_buy, on=["Wind代码", "next_ym_m_start_int"], how="left")
    out = out.merge(df_s1_sell, on=["Wind代码", "next_next_ym_m_start_int"], how="left")
    out = out.merge(df_s2_buy, on=["Wind代码", "m_end_int"], how="left")
    out = out.merge(df_s2_sell, on=["Wind代码", "next_ym_m_end_int"], how="left")

    # Scheme 1: 月首买入卖出收益率
    out["monthly_return_scheme1"] = pd.NA
    valid_s1 = out["s1_buy_px"].notna() & out["s1_sell_px"].notna() & (out["s1_buy_px"] != 0)
    out.loc[valid_s1, "monthly_return_scheme1"] = out.loc[valid_s1, "s1_sell_px"] / out.loc[valid_s1, "s1_buy_px"] - 1.0

    # Scheme 2: 月末买入卖出收益率
    out["monthly_return_scheme2"] = pd.NA
    valid_s2 = out["s2_buy_px"].notna() & out["s2_sell_px"].notna() & (out["s2_buy_px"] != 0)
    out.loc[valid_s2, "monthly_return_scheme2"] = out.loc[valid_s2, "s2_sell_px"] / out.loc[valid_s2, "s2_buy_px"] - 1.0

    drop_cols = [
        "Wind代码",
        "ym",
        "m_end_int",
        "next_ym_m_start_int",
        "next_ym_m_end_int",
        "next_next_ym_m_start_int",
        "s1_buy_px",
        "s1_sell_px",
        "s2_buy_px",
        "s2_sell_px",
        "buy_date_int",
        "allow_flag",
        "allow_flag_x",
        "allow_flag_y",
        "tradable_base",
        "can_buy",
        "can_sell",
    ]
    out = out.drop(columns=[c for c in drop_cols if c in out.columns])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)

    print(f"[Done] rows: {len(out):,}")
    print(f"[Done] output: {output_path}")
    print(f"[Done] Scheme1 缺失率: {out['monthly_return_scheme1'].isna().mean():.2%}")
    print(f"[Done] Scheme2 缺失率: {out['monthly_return_scheme2'].isna().mean():.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
