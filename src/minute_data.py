"""Auditable 1-minute concrete-contract data for TS, TF, T and TL."""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

PRODUCTS = {"TS": "TS.CFX", "TF": "TF.CFX", "T": "T.CFX", "TL": "TL0.CFX"}
PRICE_COLUMNS = ["open", "high", "low", "close"]
BAR_COLUMNS = ["product", "source_contract", "datetime", *PRICE_COLUMNS, "volume", "open_interest", "source"]
MINUTE_TIMES = list(pd.date_range("2000-01-01 09:31", "2000-01-01 11:30", freq="min").strftime("%H:%M")) + list(
    pd.date_range("2000-01-01 13:01", "2000-01-01 15:15", freq="min").strftime("%H:%M"))


def normalize(raw: pd.DataFrame, product: str, source: str, contract: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if product not in PRODUCTS or not re.fullmatch(re.escape(product) + r"\d{4}\.CFX", contract):
        raise ValueError("Wrong product / concrete-contract code")
    if raw.empty:
        return pd.DataFrame(columns=BAR_COLUMNS), pd.DataFrame()
    mapping = {"trade_time": "datetime", "vol": "volume", "oi": "open_interest", "hold": "open_interest"}
    x = raw.rename(columns=mapping).copy()
    missing = set(["datetime", *PRICE_COLUMNS, "volume", "open_interest"]) - set(x.columns)
    if missing:
        raise ValueError(f"Missing {source} columns: {sorted(missing)}")
    if "ts_code" in x and not x.ts_code.eq(contract).all():
        raise ValueError("Provider returned a different contract")
    x["datetime"] = pd.to_datetime(x.datetime, errors="coerce")
    for column in [*PRICE_COLUMNS, "volume", "open_interest"]:
        x[column] = pd.to_numeric(x[column], errors="coerce")
    x["product"] = product; x["source_contract"] = contract; x["source"] = source
    valid = (x.datetime.notna() & np.isfinite(x[PRICE_COLUMNS]).all(axis=1)
             & x[PRICE_COLUMNS].gt(0).all(axis=1)
             & x.high.ge(x[["open", "close", "low"]].max(axis=1))
             & x.low.le(x[["open", "close", "high"]].min(axis=1))
             & np.isfinite(x[["volume", "open_interest"]]).all(axis=1)
             & x.volume.ge(0) & x.open_interest.ge(0))
    bad = x.loc[~valid, BAR_COLUMNS].copy(); bad["reason"] = "invalid_timestamp_ohlc_volume_or_oi"
    good = x.loc[valid, BAR_COLUMNS].copy()
    duplicates = good.loc[good.duplicated(["source_contract", "datetime"], keep=False)].copy()
    if not duplicates.empty:
        duplicates["reason"] = "duplicate_provider_timestamp"
        bad = pd.concat([bad, duplicates], ignore_index=True)
        good = good.loc[~good.duplicated(["source_contract", "datetime"], keep=False)]
    return good.sort_values("datetime").reset_index(drop=True), bad


def merge_sources(primary: pd.DataFrame, secondary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use Tushare only; AKShare compares exact keys and never fills missing bars."""
    keys = ["source_contract", "datetime"]
    overlap = primary.merge(secondary, on=keys, suffixes=("_ts", "_ak"))
    if not overlap.empty:
        overlap["max_price_difference"] = np.max(np.abs(np.column_stack([
            overlap[c + "_ts"] - overlap[c + "_ak"] for c in PRICE_COLUMNS])), axis=1)
    return primary.sort_values("datetime").reset_index(drop=True).copy(), overlap


def lagged_mapping(mapping: pd.DataFrame, calendar: pd.DataFrame, product: str) -> pd.DataFrame:
    """Yesterday's declared dominant contract applies to the next open date."""
    m = mapping[["trade_date", "mapping_ts_code"]].copy()
    if not m.mapping_ts_code.str.fullmatch(re.escape(product) + r"\d{4}\.CFX").all():
        raise ValueError(f"Continuous alias mapped to another product: {product}")
    m["trade_date"] = pd.to_datetime(m.trade_date.astype(str), format="%Y%m%d")
    if m.trade_date.duplicated().any():
        raise ValueError("Duplicate mapping dates")
    dates = pd.to_datetime(calendar.loc[calendar.is_open.eq(1), "cal_date"].astype(str), format="%Y%m%d").sort_values()
    timeline = pd.DataFrame({"trade_date": dates}).merge(m, on="trade_date", how="left")
    timeline["source_contract"] = timeline.mapping_ts_code.shift()
    # No forward fill of absent mapping, and no backward fill from the future.
    return timeline.dropna(subset="source_contract")[["trade_date", "source_contract"]].reset_index(drop=True)


def research_series(bars: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    if not bars.empty and not bars.source.eq("tushare").all():
        raise ValueError("Research bars must come exclusively from Tushare")
    x = bars.copy(); x["trade_date"] = x.datetime.dt.normalize()
    x = x.merge(mapping, on=["trade_date", "source_contract"], how="inner")
    x = x.loc[x.datetime.dt.strftime("%H:%M").isin(MINUTE_TIMES)].sort_values("datetime").reset_index(drop=True)
    # Raw 09:30 auction snapshots remain in provider files, outside the 255-bar grid.
    x["roll_flag"] = x.source_contract.ne(x.source_contract.shift())
    if not x.empty:
        x.loc[0, "roll_flag"] = False
    return x


def session_quality(bars: pd.DataFrame, expected_dates: pd.DatetimeIndex) -> pd.DataFrame:
    records = []
    for day in expected_dates:
        part = bars.loc[bars.datetime.dt.normalize().eq(day)]
        observed = part.datetime.dt.strftime("%H:%M").tolist()
        missing = sorted(set(MINUTE_TIMES) - set(observed))
        records.append({"date": day, "rows": len(part), "missing_minutes": len(missing),
                        "missing_times": ";".join(missing),
                        "single_contract": part.source_contract.nunique() == 1,
                        "complete": observed == MINUTE_TIMES and part.source_contract.nunique() == 1})
    return pd.DataFrame(records)
