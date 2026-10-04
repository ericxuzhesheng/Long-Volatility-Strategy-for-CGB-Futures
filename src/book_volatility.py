"""Intraday adaptation of Carver's breakout, risk sizing and adjustment rules.

Mathematics are independently implemented; no author source/spreadsheet is copied.
See docs/book_strategy.md for primary sources and departures from the daily rule.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.validated_backtest import EXPECTED_TIMES, metrics


@dataclass(frozen=True)
class BookConfig:
    horizons: tuple[int, ...] = (20, 40, 80)
    buffer: float = .10
    target_vol: float = .01
    vol_floor: float = .005
    max_notional: float = 1.0
    vol_span_days: int = 20
    vol_warmup_days: int = 5

    def __post_init__(self):
        if (not self.horizons or any(h < 4 for h in self.horizons)
                or not 0 <= self.buffer <= 1
                or not all(np.isfinite(v) and v > 0 for v in
                           [self.target_vol, self.vol_floor, self.max_notional])
                or not 1 <= self.vol_warmup_days <= self.vol_span_days):
            raise ValueError("Invalid book strategy configuration")

    @property
    def name(self) -> str:
        return "h" + "_".join(map(str, self.horizons)) + f"_buffer{self.buffer:.2f}"


def features(data: pd.DataFrame, config: BookConfig) -> pd.DataFrame:
    """Close-time features; known session gaps are omitted from the price index.

    A full channel window and five accepted sessions of risk warmup are required.
    Current-bar values are valid only after that bar closes, never at its open.
    """
    x = data[["datetime", "open", "close"]].copy().reset_index(drop=True)
    if (x.empty or x.datetime.isna().any() or x.datetime.duplicated().any()
            or not x.datetime.is_monotonic_increasing
            or not np.isfinite(x[["open", "close"]]).all().all()
            or (x[["open", "close"]] <= 0).any().any()):
        raise ValueError("Features require finite positive prices and ordered timestamps")
    contiguous = x.datetime.diff().eq(pd.Timedelta(minutes=5))
    reference = x.close.shift().where(contiguous, x.open)
    x["intraday_return"] = x.close / reference - 1
    x["signal_price"] = 100 * np.exp(np.log1p(x.intraday_return).cumsum())
    rule_names = []
    for horizon in config.horizons:
        high = x.signal_price.rolling(horizon, min_periods=horizon).max()
        low = x.signal_price.rolling(horizon, min_periods=horizon).min()
        width = high - low
        raw = 40 * (x.signal_price - (high + low) / 2) / width.replace(0, np.nan)
        raw = raw.mask(width.eq(0), 0.)
        smooth = max(horizon // 4, 1)
        name = f"forecast_{horizon}"
        x[name] = raw.ewm(span=smooth, min_periods=int(np.ceil(smooth / 2)), adjust=True).mean().clip(-20, 20)
        rule_names.append(name)
    x["forecast"] = x[rule_names].mean(axis=1, skipna=False).clip(-20, 20)
    bars_per_day = len(EXPECTED_TIMES)
    x["annualized_vol"] = x.intraday_return.ewm(
        span=config.vol_span_days * bars_per_day, adjust=False,
        min_periods=config.vol_warmup_days * bars_per_day).std() * np.sqrt(252 * bars_per_day)
    risk_unit = config.target_vol / x.annualized_vol.clip(lower=config.vol_floor)
    # The leverage cap also limits the buffer reference, an explicit adaptation.
    x["average_notional"] = risk_unit.clip(upper=config.max_notional)
    x["target_notional"] = (risk_unit * x.forecast / 10).clip(-config.max_notional, config.max_notional)
    x["target_notional"] = x.target_notional.where(x.forecast.notna() & x.annualized_vol.notna())
    return x


def execute_book(x: pd.DataFrame, config: BookConfig, cost_bps: float = 1.) -> pd.DataFrame:
    """Prior close decides quantity; next open fills, known session close flattens.

    Quantities represent price units per ONE FIXED initial-capital unit. The
    buffer triggers a trade back to the ideal position, as in the book worksheet.
    An open-price notional cap overrides the buffer. Costs never alter signals.
    """
    if not np.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("Costs must be finite and nonnegative")
    if x.empty or not x.datetime.is_monotonic_increasing or x.datetime.duplicated().any():
        raise ValueError("Execution requires nonempty unique increasing timestamps")
    rows = x.reset_index(drop=True).to_dict("records")
    ledger = []; units = 0.
    for i, row in enumerate(rows):
        previous = rows[i - 1] if i else None
        continuous = previous is not None and row["datetime"] - previous["datetime"] == pd.Timedelta(minutes=5)
        if units and not continuous:
            raise ValueError("Open inventory encountered an unanticipated data gap")
        gross = units * (row["open"] - previous["close"]) if units else 0.
        target = 0.; tolerance = 0.
        ready = previous is not None and np.isfinite(previous["target_notional"])
        if ready:
            target = previous["target_notional"] / previous["close"]
            tolerance = config.buffer * previous["average_notional"] / previous["close"]
        desired = target if abs(target - units) > tolerance else units
        # Hard cap is applied at the observed execution open, including gaps.
        desired = np.clip(desired, -config.max_notional / row["open"], config.max_notional / row["open"])
        turnover = abs(desired - units) * row["open"]
        units = float(desired)
        gross += units * (row["close"] - row["open"])
        opened_units = units
        if row["datetime"].strftime("%H:%M") in {"11:30", "15:15"}:
            turnover += abs(units) * row["close"]
            units = 0.
        cost = turnover * cost_bps / 10000
        ledger.append({"datetime": row["datetime"], "decision_time": previous["datetime"] if ready else pd.NaT,
                       "open": row["open"], "close": row["close"], "units": opened_units,
                       "units_close": units, "gross_pnl": gross, "turnover": turnover,
                       "cost": cost, "net_pnl": gross - cost})
    if units:
        raise ValueError("Sample must end at a known flat session endpoint")
    return pd.DataFrame(ledger)


def select_candidate(daily: dict[str, dict[str, pd.DataFrame]], train_start: str,
                     train_end: str, near_best: float = .10) -> tuple[str, pd.DataFrame]:
    """Equal-capital common-date pool; cheapest candidate near best TRAIN Sharpe.

    A retrospective temporal split, not a pristine holdout. No holdout datum
    enters scores, eligibility, tie breaks or turnover. No return guarantee.
    """
    scores = []
    for name, contracts in daily.items():
        train = {c: d.loc[train_start:train_end] for c, d in contracts.items()}
        matrix = pd.concat({c: d.net_pnl for c, d in train.items()}, axis=1).dropna()
        if len(matrix) < 100:
            raise ValueError("Selection requires 100 complete common training dates")
        pooled = matrix.mean(axis=1)
        turnover = pd.concat({c: d.turnover for c, d in train.items()}, axis=1).loc[matrix.index].mean(axis=1)
        scores.append({"candidate": name, "training_days": len(matrix),
                       "training_sharpe": metrics(pooled)["sharpe_ratio"],
                       "training_turnover": float(turnover.sum())})
    table = pd.DataFrame(scores)
    table["eligible"] = table.training_sharpe >= table.training_sharpe.max() - near_best
    eligible = table.loc[table.eligible].sort_values(["training_turnover", "candidate"])
    winner = str(eligible.iloc[0].candidate)
    table["selected"] = table.candidate.eq(winner)
    return winner, table
