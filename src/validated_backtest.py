"""Frozen-data research audit: causal intraday execution and explicit data rejection.

Amounts are per one unit of initial research capital, not exchange margin returns.
Continuous-series data cannot establish historical contract execution or roll costs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signal_generator import SignalGenerator


EXPECTED_TIMES = list(pd.date_range("2000-01-01 09:35", "2000-01-01 11:30", freq="5min").strftime("%H:%M")) + list(
    pd.date_range("2000-01-01 13:05", "2000-01-01 15:15", freq="5min").strftime("%H:%M")
)


def quality_gate(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quarantine whole dates; never repair impossible prices or invent missing bars."""
    data = raw.copy()
    data["datetime"] = pd.to_datetime(data["datetime"], errors="raise")
    if data.datetime.isna().any():
        raise ValueError("Missing timestamps must be resolved in the source")
    data = data.sort_values("datetime").reset_index(drop=True)
    prices = data[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
    data[prices.columns] = prices
    invalid = (~np.isfinite(prices).all(axis=1) | prices.le(0).any(axis=1)
               | data.high.lt(prices[["open", "close", "low"]].max(axis=1))
               | data.low.gt(prices[["open", "close", "high"]].min(axis=1)))
    data["date"] = data.datetime.dt.normalize()
    rejected = []
    for day, part in data.groupby("date", sort=True):
        reasons = []
        if day.dayofweek >= 5:
            reasons.append("weekend")
        if invalid.loc[part.index].any():
            reasons.append("invalid_ohlc")
        if part.datetime.duplicated().any():
            reasons.append("duplicate_timestamp")
        if part.datetime.dt.strftime("%H:%M").tolist() != EXPECTED_TIMES:
            reasons.append("incomplete_or_unexpected_session")
        if reasons:
            rejected.append({"date": day, "rows": len(part), "invalid_ohlc_rows": int(invalid.loc[part.index].sum()), "reasons": ";".join(reasons)})
    rejected = pd.DataFrame(rejected, columns=["date", "rows", "invalid_ohlc_rows", "reasons"])
    clean = data[~data.date.isin(rejected.date)].drop(columns="date").reset_index(drop=True)
    return clean, rejected


def make_features(data: pd.DataFrame, params: dict) -> pd.DataFrame:
    """ATR omits discontinuous session gaps; thresholds use only prior bars."""
    df = data.copy()
    previous = df.close.shift()
    contiguous = df.datetime.diff().eq(pd.Timedelta(minutes=5))
    previous = previous.where(contiguous, df.open)
    true_range = pd.concat([df.high - df.low, (df.high - previous).abs(), (df.low - previous).abs()], axis=1).max(axis=1)
    # Wilder seed is the arithmetic mean of the first 14 observations.
    seed = true_range.copy()
    seed.iloc[:13] = np.nan
    if len(seed) >= 14:
        seed.iloc[13] = true_range.iloc[:14].mean()
    atr = seed.ewm(alpha=1 / 14, adjust=False, min_periods=1).mean()
    df["vol_level"] = 100 * atr / df.close
    df["vol_level_smooth"] = df.vol_level.rolling(params["vol_smooth_period"]).mean()
    df["vol_trend"] = df.vol_level_smooth.diff()
    df["vol_speed"] = df.vol_trend.diff()
    window = params["window_days"] * len(EXPECTED_TIMES)
    vr = df.vol_level_smooth.shift().rolling(window, min_periods=window)
    sr = df.vol_speed.shift().rolling(window, min_periods=window)
    for name, key, default in [("q_low_risk", "q_low_risk", .3), ("q_neutral_high", "q_neutral_high", .8), ("q_sig_vol_high", "sig_vol_high", .9), ("q50", "q50", .5)]:
        df[name] = vr.quantile(params.get(key, default))
    for name, key, default in [("speed_q_low", "sig_speed_low", .4), ("speed_q_high", "sig_speed_high", .9), ("speed_q_risk", "risk_speed_cap", .9)]:
        df[name] = sr.quantile(params.get(key, default))
    df = SignalGenerator.generate_signals(df, params)
    sessions = (~contiguous).cumsum()
    df["momentum_signal"] = np.sign(df.close - df.close.groupby(sessions).shift(20)).fillna(0)
    return df


def execute(df: pd.DataFrame, cost_bps: float = 1.0, strategy: str = "volatility", max_losses: int = 3, cooldown_bars: int = 108) -> pd.DataFrame:
    """Signal at bar close -> next contiguous bar open, flat at known session ends.

    Position size is fixed on entry (one initial-capital unit / entry price).
    Stops and loss counters include fills, costs, and reversal outcomes. Repeated
    same-direction signals do not reset the entry or the loss counter.
    """
    if cost_bps < 0 or strategy not in {"volatility", "momentum", "long_only"}:
        raise ValueError("Invalid execution settings")
    if not df.datetime.is_monotonic_increasing or df.datetime.duplicated().any():
        raise ValueError("Execution requires unique increasing timestamps")
    x = df.reset_index(drop=True)
    n = len(x)
    gross = np.zeros(n); costs = np.zeros(n); turnover = np.zeros(n)
    units_path = np.zeros(n); trade_pnl_path = np.zeros(n)
    decisions = [pd.NaT] * n
    units = 0.0; target = 0; losses = 0; cooldown = 0; trade_pnl = 0.0
    completed = 0
    records = x.to_dict("records")
    for i, row in enumerate(records):
        dt = row["datetime"]
        continuous = i > 0 and dt - records[i - 1]["datetime"] == pd.Timedelta(minutes=5)
        if not continuous:
            if units:
                raise ValueError("Open inventory encountered an unanticipated data gap")
            target = 0
        if units:
            change = units * (row["open"] - records[i - 1]["close"])
            gross[i] += change; trade_pnl += change
        if continuous:
            decisions[i] = records[i - 1]["datetime"]
        if target != np.sign(units):
            if units:
                turn = abs(units) * row["open"]
                fee = turn * cost_bps / 10000
                turnover[i] += turn; costs[i] += fee; trade_pnl -= fee
                losses = losses + 1 if trade_pnl < 0 else 0
                completed += 1
                units = 0.0; trade_pnl = 0.0
                if losses >= max_losses:
                    cooldown = cooldown_bars; losses = 0
            if target and cooldown == 0:
                units = target / row["open"]
                turnover[i] += 1.0; costs[i] += cost_bps / 10000
                trade_pnl = -cost_bps / 10000
        units_path[i] = units
        change = units * (row["close"] - row["open"])
        gross[i] += change; trade_pnl += change
        # Known exchange session endpoints, never inferred from the next row.
        if dt.strftime("%H:%M") in {"11:30", "15:15"} and units:
            turn = abs(units) * row["close"]
            fee = turn * cost_bps / 10000
            turnover[i] += turn; costs[i] += fee; trade_pnl -= fee
            losses = losses + 1 if trade_pnl < 0 else 0
            completed += 1
            units = 0.0; trade_pnl = 0.0
            if losses >= max_losses:
                cooldown = cooldown_bars; losses = 0
        if cooldown:
            cooldown -= 1
        target = int(np.sign(units))
        ready = np.isfinite(row["speed_q_risk"]) and np.isfinite(row["q50"])
        if strategy == "volatility":
            stop = ((units > 0 and row["vol_speed"] > row["speed_q_risk"])
                    or (units < 0 and row["vol_level_smooth"] < row["q50"]))
            if stop:
                target = 0
            elif row["raw_signal"] and ready and cooldown == 0:
                target = int(row["raw_signal"])
        elif ready and cooldown == 0:
            target = 1 if strategy == "long_only" else int(row["momentum_signal"])
        trade_pnl_path[i] = trade_pnl
    if units:
        raise ValueError("Sample must end at a known flat session endpoint")
    result = x[["datetime", "open", "close"]].copy()
    result["decision_time"] = decisions
    result["units"] = units_path
    result["gross_pnl"] = gross
    result["turnover"] = turnover
    result["cost"] = costs
    result["net_pnl"] = gross - costs
    result["trade_pnl_open"] = trade_pnl_path
    result.attrs["completed_trades"] = completed
    return result


def daily_pnl(ledger: pd.DataFrame) -> pd.DataFrame:
    return ledger.groupby(ledger.datetime.dt.normalize())[["gross_pnl", "turnover", "cost", "net_pnl"]].sum()


def metrics(pnl: pd.Series) -> dict:
    pnl = pnl.astype(float)
    if pnl.empty:
        raise ValueError("Empty evaluation interval")
    equity = 1 + pnl.cumsum()
    if (equity <= 0).any():
        raise ValueError("Insolvent research capital")
    returns = pnl / equity.shift(fill_value=1.0)
    duration = max((pnl.index[-1] - pnl.index[0]).days + 1, 1) / 365.25
    dd = equity / equity.cummax().clip(lower=1.0) - 1
    vol = returns.std(ddof=1)
    return {"days": len(pnl), "total_return": float(equity.iloc[-1] - 1),
            "annualized_return": float(equity.iloc[-1] ** (1 / duration) - 1),
            "annualized_volatility": float(vol * np.sqrt(252)),
            "sharpe_ratio": float(returns.mean() / vol * np.sqrt(252)) if vol > 0 else 0.0,
            "max_drawdown": float(-dd.min()), "gross_initial_capital": 1.0}


def select_on_training(matrix: pd.DataFrame, train_end: str) -> str:
    train = matrix.loc[:train_end]
    if len(train) < 100 or train.isna().any().any():
        raise ValueError("Training matrix needs at least 100 complete common dates")
    # Stable deterministic tie break; holdout rows cannot influence selection.
    scores = train.mean().div(train.std(ddof=1).replace(0, np.nan))
    return str(scores.sort_index().idxmax())
