"""Self-financing synthetic straddle replication; NOT an actual option backtest.

Black-76 at zero rate; sigma is past daily realized volatility, never market IV.
Terminal replication error compares a futures/cash portfolio with a payoff.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr

from src.minute_data import MINUTE_TIMES, PRICE_COLUMNS


def straddle_greeks(future, strike: float, sigma: float, tau):
    f, t = np.broadcast_arrays(np.asarray(future, dtype=float), np.asarray(tau, dtype=float))
    if (not np.isfinite(f).all() or not np.isfinite(t).all() or (f <= 0).any()
            or (t < 0).any() or not np.isfinite(strike) or strike <= 0
            or not np.isfinite(sigma) or sigma <= 0):
        raise ValueError("Finite positive future/strike/volatility and nonnegative time required")
    scale = sigma * np.sqrt(np.maximum(t, 1e-16))
    d1 = np.log(f / strike) / scale + scale / 2
    d2 = d1 - scale
    density = np.exp(-d1 ** 2 / 2) / np.sqrt(2 * np.pi)
    price = np.maximum(f * (2 * ndtr(d1) - 1) - strike * (2 * ndtr(d2) - 1), 0)
    delta = 2 * ndtr(d1) - 1
    gamma = 2 * density / (f * scale)
    vega = 2 * f * density * np.sqrt(np.maximum(t, 1e-16))
    theta = -f * density * sigma / np.sqrt(np.maximum(t, 1e-16))
    # Expiry Greeks are conventions for the ledger; no expiry rebalance uses them.
    expired = t == 0
    return {"price": np.where(expired, np.abs(f - strike), price),
            "delta": np.where(expired, np.sign(f - strike), delta),
            "gamma": np.where(expired, 0., gamma), "vega": np.where(expired, 0., vega),
            "theta": np.where(expired, 0., theta)}


def daily_sigma(daily: pd.DataFrame, span=20, minimum=20, floor=.001) -> pd.DataFrame:
    """Contract-specific risk estimates, consulted strictly BEFORE an episode date."""
    x = daily.copy().sort_values(["ts_code", "trade_date"])
    if x.duplicated(["ts_code", "trade_date"]).any():
        raise ValueError("Duplicate daily contract observations")
    valid = np.isfinite(x[PRICE_COLUMNS]).all(axis=1) & x[PRICE_COLUMNS].gt(0).all(axis=1)
    valid &= x.high.ge(x[["open", "close", "low"]].max(axis=1)) & x.low.le(x[["open", "close", "high"]].min(axis=1))
    x = x.loc[valid].copy()
    x["daily_return"] = x.groupby("ts_code").close.pct_change(fill_method=None)
    x["sigma"] = x.groupby("ts_code").daily_return.transform(
        lambda r: r.ewm(span=span, min_periods=minimum, adjust=False).std() * np.sqrt(252)).clip(lower=floor)
    return x[["ts_code", "trade_date", "sigma"]]


def sigma_before(calibration: pd.DataFrame, contract: str, date) -> float | None:
    past = calibration.loc[calibration.ts_code.eq(contract)
                           & calibration.trade_date.lt(pd.Timestamp(date)) & calibration.sigma.notna()]
    return float(past.iloc[-1].sigma) if not past.empty else None


@dataclass(frozen=True)
class HedgePolicy:
    name: str
    interval: int = 1
    delta_band: float = 0.

    def __post_init__(self):
        if self.interval < 1 or not 0 <= self.delta_band < 1:
            raise ValueError("Invalid hedge policy")


POLICIES = [HedgePolicy("every_1min", 1), HedgePolicy("every_5min", 5),
            HedgePolicy("every_15min", 15), HedgePolicy("delta_band_0.05", delta_band=.05),
            HedgePolicy("delta_band_0.10", delta_band=.10)]


def prepare_day(bars: pd.DataFrame, sigma: float) -> dict:
    x = bars.sort_values("datetime").reset_index(drop=True)
    if (x.datetime.dt.normalize().nunique() != 1 or x.source_contract.nunique() != 1
            or x.datetime.dt.strftime("%H:%M").tolist() != MINUTE_TIMES):
        raise ValueError("Replication requires one complete 255-bar, single-contract day")
    strike = float(x.open.iloc[0]); n = len(x)
    remaining = (n - np.arange(n) - 1) / (252 * n)
    greeks = straddle_greeks(x.close.to_numpy(), strike, sigma, remaining)
    opening = straddle_greeks(strike, strike, sigma, 1 / 252)
    return {"bars": x, "open": x.open.to_numpy(), "close": x.close.to_numpy(),
            "greeks": greeks, "strike": strike, "sigma": sigma,
            "premium": float(opening["price"]), "initial_delta": float(opening["delta"]),
            "payoff": float(abs(x.close.iloc[-1] - strike))}


def replicate(prepared: dict, policy: HedgePolicy, cost_bps=1., ledger=False):
    """Close Greeks -> next open adjustment. Hold over lunch, settle at day end.

    Futures are zero-value at entry in the assumed daily variation-margin model.
    Opening model premium funds cash; gains/losses and fees adjust that cash.
    This cash is a bookkeeping endowment, not observed market option premium.
    """
    if not np.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("Finite nonnegative cost required")
    op, close = prepared["open"], prepared["close"]
    delta = prepared["greeks"]["delta"]; n = len(op)
    q = 0.; pending = prepared["initial_delta"]
    gross = np.zeros(n); turnover = np.zeros(n); units = np.zeros(n); end_units = np.zeros(n)
    trades = np.zeros(n, dtype=int)
    for i in range(n):
        gross[i] = q * (op[i] - close[i - 1]) if i else 0.
        change = pending - q
        turnover[i] = abs(change) * op[i]; trades[i] = abs(change) > 1e-12
        q = pending; units[i] = q
        gross[i] += q * (close[i] - op[i])
        if i == n - 1:
            turnover[i] += abs(q) * close[i]
            trades[i] += abs(q) > 1e-12; q = 0.
        end_units[i] = q
        if policy.delta_band:
            if abs(delta[i] - q) > policy.delta_band:
                pending = float(delta[i])
            else:
                pending = q
        elif (i + 1) % policy.interval == 0:
            pending = float(delta[i])
        else:
            pending = q
    fees = turnover * cost_bps / 10000
    gain, cost = float(gross.sum()), float(fees.sum())
    error = prepared["premium"] + gain - cost - prepared["payoff"]
    result = {"policy": policy.name, "cost_bps": cost_bps, "model_sigma": prepared["sigma"],
              "strike": prepared["strike"], "model_premium": prepared["premium"], "payoff": prepared["payoff"],
              "futures_gain": gain, "turnover": float(turnover.sum()), "hedge_trades": int(trades.sum()),
              "cost": cost, "replication_cost": prepared["payoff"] - gain + cost,
              "replication_error": error, "error_bps": error / prepared["strike"] * 10000,
              "cost_notional_bps": cost / prepared["strike"] * 10000}
    if not ledger:
        return result, None
    x = prepared["bars"][["datetime", "source_contract", "open", "close"]].copy()
    x["decision_time"] = x.datetime.shift()
    # The initial hedge uses known opening price, no prior minute signal.
    x["units"] = units; x["units_close"] = end_units
    x["gross_futures_pnl"] = gross; x["turnover"] = turnover; x["cost"] = fees
    for name in ["delta", "gamma", "vega", "theta", "price"]:
        x[f"model_{name}"] = prepared["greeks"][name]
    x["replication_cash"] = prepared["premium"] + np.cumsum(gross - fees)
    x["replication_error_mark"] = x.replication_cash - x.model_price
    return result, x


def score_policies(episodes: pd.DataFrame, start="2024-01-01", end="2024-12-31"):
    train = episodes.loc[episodes.date.between(pd.Timestamp(start), pd.Timestamp(end)) & episodes.cost_bps.eq(1)]
    # Equal market weights; common dates prevent calendar composition choosing a policy.
    table = train.pivot(index="date", columns=["product", "policy"], values="error_bps").dropna()
    if len(table) < 100:
        raise ValueError("Need 100 complete common training dates for policy selection")
    records = []
    for policy in POLICIES:
        errors = table.xs(policy.name, level="policy", axis=1)
        records.append({"policy": policy.name, "common_training_days": len(table),
                        "training_rmse_bps": float(np.sqrt((errors ** 2).mean().mean()))})
    scores = pd.DataFrame(records).sort_values(["training_rmse_bps", "policy"])
    winner = str(scores.iloc[0].policy)
    scores["selected"] = scores.policy.eq(winner)
    return winner, scores
