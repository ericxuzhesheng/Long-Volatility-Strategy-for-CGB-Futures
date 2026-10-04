from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.book_volatility import BookConfig, execute_book, features, select_candidate
from src.validated_backtest import EXPECTED_TIMES, daily_pnl


def market(days=12, direction=1):
    times = pd.to_datetime([f"{day.date()} {t}" for day in pd.date_range("2024-01-02", periods=days, freq="B") for t in EXPECTED_TIMES])
    close = 100 + direction * np.arange(len(times)) * .01
    return pd.DataFrame({"datetime": times, "open": close - direction * .005, "close": close})


def orders(target=0.5):
    x = market(days=1)
    x[["open", "close"]] = 100.
    x["target_notional"] = target
    x["average_notional"] = 1.
    return x


def test_price_direction_sets_sign_and_no_trade_during_risk_warmup():
    up = features(market(), BookConfig())
    down = features(market(direction=-1), BookConfig())
    assert up.target_notional.iloc[:254].isna().all()
    assert up.forecast.iloc[-1] > 0 and down.forecast.iloc[-1] < 0
    assert up.target_notional.iloc[-1] > 0 and down.target_notional.iloc[-1] < 0
    assert up.forecast.abs().max() <= 20
    flat = market(); flat[["open", "close"]] = 100.
    assert features(flat, BookConfig()).target_notional.dropna().eq(0).all()


def test_future_changes_cannot_change_any_prior_feature_or_fill():
    data = market()
    original = features(data, BookConfig())
    data.loc[400:, "close"] += np.arange(len(data) - 400) * .04
    changed = features(data, BookConfig())
    pd.testing.assert_frame_equal(original.iloc[:400], changed.iloc[:400])
    a = execute_book(original, BookConfig())
    b = execute_book(changed, BookConfig())
    pd.testing.assert_frame_equal(a.iloc[:400], b.iloc[:400])


def test_known_session_gap_does_not_create_forecast_or_volatility():
    original = market()
    changed = original.copy()
    changed.loc[51:, ["open", "close"]] *= 2
    a = features(original, BookConfig())
    b = features(changed, BookConfig())
    np.testing.assert_allclose(a.signal_price, b.signal_price)
    np.testing.assert_allclose(a.annualized_vol, b.annualized_vol, equal_nan=True)


def test_inverse_volatility_controls_size_without_flipping_direction():
    calm = market(); noisy = calm.copy()
    noisy["close"] += np.tile([-.04, .04], len(noisy) // 2)
    a = features(calm, BookConfig(target_vol=.0001, vol_floor=.00001))
    b = features(noisy, BookConfig(target_vol=.0001, vol_floor=.00001))
    assert b.annualized_vol.iloc[-1] > a.annualized_vol.iloc[-1]
    assert a.forecast.iloc[-1] > 0 and b.forecast.iloc[-1] > 0
    assert b.average_notional.iloc[-1] < a.average_notional.iloc[-1]
    assert abs(b.target_notional.iloc[-1]) < abs(a.target_notional.iloc[-1])


def test_next_open_excludes_unheld_gap_and_session_inventory_is_zero():
    x = orders()
    x.loc[1:, ["open", "close"]] = 110.
    ledger = execute_book(x, BookConfig(buffer=0), cost_bps=0)
    assert ledger.units.iloc[0] == 0
    assert ledger.units.iloc[1] == pytest.approx(.005)
    assert ledger.gross_pnl.sum() == 0
    assert ledger.decision_time.iloc[1] == x.datetime.iloc[0]
    endings = x.datetime.dt.strftime("%H:%M").isin(["11:30", "15:15"])
    assert ledger.units_close.loc[endings].eq(0).all()


def test_reversal_charges_both_sides_and_costs_do_not_change_execution_path():
    x = orders(.5); x.loc[2:, "target_notional"] = -.5
    zero = execute_book(x, BookConfig(), cost_bps=0)
    paid = execute_book(x, BookConfig(), cost_bps=3)
    assert paid.units.iloc[2] > 0 and paid.units.iloc[3] < 0
    assert paid.turnover.iloc[3] == pytest.approx(1.)
    np.testing.assert_allclose(paid.units, zero.units)
    np.testing.assert_allclose(paid.gross_pnl, zero.gross_pnl)
    np.testing.assert_allclose(paid.net_pnl, zero.gross_pnl - paid.turnover * .0003)
    d = daily_pnl(paid)
    assert d.cost.sum() == pytest.approx(paid.cost.sum())


def test_buffer_preserves_small_deviation_and_trades_to_ideal_when_exceeded():
    x = orders(.5)
    x.loc[2, "target_notional"] = .55
    x.loc[3, "target_notional"] = .50
    x.loc[4, "target_notional"] = .70
    buffered = execute_book(x, BookConfig(buffer=.1), cost_bps=0)
    unbuffered = execute_book(x, BookConfig(buffer=0), cost_bps=0)
    assert buffered.units.iloc[3] == pytest.approx(.005)
    assert buffered.units.iloc[5] == pytest.approx(.007)
    assert buffered.turnover.sum() < unbuffered.turnover.sum()


def test_fill_cap_overrides_buffer_and_unknown_gap_fails_closed():
    x = orders(1.)
    x.loc[2:, ["open", "close"]] = 200.
    ledger = execute_book(x, BookConfig(buffer=.2), cost_bps=0)
    assert (ledger.units.abs() * ledger.open <= 1 + 1e-12).all()
    with pytest.raises(ValueError, match="unanticipated data gap"):
        execute_book(orders().drop(index=3), BookConfig())


def test_training_selection_ignores_holdout_and_prefers_cheaper_near_tie():
    dates = pd.date_range("2024-04-01", periods=250, freq="B")
    pnl = np.tile([.002, -.001], 125)
    expensive = pd.DataFrame({"net_pnl": pnl, "turnover": 2.}, index=dates)
    cheap = pd.DataFrame({"net_pnl": pnl, "turnover": 1.}, index=dates)
    candidates = {"a_expensive": {"T": expensive}, "b_cheap": {"T": cheap}}
    winner, table = select_candidate(candidates, "2024-04-01", "2024-12-31")
    expensive.loc["2025-01-01":, "net_pnl"] = 100
    expensive.loc["2025-01-01":, "turnover"] = 0
    after, _ = select_candidate(candidates, "2024-04-01", "2024-12-31")
    assert after == winner == "b_cheap"
    assert table.selected.sum() == 1


def test_invalid_config_and_missing_warmup_cannot_be_silently_accepted():
    with pytest.raises(ValueError, match="configuration"):
        replace(BookConfig(), vol_floor=0)
    x = features(market(days=2), BookConfig())
    assert x.target_notional.isna().all()
    assert execute_book(x, BookConfig()).turnover.sum() == 0
