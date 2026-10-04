import numpy as np
import pandas as pd
import pytest

from src.data_loader import DataLoader
from src.validated_backtest import EXPECTED_TIMES, execute, make_features, metrics, quality_gate, select_on_training


def bars():
    times = pd.to_datetime(["2024-01-02 " + t for t in EXPECTED_TIMES])
    return pd.DataFrame({"datetime": times, "open": 100., "high": 101., "low": 99., "close": 100.,
                         "raw_signal": 1, "vol_speed": 0., "speed_q_risk": 1., "vol_level_smooth": 2., "q50": 1., "momentum_signal": 1})


def test_next_open_not_signal_close_and_no_overnight_profit():
    data = bars()
    data.loc[1, ["open", "close"]] = [110., 110.]
    data.loc[2:, ["open", "close"]] = 110.
    ledger = execute(data, cost_bps=0)
    assert ledger.gross_pnl.sum() == pytest.approx(0.)
    assert ledger.units.iloc[0] == 0
    assert ledger.units.iloc[1] == pytest.approx(1 / 110)
    assert ledger.decision_time.iloc[1] == data.datetime.iloc[0]
    assert ledger.units.iloc[24] == 0  # no stale morning order across lunch


def test_costs_include_entry_exit_and_repeated_signal_keeps_entry_units():
    data = bars()
    data.loc[2:, ["open", "close"]] = 101.
    zero = execute(data, cost_bps=0, max_losses=999)
    paid = execute(data, cost_bps=2, max_losses=999)
    assert paid.units.iloc[2] == paid.units.iloc[1]
    np.testing.assert_allclose(paid.net_pnl, zero.gross_pnl - paid.turnover * .0002)
    assert paid.turnover.sum() == pytest.approx(4.01)
    assert paid.gross_pnl.sum() == pytest.approx(.01)


def test_bad_day_quarantined_instead_of_price_repair():
    data = bars()
    data.loc[2, "close"] = 102.
    clean, rejected = quality_gate(data)
    assert clean.empty
    assert rejected.iloc[0].invalid_ohlc_rows == 1
    assert "invalid_ohlc" in rejected.iloc[0].reasons


def test_duplicates_are_rejected_and_unexpected_gap_cannot_erase_inventory():
    data = bars()
    clean, rejected = quality_gate(pd.concat([data, data.iloc[[2]]]))
    assert clean.empty
    assert "duplicate_timestamp" in rejected.iloc[0].reasons
    with pytest.raises(ValueError, match="unanticipated data gap"):
        execute(data.drop(index=3), cost_bps=0)


def test_audit_loader_does_not_silently_drop_source_errors(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_text("time,open,high,low,close\n2024-01-02 09:35,100,101,99,100\n2024-01-02 09:35,100,101,99,100\nnot-a-date,100,101,99,100\n", encoding="utf-8")
    raw = DataLoader(str(source)).load_data(preserve_quality_issues=True)
    assert len(raw) == 3
    assert raw.datetime.isna().sum() == 1
    with pytest.raises(ValueError, match="Missing timestamps"):
        quality_gate(raw)


def test_first_day_loss_counts_in_drawdown_and_holdout_cannot_select():
    dates = pd.date_range("2024-01-01", periods=150, freq="B")
    matrix = pd.DataFrame({"a": np.tile([.002, -.001], 75), "b": np.tile([.001, -.001], 75)}, index=dates)
    end = str(dates[110].date())
    before = select_on_training(matrix, end)
    matrix.loc[matrix.index > end, "b"] = 100
    assert select_on_training(matrix, end) == before == "a"
    assert metrics(pd.Series([-.1, 0], index=dates[:2]))["max_drawdown"] == pytest.approx(.1)


def test_reversal_realizes_loss_before_allowing_new_entry():
    data = bars()
    data.loc[2:, ["open", "close"]] = 99.
    data.loc[2:, "raw_signal"] = -1
    ledger = execute(data, cost_bps=0, max_losses=1, cooldown_bars=3)
    assert ledger.units.iloc[2] == .01  # repeated prior long signal does not reset entry
    assert ledger.units.iloc[3] == 0  # close losing long, suppress new short during cooldown
    assert ledger.units.iloc[4] == 0
    assert ledger.units.iloc[5] == 0
    assert ledger.units.iloc[6] < 0


def test_future_ohlc_cannot_change_prior_indicators_or_signals():
    frames = []
    for day in pd.date_range("2024-01-02", periods=6, freq="B"):
        frame = bars()
        frame["datetime"] = pd.to_datetime([str(day.date()) + " " + t for t in EXPECTED_TIMES])
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    params = {"window_days": 1, "vol_smooth_period": 3}
    original = make_features(data, params)
    data.loc[200:, ["open", "high", "low", "close"]] *= 2
    changed = make_features(data, params)
    cols = ["vol_level", "q50", "speed_q_risk", "raw_signal"]
    pd.testing.assert_frame_equal(original.loc[:199, cols], changed.loc[:199, cols])
