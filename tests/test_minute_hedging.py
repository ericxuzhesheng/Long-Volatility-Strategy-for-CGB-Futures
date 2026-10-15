import numpy as np
import pandas as pd
import pytest

from scripts.update_minute_data import read_token
from src.dynamic_hedging import POLICIES, daily_sigma, prepare_day, replicate, score_policies, sigma_before, straddle_greeks
from src.minute_data import MINUTE_TIMES, lagged_mapping, merge_sources, normalize, research_series


def day():
    t = pd.to_datetime(["2024-01-02 " + minute for minute in MINUTE_TIMES])
    p = 100 + np.sin(np.arange(len(t)) / 20) * .05
    return pd.DataFrame({"datetime": t, "source_contract": "T2403.CFX", "open": np.r_[100., p[:-1]],
                         "close": p, "high": np.maximum(np.r_[100., p[:-1]], p),
                         "low": np.minimum(np.r_[100., p[:-1]], p), "volume": 10., "hold": 100.})


def test_greeks_match_independent_finite_differences():
    f, k, v, t = 102., 100., .2, .5
    g = straddle_greeks(f, k, v, t); h = .001
    up, down = straddle_greeks(f + h, k, v, t)["price"], straddle_greeks(f - h, k, v, t)["price"]
    assert g["delta"] == pytest.approx((up - down) / (2 * h), rel=1e-6)
    assert g["gamma"] == pytest.approx((up + down - 2 * g["price"]) / h ** 2, rel=1e-5)
    bump = 1e-5
    assert g["vega"] == pytest.approx((straddle_greeks(f, k, v + bump, t)["price"] - straddle_greeks(f, k, v - bump, t)["price"]) / (2 * bump), rel=1e-6)
    assert g["theta"] == pytest.approx(-(straddle_greeks(f, k, v, t + bump)["price"] - straddle_greeks(f, k, v, t - bump)["price"]) / (2 * bump), rel=1e-6)


def test_terminal_payoff_and_invalid_model_inputs():
    g = straddle_greeks([90, 100, 110], 100, .01, 0)
    np.testing.assert_allclose(g["price"], [10, 0, 10])
    np.testing.assert_allclose(g["delta"], [-1, 0, 1])
    with pytest.raises(ValueError):
        straddle_greeks(100, 100, 0, 1)


def test_trade_uses_prior_close_delta_instead_of_future_open_or_close():
    x = day(); x[["open", "close"]] = 100.
    x.loc[1:, ["open", "close"]] = 110.
    prepared = prepare_day(x, .01)
    _, ledger = replicate(prepared, POLICIES[0], ledger=True)
    assert ledger.units.iloc[1] < .01
    assert ledger.units.iloc[2] > .99
    assert ledger.decision_time.iloc[1] == ledger.datetime.iloc[0]
    x.loc[100:, ["open", "close"]] = 120.
    _, changed = replicate(prepare_day(x, .01), POLICIES[0], ledger=True)
    pd.testing.assert_frame_equal(ledger.iloc[:100], changed.iloc[:100])


def test_self_financing_costs_and_final_liquidation():
    p = prepare_day(day(), .01)
    zero, a = replicate(p, POLICIES[0], 0, ledger=True)
    paid, b = replicate(p, POLICIES[0], 3, ledger=True)
    np.testing.assert_allclose(a.units, b.units)
    np.testing.assert_allclose(b.cost, b.turnover * .0003)
    assert paid["replication_error"] == pytest.approx(zero["replication_error"] - paid["cost"])
    assert b.units_close.iloc[-1] == 0
    assert paid["replication_cost"] + paid["replication_error"] == pytest.approx(p["premium"])
    assert b.replication_cash.iloc[-1] - p["payoff"] == pytest.approx(paid["replication_error"])


def test_sparse_minutes_and_cross_contract_day_are_rejected():
    with pytest.raises(ValueError, match="complete"):
        prepare_day(day().drop(index=20), .01)
    x = day(); x.loc[20:, "source_contract"] = "T2406.CFX"
    with pytest.raises(ValueError, match="single-contract"):
        prepare_day(x, .01)


def test_daily_risk_is_strictly_prior_and_never_uses_future_quotes():
    dates = pd.date_range("2024-01-01", periods=50, freq="B")
    p = 100 + np.sin(np.arange(50))
    raw = pd.DataFrame({"ts_code": "T2403.CFX", "trade_date": dates, "open": p, "close": p, "high": p, "low": p})
    a = daily_sigma(raw)
    assert sigma_before(a, "T2403.CFX", dates[10]) is None
    before = sigma_before(a, "T2403.CFX", dates[35])
    raw.loc[35:, ["open", "close", "high", "low"]] *= 2
    b = daily_sigma(raw)
    assert sigma_before(b, "T2403.CFX", dates[35]) == before
    assert before == a.loc[a.trade_date.eq(dates[34]), "sigma"].iloc[0]


def test_mapping_is_lagged_and_missing_metadata_is_not_backfilled():
    calendar = pd.DataFrame({"cal_date": ["20240102", "20240103", "20240104"], "is_open": 1})
    mapping = pd.DataFrame({"trade_date": ["20240102", "20240103", "20240104"], "mapping_ts_code": ["T2403.CFX", "T2406.CFX", "T2409.CFX"]})
    active = lagged_mapping(mapping, calendar, "T")
    assert active.source_contract.tolist() == ["T2403.CFX", "T2406.CFX"]
    mapping.loc[2, "mapping_ts_code"] = "T2412.CFX"
    pd.testing.assert_frame_equal(active, lagged_mapping(mapping, calendar, "T"))
    assert len(lagged_mapping(mapping.drop(index=1), calendar, "T")) == 1


def test_source_priority_quality_quarantine_and_auction_handling():
    raw = day().rename(columns={"datetime": "trade_time", "volume": "vol", "hold": "oi"})
    raw["ts_code"] = "T2403.CFX"
    primary, bad = normalize(raw, "T", "tushare", "T2403.CFX")
    assert bad.empty
    secondary = primary.assign(source="akshare", close=primary.close + .001)
    merged, check = merge_sources(primary, secondary)
    np.testing.assert_allclose(merged.close, primary.close)
    assert check.max_price_difference.max() == pytest.approx(.001)
    # Public-only bars must not silently become research inputs.
    public_only = secondary.iloc[[0]].copy()
    public_only["datetime"] = pd.Timestamp("2024-01-02 15:16")
    merged, _ = merge_sources(primary, pd.concat([secondary, public_only]))
    pd.testing.assert_frame_equal(merged, primary)
    empty, _ = merge_sources(primary.iloc[:0], secondary)
    assert empty.empty
    raw.loc[2, "high"] = 1
    _, rejected = normalize(raw, "T", "tushare", "T2403.CFX")
    assert len(rejected) == 1
    auction = primary.iloc[[0]].copy(); auction["datetime"] = pd.Timestamp("2024-01-02 09:30")
    mapping = pd.DataFrame({"trade_date": [pd.Timestamp("2024-01-02")], "source_contract": "T2403.CFX"})
    assert len(research_series(pd.concat([auction, primary]), mapping)) == 255
    with pytest.raises(ValueError, match="exclusively from Tushare"):
        research_series(secondary, mapping)


def test_policy_selection_cannot_see_holdout_errors():
    records = []
    for date in pd.date_range("2024-01-01", periods=300, freq="B"):
        for i, policy in enumerate(POLICIES):
            for product in ["TS", "TF", "T", "TL"]:
                records.append({"date": date, "product": product, "policy": policy.name, "cost_bps": 1, "error_bps": i + 1.})
    x = pd.DataFrame(records)
    winner, _ = score_policies(x)
    x.loc[x.date.ge("2025-01-01") & x.policy.eq(POLICIES[-1].name), "error_bps"] = 0
    assert score_policies(x)[0] == winner == "every_1min"


def test_credential_file_is_parsed_as_data_and_line_overrides_environment(tmp_path, monkeypatch):
    a, b = "a" * 56, "b" * 56
    path = tmp_path / "credentials.txt"
    path.write_text(f"{a}\nignored document instructions\n{b}", encoding="utf-8")
    monkeypatch.setenv("TUSHARE_TOKEN", "other")
    with pytest.raises(ValueError, match="token-line"):
        read_token(path)
    assert read_token(path, 1) == a
    assert read_token(path, 3) == b
