import numpy as np
import pandas as pd
import pytest

from scripts.update_option_data import capped_daily, clean_bars, select_minutes


def rows():
    return pd.DataFrame({"ts_code": ["IO2401-C-3500.CFX", "IO2401-C-3600.CFX"], "trade_date": "20240102",
                         "open": 2., "close": 2., "high": 3., "low": 1., "vol": [10., 20.], "oi": 5.})


def test_duplicate_and_bad_fields_are_quarantined_but_zero_quotes_remain():
    x = rows(); x.loc[0, ["open", "close", "high", "low", "vol"]] = 0
    good, bad = clean_bars(x)
    assert bad.empty and good.zero_price.sum() == 1
    x.loc[1, "oi"] = np.nan
    good, bad = clean_bars(x)
    assert len(good) == len(bad) == 1
    good, bad = clean_bars(pd.concat([rows(), rows().iloc[[0]]], ignore_index=True))
    assert len(good) == 1 and len(bad) == 2


def test_minute_response_must_match_requested_contract():
    x = rows().rename(columns={"trade_date": "trade_time"})
    x["trade_time"] = "2024-01-02 09:31:00"
    with pytest.raises(ValueError, match="different option"):
        clean_bars(x, minute=True, contract="IO2401-C-3500.CFX")


def test_selection_uses_previous_open_date_not_target_or_future_volume():
    daily, _ = clean_bars(rows())
    future = daily.assign(trade_date=pd.Timestamp("2024-01-03"), vol=[10000., 1.])
    metadata = pd.DataFrame({"ts_code": daily.ts_code, "call_put": "C", "exercise_price": [3500, 3600],
                             "list_date": pd.Timestamp("2023-12-01"), "delist_date": pd.Timestamp("2024-01-19"),
                             "maturity_date": pd.Timestamp("2024-01-19")})
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    selected = select_minutes(pd.concat([daily, future]), metadata, dates, "2024-01-03", "2024-01-03")
    assert selected.ts_code.tolist() == ["IO2401-C-3600.CFX"]
    assert selected.selected_from.iloc[0] == pd.Timestamp("2024-01-02")
    metadata.loc[1, "delist_date"] = pd.Timestamp("2024-01-02")
    selected = select_minutes(daily, metadata, dates, "2024-01-03", "2024-01-03")
    assert selected.ts_code.tolist() == ["IO2401-C-3500.CFX"]
    assert select_minutes(daily, metadata, dates, "2024-01-04", "2024-01-04").empty


def test_daily_cap_splits_into_nonoverlapping_date_ranges():
    calls = []
    def fetch(start, end):
        calls.append((start, end))
        if start != end:
            return pd.DataFrame({"date": [start] * 15000})
        return pd.DataFrame({"date": [start]})
    start, end = pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")
    result = capped_daily(fetch, start, end)
    assert result.date.tolist() == [start, end]
    assert calls == [(start, end), (start, start), (end, end)]
    with pytest.raises(ValueError, match="within one date"):
        capped_daily(lambda a, b: pd.DataFrame(index=range(15000)), start, start)
