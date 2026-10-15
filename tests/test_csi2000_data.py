import numpy as np
import pandas as pd
import pytest

from scripts.update_csi2000_data import capped_range, clean_bars


def bars():
    return pd.DataFrame({"ts_code": "159531.SZ", "trade_date": ["20230918", "20230919"],
                         "open": 1., "high": 1.1, "low": .9, "close": 1., "vol": [10., 0.], "amount": [1., 0.]})


def test_source_units_normalize_without_changing_raw_activity():
    raw = bars()
    daily, rejected = clean_bars(raw, "159531.SZ", "fund_daily")
    assert rejected.empty
    assert daily.vol.tolist() == [10., 0.]
    assert daily.volume_shares.tolist() == [1000., 0.]
    assert daily.amount_cny.tolist() == [1000., 0.]
    minute_raw = raw.rename(columns={"trade_date": "trade_time"}).assign(trade_time=["2023-09-18 09:31:00", "2023-09-18 09:32:00"])
    minute, _ = clean_bars(minute_raw, "159531.SZ", "etf_mins", minute=True)
    assert minute.volume_shares.tolist() == [10., 0.]
    assert minute.amount_cny.tolist() == [1., 0.]


def test_wrong_assets_and_malformed_or_duplicate_quotes_are_rejected():
    raw = bars()
    with pytest.raises(ValueError, match="different asset"):
        clean_bars(raw, "932000.CSI", "index_daily")
    raw.loc[0, "high"] = .8
    raw.loc[1, "amount"] = np.inf
    good, bad = clean_bars(raw, "159531.SZ", "fund_daily")
    assert good.empty and len(bad) == 2
    good, bad = clean_bars(pd.concat([bars(), bars().iloc[[0]]], ignore_index=True), "159531.SZ", "fund_daily")
    assert len(good) == 1 and len(bad) == 2


def test_capped_history_ranges_split_without_overlap():
    start, end = pd.Timestamp("2023-09-18"), pd.Timestamp("2023-09-19")
    def fetch(a, b):
        return pd.DataFrame({"date": [a] * (2 if a != b else 1)})
    result = capped_range(fetch, start, end, cap=2)
    assert result.date.tolist() == [start, end]
    with pytest.raises(ValueError, match="within one date"):
        capped_range(lambda a, b: pd.DataFrame(index=range(2)), start, start, cap=2)
