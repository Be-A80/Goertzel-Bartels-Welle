import numpy as np
import pandas as pd

from cycles import data
from conftest import make_ohlcv


def test_complete_until_excludes_running_candle():
    df = data.add_bar_end(make_ohlcv(np.arange(1, 11), start="2024-01-01"), "1d")
    cutoff = pd.Timestamp("2024-01-05 12:00", tz="UTC")
    known = data.complete_until(df, cutoff)
    # Kerze vom 05.01. schließt erst am 06.01. 00:00 -> darf nicht enthalten sein
    assert known.index[-1] == pd.Timestamp("2024-01-04", tz="UTC")
    assert (known["BarEnd"] <= cutoff).all()


def test_monthly_partial_bar_is_not_complete():
    df = data.add_bar_end(make_ohlcv(np.arange(1, 50), start="2024-01-01"), "1d")  # bis 18.02.
    m = data.resample_month(df)
    assert list(m.index.month) == [1, 2]
    now = pd.Timestamp("2024-02-19", tz="UTC")
    assert len(data.complete_until(m, now)) == 1  # Februar läuft noch


def test_time_resample_is_epoch_aligned_with_nominal_end():
    df = data.add_bar_end(make_ohlcv(np.arange(1, 8), start="2024-01-01"), "1d")
    r = data.resample_time(df, "72h")
    assert ((r["BarEnd"] - r.index) == pd.Timedelta(days=3)).all()
    assert r["Close"].iloc[0] == df.loc[r["BarEnd"].iloc[0] - pd.Timedelta(days=1), "Close"]


def test_session_resample_does_not_span_overnight():
    tz = "America/New_York"
    days = [pd.Timestamp("2024-03-04 09:30", tz=tz), pd.Timestamp("2024-03-05 09:30", tz=tz)]
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(7)])
    df = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": np.arange(14.0), "Volume": 1.0}, index=idx)
    df = data.add_bar_end(df, "1h")
    r = data.resample_session(df, 4, tz)
    # Tag 1: 4 + 3 Kerzen; Tag 2: 4 + (3 -> als evtl. unvollständig verworfen)
    assert len(r) == 3
    assert list(r["Close"]) == [3.0, 6.0, 10.0]
    assert str(r.index.tz) == "UTC"


def test_bday_groups_are_stable_regardless_of_history_start():
    tz = "America/New_York"
    idx = pd.bdate_range("2024-01-02", periods=30, tz=tz)
    df = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": np.arange(30.0), "Volume": 1.0}, index=idx)
    df = data.add_bar_end(df, "1d")
    a = data.resample_bdays(df, 3, tz)
    b = data.resample_bdays(df.iloc[4:], 3, tz)
    common = a.index.intersection(b.index)[1:]
    assert len(common) > 5
    pd.testing.assert_frame_equal(a.loc[common], b.loc[common])
    assert (a["BarEnd"] > a.index).all()


class _FakeExchange:
    def __init__(self, rows=None, exc=None):
        self.rows, self.exc = rows, exc

    def fetch_ohlcv(self, symbol, timeframe, limit):
        if self.exc:
            raise self.exc
        return self.rows


def test_kraken_errors_are_reported():
    import pytest
    with pytest.raises(data.DataError, match="fehlgeschlagen"):
        data.load_kraken(_FakeExchange(exc=ConnectionError("offline")), "BTC", "1d")
    with pytest.raises(data.DataError, match="keine Kerzen"):
        data.load_kraken(_FakeExchange(rows=[]), "BTC", "1d")


def test_kraken_loader_builds_bar_end():
    t0 = int(pd.Timestamp("2024-01-01", tz="UTC").timestamp() * 1000)
    rows = [[t0 + i * 86_400_000, 1, 2, 0.5, 1 + i, 10] for i in range(40)]
    df = data.load_kraken(_FakeExchange(rows=rows), "BTC", "1d")
    assert ((df["BarEnd"] - df.index) == pd.Timedelta(days=1)).all()
    m = data.load_kraken(_FakeExchange(rows=rows), "BTC", "1M")
    assert len(m) == 2


def test_tf_defaults_are_consistent():
    assert set(data.TF_DEFAULTS) == set(data.TF_CONFIG)
    for tf, d in data.TF_DEFAULTS.items():
        assert 60 <= d["lookback"] <= 720 and (d["lookback"] - 60) % 20 == 0, tf
        assert 6 <= d["min_p"] <= 30 and 20 <= d["max_p"] <= 120, tf
        assert d["min_p"] < d["max_p"], tf
        # mindestens 3 Durchläufe des längsten Zyklus im Standardfenster
        assert d["lookback"] >= 3 * d["max_p"], tf
