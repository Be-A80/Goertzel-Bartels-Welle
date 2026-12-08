import numpy as np
import pandas as pd

from cycles import backtest
from conftest import make_ohlcv


def test_wilson_interval_contains_estimate():
    lo, hi = backtest.wilson_interval(13, 20)
    assert lo < 65 < hi
    assert lo < 50  # 13/20 ist nicht signifikant


def test_backtest_on_random_walk_is_near_coin_flip():
    rng = np.random.default_rng(7)
    df = make_ohlcv(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 600))))
    bt = backtest.run_backtest(df, 200, 8, 10, 60, None, 75, 2, n_tests=100)
    assert len(bt) == 100
    lo, hi = backtest.wilson_interval(int(bt["_hit"].sum()), len(bt))
    assert lo < 50 < hi


def test_backtest_uses_only_past_data():
    rng = np.random.default_rng(8)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 400)))
    df = make_ohlcv(close)
    base = backtest.run_backtest(df, 200, 8, 10, 60, None, 75, 2, n_tests=10)
    # Zukunft nach dem letzten Prüfpunkt verändern -> Prognosen dürfen sich nicht ändern
    df2 = df.copy()
    df2.iloc[-5:, df2.columns.get_loc("Close")] *= 3
    other = backtest.run_backtest(df2, 200, 8, 10, 60, None, 75, 2, n_tests=10)
    pd.testing.assert_series_equal(base["Zyklus-Richtung"], other["Zyklus-Richtung"])
