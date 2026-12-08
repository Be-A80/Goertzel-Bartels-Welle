"""Smoke-Test der Streamlit-App mit synthetischen Daten (kein Netzwerk)."""
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from cycles import data

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _fake_frame():
    rng = np.random.default_rng(9)
    n = 400
    t = np.arange(n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)) + 0.05 * np.sin(2 * np.pi * t / 23))
    end = pd.Timestamp.now(tz="UTC").floor("D")
    idx = pd.date_range(end=end - pd.Timedelta(days=1), periods=n, freq="1D", tz="UTC")
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1.0}, index=idx)
    return data.add_bar_end(df, "1d")


def _patch(monkeypatch, fail=False):
    import streamlit as st
    st.cache_data.clear()
    def fake(*args, **kwargs):
        if fail:
            raise data.DataError("Testfehler: Ticker unbekannt")
        return _fake_frame()
    monkeypatch.setattr(data, "load_kraken", fake)
    monkeypatch.setattr(data, "load_yahoo", fake)


def test_app_runs_and_shows_cycle(monkeypatch):
    _patch(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert any("Signifikanter Zyklus" in s.value for s in at.success)


def test_app_backtest_and_stale_results(monkeypatch):
    _patch(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=120).run()
    bt_btn = [b for b in at.button if "Backtest starten" in b.label][0]
    bt_btn.click().run()
    assert not at.exception
    assert any("Immer Long" in m.label for m in at.metric)
    # Coin wechseln -> altes Ergebnis darf nicht mehr angezeigt werden
    coin = [s for s in at.selectbox if s.label == "Coin wählen"][0]
    coin.set_value("ETH").run()
    assert any("neu starten" in i.value for i in at.info)


def test_app_shows_data_error(monkeypatch):
    _patch(monkeypatch, fail=True)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert any("Testfehler" in e.value for e in at.error)


def test_app_stability_tab(monkeypatch):
    _patch(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert any("Stabilster Zyklus" in s.value for s in at.success)
