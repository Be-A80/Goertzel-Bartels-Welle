"""Datenabruf (Kraken via ccxt, Yahoo Finance via yfinance) und Kerzen-Aggregation.

Jeder DataFrame hat die Spalten Open, High, Low, Close, Volume und **BarEnd**.
Der Index ist die Eröffnungszeit der Kerze (UTC), BarEnd der Zeitpunkt, ab dem
die Kerze abgeschlossen ist. Für Replay und Live-Modus wird ausschließlich nach
BarEnd gefiltert -- so fließt weder eine noch laufende Kerze noch eine Kerze,
die erst nach dem Stichtag schließt, in die Analyse ein.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OHLCV = ["Open", "High", "Low", "Close", "Volume"]

# base_*: Intervall, das von der Quelle geladen wird
# agg_*:  Aggregation auf den Ziel-Timeframe
#   ("time", rule)   kalendarisch, an der Unix-Epoche ausgerichtet (24/7-Märkte)
#   ("session", k)   je k Intraday-Kerzen innerhalb eines Handelstags
#   ("bday", k)      je k Handelstage, fest verankert (stabil über die Zeit)
#   ("month", None)  Kalendermonat
TF_CONFIG = {
    "1m":  {"ccxt": "1m",  "ccxt_agg": None,             "yf": "1m",  "yf_per": "7d",   "yf_agg": None,             "hours": 1 / 60},
    "5m":  {"ccxt": "5m",  "ccxt_agg": None,             "yf": "5m",  "yf_per": "60d",  "yf_agg": None,             "hours": 5 / 60},
    "15m": {"ccxt": "15m", "ccxt_agg": None,             "yf": "15m", "yf_per": "60d",  "yf_agg": None,             "hours": 0.25},
    "30m": {"ccxt": "30m", "ccxt_agg": None,             "yf": "30m", "yf_per": "60d",  "yf_agg": None,             "hours": 0.5},
    "1h":  {"ccxt": "1h",  "ccxt_agg": None,             "yf": "1h",  "yf_per": "730d", "yf_agg": None,             "hours": 1.0},
    "2h":  {"ccxt": "1h",  "ccxt_agg": ("time", "2h"),   "yf": "1h",  "yf_per": "730d", "yf_agg": ("session", 2),   "hours": 2.0},
    "4h":  {"ccxt": "4h",  "ccxt_agg": None,             "yf": "1h",  "yf_per": "730d", "yf_agg": ("session", 4),   "hours": 4.0},
    "1d":  {"ccxt": "1d",  "ccxt_agg": None,             "yf": "1d",  "yf_per": "5y",   "yf_agg": None,             "hours": 24.0},
    "2d":  {"ccxt": "1d",  "ccxt_agg": ("time", "48h"),   "yf": "1d",  "yf_per": "5y",   "yf_agg": ("bday", 2),      "hours": 48.0},
    "3d":  {"ccxt": "1d",  "ccxt_agg": ("time", "72h"),   "yf": "1d",  "yf_per": "10y",  "yf_agg": ("bday", 3),      "hours": 72.0},
    "1w":  {"ccxt": "1w",  "ccxt_agg": None,             "yf": "1wk", "yf_per": "10y",  "yf_agg": None,             "hours": 168.0},
    "2w":  {"ccxt": "1w",  "ccxt_agg": ("time", "336h"),  "yf": "1wk", "yf_per": "max",  "yf_agg": ("time", "336h"),  "hours": 336.0},
    "1M":  {"ccxt": "1d",  "ccxt_agg": ("month", None),  "yf": "1mo", "yf_per": "max",  "yf_agg": None,             "hours": 720.0},
}

# Standardwerte je Timeframe: Analyse-Fenster, Zykluslänge (Kerzen), Bartels-Schwelle (%).
# Intraday: großes Fenster (Kraken liefert max. 720 Kerzen), etwas niedrigere Schwelle --
# schwache Zyklen werden sonst kaum gefunden; Absicherung über Stabilitäts-Tab und Zufallsvergleich.
# Die Kommentare nennen die Zykluslänge in Zeit.
TF_DEFAULTS = {
    "1m":  {"lookback": 600, "min_p": 10, "max_p": 60,  "threshold": 65},  # 10 min – 1 h
    "5m":  {"lookback": 600, "min_p": 12, "max_p": 72,  "threshold": 65},  # 1 h – 6 h
    "15m": {"lookback": 600, "min_p": 16, "max_p": 96,  "threshold": 65},  # 4 h – 24 h
    "30m": {"lookback": 600, "min_p": 12, "max_p": 96,  "threshold": 65},  # 6 h – 2 Tage
    "1h":  {"lookback": 600, "min_p": 12, "max_p": 72,  "threshold": 65},  # 12 h – 3 Tage
    "2h":  {"lookback": 340, "min_p": 10, "max_p": 60,  "threshold": 65},  # 20 h – 5 Tage (Kraken: ~360 Kerzen)
    "4h":  {"lookback": 600, "min_p": 10, "max_p": 42,  "threshold": 65},  # 40 h – 7 Tage
    "1d":  {"lookback": 300, "min_p": 10, "max_p": 60,  "threshold": 70},  # 10 – 60 Tage
    "2d":  {"lookback": 300, "min_p": 10, "max_p": 50,  "threshold": 70},  # 20 – 100 Tage
    "3d":  {"lookback": 220, "min_p": 8,  "max_p": 40,  "threshold": 70},  # 24 – 120 Tage
    "1w":  {"lookback": 300, "min_p": 8,  "max_p": 52,  "threshold": 70},  # 2 Monate – 1 Jahr
    "2w":  {"lookback": 180, "min_p": 6,  "max_p": 26,  "threshold": 70},  # 3 Monate – 1 Jahr
    "1M":  {"lookback": 120, "min_p": 6,  "max_p": 24,  "threshold": 70},  # ½ – 2 Jahre (nur Aktien sinnvoll)
}

_BASE_DURATION = {
    "1m": pd.Timedelta(minutes=1), "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15), "30m": pd.Timedelta(minutes=30),
    "1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1), "1w": pd.Timedelta(days=7), "1wk": pd.Timedelta(days=7),
}

_BDAY_ANCHOR = np.datetime64("2000-01-03")  # Montag


class DataError(RuntimeError):
    """Fehler beim Laden von Kursdaten mit einer für Nutzer lesbaren Meldung."""


# --------------------------------------------------------------------------
# Kerzen-Endzeiten
# --------------------------------------------------------------------------
def add_bar_end(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Ergänzt BarEnd = Eröffnung + Intervalllänge (für Monatskerzen: nächster Monatserster)."""
    df = df.copy()
    if interval == "1mo":
        df["BarEnd"] = df.index + pd.offsets.MonthBegin(1)
    else:
        df["BarEnd"] = df.index + _BASE_DURATION[interval]
    return df


def complete_until(df: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Nur Kerzen, die zum Zeitpunkt `cutoff` bereits abgeschlossen waren."""
    return df[df["BarEnd"] <= pd.Timestamp(cutoff)]


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------
_AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}


def _agg_groups(df: pd.DataFrame, keys) -> pd.DataFrame:
    df = df.assign(_ts=df.index)
    g = df.groupby(keys, sort=True)
    out = g[OHLCV].agg(_AGG)
    out["_start"] = g["_ts"].first()
    out["_n"] = g.size()
    out["BarEnd"] = g["BarEnd"].max()
    return out


def resample_time(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Aggregation in festen Stunden-Intervallen (z. B. "48h"), an der Unix-Epoche ausgerichtet.

    BarEnd ist das nominelle Ende des Intervalls -- eine angebrochene Kerze am
    rechten Rand schließt also erst in der Zukunft und wird später herausgefiltert.
    """
    off = pd.tseries.frequencies.to_offset(rule)
    out = df.resample(rule, origin="epoch", label="left", closed="left").agg(_AGG).dropna(subset=["Close"])
    out["BarEnd"] = out.index + off
    return out[OHLCV + ["BarEnd"]]


def resample_month(df: pd.DataFrame) -> pd.DataFrame:
    out = df.resample("MS", label="left", closed="left").agg(_AGG).dropna(subset=["Close"])
    out["BarEnd"] = out.index + pd.offsets.MonthBegin(1)
    return out[OHLCV + ["BarEnd"]]


def resample_session(df: pd.DataFrame, k: int, tz: str) -> pd.DataFrame:
    """Fasst je k Intraday-Kerzen eines Handelstags zusammen (keine Kerze über Nacht).

    Die letzte Gruppe des jüngsten Handelstags wird verworfen, falls sie weniger
    als k Kerzen hat -- sie könnte noch unvollständig sein.
    """
    local = df.index.tz_convert(tz)
    day = local.normalize()
    rank = df.groupby(day).cumcount().values
    keys = [day, rank // int(k)]
    out = _agg_groups(df, keys)  # sortiert nach (Tag, Gruppe) -> letzte Zeile = jüngste Gruppe
    if len(out) and out["_n"].iloc[-1] < k:
        out = out.iloc[:-1]
    out.index = pd.DatetimeIndex(out["_start"]).tz_convert("UTC")
    out.index.name = None
    return out[OHLCV + ["BarEnd"]]


def resample_bdays(df: pd.DataFrame, k: int, tz: str) -> pd.DataFrame:
    """Fasst je k Handelstage zusammen, verankert an einem festen Montag.

    Dadurch bleiben die Kerzengrenzen stabil, egal wie viel Historie geladen wird.
    BarEnd ist das nominelle Ende (nach dem k-ten Handelstag der Gruppe).
    """
    local = df.index.tz_convert(tz)
    dates = local.tz_localize(None).normalize().values.astype("datetime64[D]")
    bday_no = np.busday_count(_BDAY_ANCHOR, dates)
    gid = bday_no // int(k)
    out = _agg_groups(df, gid)
    end_dates = np.busday_offset(_BDAY_ANCHOR, (out.index.values + 1) * int(k), roll="forward")
    out["BarEnd"] = pd.DatetimeIndex(end_dates).tz_localize(tz).tz_convert("UTC")
    out.index = pd.DatetimeIndex(out["_start"]).tz_convert("UTC")
    out.index.name = None
    return out[OHLCV + ["BarEnd"]]


def aggregate(df: pd.DataFrame, spec, tz: str = "UTC") -> pd.DataFrame:
    if spec is None:
        return df
    kind, arg = spec
    if kind == "time":
        return resample_time(df, arg)
    if kind == "month":
        return resample_month(df)
    if kind == "session":
        return resample_session(df, arg, tz)
    if kind == "bday":
        return resample_bdays(df, arg, tz)
    raise ValueError(f"Unbekannte Aggregation: {spec}")


# --------------------------------------------------------------------------
# Quellen
# --------------------------------------------------------------------------
def load_yahoo(ticker: str, tf_key: str) -> pd.DataFrame:
    import yfinance as yf

    cfg = TF_CONFIG[tf_key]
    try:
        raw = yf.download(ticker, period=cfg["yf_per"], interval=cfg["yf"],
                          progress=False, auto_adjust=True)
    except Exception as exc:  # Netzwerk, Rate-Limit ...
        raise DataError(f"Yahoo Finance nicht erreichbar ({type(exc).__name__}: {exc}).") from exc
    if raw is None or raw.empty:
        raise DataError(f"Yahoo Finance liefert keine Daten für `{ticker}` ({cfg['yf']}). "
                        "Ticker falsch geschrieben, Intervall nicht verfügbar oder keine Verbindung zu Yahoo?")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[OHLCV].dropna(subset=["Close"])
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    tz = str(idx.tz)
    df.index = idx
    df = add_bar_end(df, cfg["yf"])
    df = aggregate(df, cfg["yf_agg"], tz)
    df.index = df.index.tz_convert("UTC")
    df["BarEnd"] = pd.DatetimeIndex(df["BarEnd"]).tz_convert("UTC")
    return df


def load_kraken(exchange, coin: str, tf_key: str) -> pd.DataFrame:
    cfg = TF_CONFIG[tf_key]
    symbol = f"{coin}/USD"
    try:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe=cfg["ccxt"], limit=720)
    except Exception as exc:
        raise DataError(f"Kraken-Abruf für `{symbol}` fehlgeschlagen ({type(exc).__name__}: {exc}).") from exc
    if not ohlcv:
        raise DataError(f"Kraken liefert keine Kerzen für `{symbol}` ({cfg['ccxt']}).")

    df = pd.DataFrame(ohlcv, columns=["timestamp"] + OHLCV)
    df.index = pd.to_datetime(df.pop("timestamp"), unit="ms", utc=True)
    df.index.name = None
    df = add_bar_end(df, cfg["ccxt"])
    return aggregate(df, cfg["ccxt_agg"], "UTC")
