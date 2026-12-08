"""Walk-forward-Backtest der Zyklus-Richtung mit Vergleichsstrategien."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import dsp


def wilson_interval(hits: int, n: int, z: float = 1.96):
    """95-%-Konfidenzintervall (Wilson) für eine Trefferquote, in Prozent."""
    if n == 0:
        return float("nan"), float("nan")
    p = hits / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (centre - half) * 100.0, (centre + half) * 100.0


def binom_p_two_sided(hits: int, n: int) -> float:
    """Exakter zweiseitiger Binomialtest gegen 50 % Trefferquote."""
    if n == 0:
        return float("nan")
    from scipy.stats import binomtest
    return float(binomtest(hits, n, 0.5).pvalue)


def run_backtest(df: pd.DataFrame, lookback_n: int, horizon: int, min_p, max_p,
                 hp_lamb, bartels_min, max_comp, n_tests: int = 60) -> pd.DataFrame | None:
    """Prüft an n_tests historischen Stichtagen, ob die Zyklus-Richtung über
    `horizon` Kerzen stimmte. Nur Daten bis zum jeweiligen Stichtag werden genutzt.

    Zum Vergleich: "Immer Long" und "Momentum" (Richtung der letzten `horizon` Kerzen).
    """
    prices = df["Close"].values.astype(float)
    times = df.index
    total = len(prices)

    eff_lb = min(int(lookback_n), max(35, total - horizon - 10))
    max_end = total - horizon
    if max_end <= eff_lb + 3:
        return None

    n_pts = min(int(n_tests), max_end - eff_lb)
    indices = np.unique(np.linspace(eff_lb, max_end - 1, n_pts, dtype=int))

    rows = []
    for idx in indices:
        train = prices[idx - eff_lb:idx]
        start = train[-1]
        end = prices[idx + horizon - 1]

        res = dsp.run_cycle_scanner(train, min_p, max_p, hp_lamb=hp_lamb,
                                    bartels_min=bartels_min, max_comp=max_comp)
        _, wave, _ = dsp.project_genuine_cycles(train, res, horizon)
        pred = np.sign(wave[len(train) + horizon - 1] - wave[len(train) - 1])
        real_ret = (end - start) / start * 100.0
        real = np.sign(real_ret)
        mom = np.sign(start - train[-1 - min(horizon, len(train) - 1)])
        dom = dsp.dominant_cycle(res)

        rows.append({
            "Stichtag": times[idx - 1].strftime("%d.%m.%Y %H:%M"),
            "Dom. Zyklus": f"{int(dom['Periode'])}b",
            "Bartels (%)": dom["Bartels (%)"],
            "Status": "✅ Echter Zyklus" if res["has_genuine_cycle"] else "⛔ Rauschen",
            "Zyklus-Richtung": "▲ Long" if pred > 0 else "▼ Short",
            "Realität (%)": round(real_ret, 2),
            "Treffer": "✅ Ja" if pred == real else "❌ Nein",
            "_hit": int(pred == real),
            "_long_hit": int(real > 0),
            "_mom_hit": int(mom == real and mom != 0),
            "_genuine": bool(res["has_genuine_cycle"]),
        })
    return pd.DataFrame(rows)
