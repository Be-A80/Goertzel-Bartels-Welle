"""Signalverarbeitung: HP-Filter, Goertzel, Bartels-Test, Zyklus-Projektion, cRSI.

Alle Funktionen sind reine NumPy/Pandas-Funktionen ohne Streamlit-Abhängigkeit,
damit sie getestet und in anderen Projekten wiederverwendet werden können.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.signal import find_peaks
from scipy.sparse.linalg import spsolve


# --------------------------------------------------------------------------
# 1. Hodrick-Prescott-Filter
# --------------------------------------------------------------------------
def auto_hp_lambda(max_period: float, cutoff_factor: float = 2.0) -> float:
    """Wählt Lambda so, dass der HP-Filter erst bei `cutoff_factor * max_period`
    Kerzen die Hälfte der Amplitude abschneidet.

    Der HP-Hochpass hat den Amplitudengang  g(w) = x / (1 + x)  mit
    x = 4 * lambda * (1 - cos w)^2.  g = 0.5  <=>  x = 1.
    Mit cutoff_factor=2 bleiben vom längsten gesuchten Zyklus rund 94 % übrig.
    """
    pc = float(cutoff_factor) * float(max_period)
    w = 2.0 * np.pi / pc
    return float(1.0 / (4.0 * (1.0 - np.cos(w)) ** 2))


def hp_gain(period: float, lamb: float) -> float:
    """Anteil der Zyklus-Amplitude, der nach dem HP-Detrending übrig bleibt."""
    w = 2.0 * np.pi / float(period)
    x = 4.0 * lamb * (1.0 - np.cos(w)) ** 2
    return float(x / (1.0 + x))


def hp_filter_detrend(prices, lamb: float = 1600.0):
    """Zerlegt log(prices) in Trend + Zyklus.

    Gibt (trend_log, cycle) zurück, beide in Log-Einheiten.
    """
    y = np.log(np.maximum(np.asarray(prices, dtype=float), 1e-12))
    n = len(y)
    if n < 10:
        return y, np.zeros_like(y)

    # Zweite Differenzen-Matrix (n-2) x n mit Zeilen [1, -2, 1].
    # Hinweis: Die frühere Version nutzte sparse.spdiags, das die letzten beiden
    # Zeilen abschneidet und den Trend am Rand gegen 0 zieht.
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    eye = sparse.eye(n, format="csc")
    trend = spsolve((eye + lamb * (D.T @ D)).tocsc(), y)
    return trend, y - trend


# --------------------------------------------------------------------------
# 2. Goertzel-Algorithmus
# --------------------------------------------------------------------------
def goertzel_single_period(series, period: float):
    """Amplitude und Phase einer Periode (Phase bezogen auf die LETZTE Kerze).

    Das Ergebnis lässt sich als  amp * cos(2*pi/period * t + phase)  mit t=0
    an der letzten Kerze fortschreiben.
    Gibt (amp, phase_end, power) zurück.
    """
    series = np.asarray(series, dtype=float)
    n = len(series)
    k_cycles = int(n // period)
    if k_cycles < 2:
        return 0.0, 0.0, 0.0

    use_len = int(round(k_cycles * period))
    x = series[-use_len:]

    omega = 2.0 * np.pi / period
    coeff = 2.0 * np.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    for val in x:
        s = val + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s

    real = s_prev - s_prev2 * np.cos(omega)
    imag = s_prev2 * np.sin(omega)

    amp = (2.0 / use_len) * np.sqrt(real**2 + imag**2)
    phase_end = np.arctan2(imag, real)
    return float(amp), float(phase_end), float(amp**2)


# --------------------------------------------------------------------------
# 3. Bartels-Signifikanztest
# --------------------------------------------------------------------------
def bartels_test(cycle_series, period: float, max_cycles: int = 24):
    """Bartels-Test: Wie stabil sind Amplitude und Phase über aufeinander folgende
    Zyklusdurchläufe?

    Gibt (genuineness_pct, M, p_random) zurück. p_random ist die
    Wahrscheinlichkeit, dass Rauschen einen mindestens so stabilen Zyklus
    erzeugt (für EINE vorab festgelegte Periode).
    """
    cycle_series = np.asarray(cycle_series, dtype=float)
    p_int = int(round(period))
    n = len(cycle_series)
    if p_int < 2:
        return 0.0, 0, 1.0
    M = min(n // p_int, int(max_cycles))
    if M < 3:
        return 0.0, M, 1.0

    t = np.arange(p_int, dtype=float)
    cos_vec = np.cos(2.0 * np.pi * t / period)
    sin_vec = np.sin(2.0 * np.pi * t / period)

    a_arr = np.empty(M)
    b_arr = np.empty(M)
    for m in range(M):
        end_idx = n - m * p_int
        seg = cycle_series[end_idx - p_int:end_idx]
        seg = seg - seg.mean()
        a_arr[m] = (2.0 / p_int) * float(seg @ cos_vec)
        b_arr[m] = (2.0 / p_int) * float(seg @ sin_vec)

    mean_r_sq = float(np.mean(a_arr**2 + b_arr**2))
    if mean_r_sq < 1e-16:
        return 0.0, M, 1.0

    R_sq = float(a_arr.mean() ** 2 + b_arr.mean() ** 2)
    ratio = M * R_sq / mean_r_sq
    p_random = float(np.exp(-ratio))
    return round((1.0 - p_random) * 100.0, 1), M, p_random


def effective_num_tests(n: int, min_p: float, max_p: float) -> float:
    """Anzahl (näherungsweise) unabhängiger Frequenzen zwischen min_p und max_p.

    Benachbarte Perioden sind stark korreliert; unabhängig sind etwa die
    DFT-Frequenzen k/n. Dient als Bonferroni-Faktor.
    """
    return max(1.0, n / float(min_p) - n / float(max_p) + 1.0)


# --------------------------------------------------------------------------
# 4. Kompletter Cycle-Scanner
# --------------------------------------------------------------------------
def run_cycle_scanner(prices, min_p, max_p, hp_lamb=None, bartels_min=75.0,
                      max_comp=2, max_bartels_cycles: int = 24):
    """Durchsucht min_p..max_p nach Zyklen.

    "Bartels (%)" ist die für Mehrfachtests korrigierte Echtheit (Bonferroni über
    die Zahl effektiv unabhängiger Perioden). "Bartels roh (%)" ist der
    unkorrigierte Einzelwert.
    """
    prices = np.asarray(prices, dtype=float)
    n = len(prices)
    eff_min_p = min(int(min_p), max(4, n // 5))
    eff_max_p = min(int(max_p), max(eff_min_p + 2, n // 3))
    if hp_lamb is None:
        hp_lamb = auto_hp_lambda(eff_max_p)

    trend_log, cycle_series = hp_filter_detrend(prices, lamb=hp_lamb)
    k_eff = effective_num_tests(n, eff_min_p, eff_max_p)

    rows = []
    for p in range(eff_min_p, eff_max_p + 1):
        amp, phase_end, power = goertzel_single_period(cycle_series, float(p))
        raw_pct, m_used, p_rand = bartels_test(cycle_series, float(p), max_bartels_cycles)
        p_corr = min(1.0, p_rand * k_eff)
        corr_pct = round((1.0 - p_corr) * 100.0, 1)
        rows.append({
            "Periode": int(p),
            "Amplitude": amp,
            "Power": power,
            "Phase_End": phase_end,
            "Bartels roh (%)": raw_pct,
            "Bartels (%)": corr_pct,
            "p_random": p_rand,
            "Zyklen (M)": m_used,
            "Strength": amp * (corr_pct / 100.0),
        })
    spec_df = pd.DataFrame(rows)

    strength = spec_df["Strength"].values
    peaks, _ = find_peaks(strength, distance=3)
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(strength))])
    peak_rows = spec_df.iloc[peaks].sort_values(by=["Strength", "Amplitude"], ascending=False)

    genuine = []
    for _, row in peak_rows.iterrows():
        if row["Bartels (%)"] >= bartels_min:
            pv = float(row["Periode"])
            if all(abs(pv - g["Periode"]) / g["Periode"] > 0.20 for g in genuine):
                genuine.append(row.to_dict())
        if len(genuine) >= max_comp:
            break

    return {
        "trend_log": trend_log,
        "cycle_series": cycle_series,
        "spec_df": spec_df,
        "genuine_cycles": genuine,
        "top_cycle": peak_rows.iloc[0].to_dict(),
        "has_genuine_cycle": len(genuine) > 0,
        "hp_lambda": float(hp_lamb),
        "k_eff": float(k_eff),
        "period_range": (eff_min_p, eff_max_p),
    }


def dominant_cycle(scanner_res) -> dict:
    if scanner_res["has_genuine_cycle"]:
        return scanner_res["genuine_cycles"][0]
    return scanner_res["top_cycle"]


def surrogate_pvalue(prices, min_p, max_p, hp_lamb=None, n_surrogates=100, seed=0,
                     max_bartels_cycles: int = 24):
    """Globaler Zufallsvergleich: Die Log-Renditen werden gemischt (zerstört jede
    Zyklusstruktur, behält Volatilität und Renditeverteilung), danach läuft
    derselbe Scanner. p = Anteil der Zufallsreihen, deren bester Zyklus
    mindestens so "echt" wirkt wie der beste Zyklus der echten Reihe.
    """
    prices = np.asarray(prices, dtype=float)

    def best_p(px):
        res = run_cycle_scanner(px, min_p, max_p, hp_lamb, bartels_min=101.0,
                                max_comp=1, max_bartels_cycles=max_bartels_cycles)
        return float(res["spec_df"]["p_random"].min())

    obs = best_p(prices)
    rng = np.random.default_rng(seed)
    rets = np.diff(np.log(np.maximum(prices, 1e-12)))
    count = 0
    for _ in range(int(n_surrogates)):
        sim = prices[0] * np.exp(np.concatenate([[0.0], np.cumsum(rng.permutation(rets))]))
        if best_p(sim) <= obs:
            count += 1
    return (count + 1) / (int(n_surrogates) + 1)


def default_windows(n_available: int, min_window: int = 120, max_window: int = 400, step: int = 40):
    """Fensterlängen für den Stabilitäts-Scan, begrenzt durch die verfügbare Historie."""
    hi = min(int(max_window), int(n_available))
    if hi < min_window:
        return [hi] if hi >= 35 else []
    return list(range(int(min_window), hi + 1, int(step)))


def stability_scan(prices, windows, min_p, max_p, hp_lamb=None, bartels_min=75.0,
                   max_comp=4, tolerance=0.12):
    """Führt den Scanner für mehrere Analyse-Fenster aus (immer bis zur letzten Kerze).

    Gibt (heat_df, robust_df) zurück:
      heat_df   -- korrigierte Bartels-Echtheit, Zeilen = Periode, Spalten = Fenster
      robust_df -- Zyklen, die in mehreren Fenstern signifikant sind. Ein Fenster
                   "bestätigt" einen Zyklus, wenn es einen signifikanten Zyklus
                   innerhalb von +-tolerance (relativ) um dessen Periode findet.
    """
    prices = np.asarray(prices, dtype=float)
    windows = [int(w) for w in windows if 35 <= int(w) <= len(prices)]
    heat = {}
    found = []  # (fenster, periode, bartels)
    for w in windows:
        res = run_cycle_scanner(prices[-w:], min_p, max_p, hp_lamb=hp_lamb,
                                bartels_min=bartels_min, max_comp=max_comp)
        heat[w] = res["spec_df"].set_index("Periode")["Bartels (%)"]
        found += [(w, float(c["Periode"]), float(c["Bartels (%)"])) for c in res["genuine_cycles"]]
    heat_df = pd.DataFrame(heat).sort_index()

    # Gruppieren: stärkste Funde zuerst als Zentren, nahe Perioden zusammenfassen
    groups = []
    for w, p, b in sorted(found, key=lambda x: -x[2]):
        for g in groups:
            if abs(p - g["center"]) / g["center"] <= tolerance and w not in g["windows"]:
                g["windows"][w] = (p, b)
                break
        else:
            groups.append({"center": p, "windows": {w: (p, b)}})

    rows = []
    n_win = max(len(windows), 1)
    for g in groups:
        ps = [v[0] for v in g["windows"].values()]
        bs = [v[1] for v in g["windows"].values()]
        share = len(g["windows"]) / n_win
        rows.append({
            "Periode (Median)": float(np.median(ps)),
            "Spanne": f"{int(min(ps))}–{int(max(ps))}",
            "Bestätigt": f"{len(g['windows'])}/{n_win}",
            "Anteil": share,
            "Bartels Ø (%)": round(float(np.mean(bs)), 1),
            "Bartels min (%)": round(float(np.min(bs)), 1),
            "Fenster": ", ".join(str(w) for w in sorted(g["windows"])),
            "Urteil": "🟢 robust" if share >= 0.75 else ("🟡 teilweise" if share >= 0.4 else "🔴 instabil"),
        })
    robust_df = pd.DataFrame(rows, columns=["Periode (Median)", "Spanne", "Bestätigt", "Anteil",
                                            "Bartels Ø (%)", "Bartels min (%)", "Fenster", "Urteil"])
    if len(robust_df):
        robust_df = robust_df.sort_values(["Anteil", "Bartels Ø (%)"], ascending=False).reset_index(drop=True)
    return heat_df, robust_df


# --------------------------------------------------------------------------
# 5. Projektion & dynamischer cRSI
# --------------------------------------------------------------------------
def project_genuine_cycles(prices, scanner_res, forecast_n, trend_damping=0.4):
    """Projiziert Trend + Summenwelle forecast_n Kerzen in die Zukunft.

    Gibt (proj_price, comp_wave_pct, wave_dict) zurück; die Arrays haben die
    Länge N + forecast_n (Index N-1 = letzte bekannte Kerze).
    """
    prices = np.asarray(prices, dtype=float)
    N = len(prices)
    t_rel = np.arange(-(N - 1), forecast_n + 1, dtype=float)

    active = scanner_res["genuine_cycles"] if scanner_res["has_genuine_cycle"] \
        else [scanner_res["top_cycle"]]

    comp_wave = np.zeros(N + forecast_n)
    wave_dict = {}
    for cyc in active:
        p = float(cyc["Periode"])
        wave = float(cyc["Amplitude"]) * np.cos(2.0 * np.pi / p * t_rel + float(cyc["Phase_End"]))
        wave_dict[f"Zyklus {int(p)}b (Bartels {cyc['Bartels (%)']:.0f}%)"] = wave * 100.0
        comp_wave += wave

    trend_log = scanner_res["trend_log"]
    slope = float(np.mean(np.diff(trend_log[-min(6, len(trend_log)):])))
    future_trend = trend_log[-1] + slope * trend_damping * np.arange(1, forecast_n + 1)
    proj_log = np.concatenate([trend_log, future_trend]) + comp_wave
    proj_log[N:] += np.log(prices[-1]) - proj_log[N - 1]
    return np.exp(proj_log), comp_wave * 100.0, wave_dict


def compute_cyclic_rsi(prices, dom_period):
    """cRSI mit Länge = halbe dominante Periode und gleitenden 15/85-%-Quantil-Bändern.

    Die Bänder sind am Anfang NaN (kein Rückwärtsfüllen -> keine Zukunftsdaten).
    """
    rsi_len = max(4, int(round(float(dom_period) / 2.0)))
    s = pd.Series(np.asarray(prices, dtype=float))
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_len, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_len, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = (100.0 - 100.0 / (1.0 + rs)).where(avg_loss != 0, 100.0)
    crsi = rsi.ewm(span=3, adjust=False).mean().fillna(50.0)

    band_win = max(15, int(round(float(dom_period) * 2)))
    upper = crsi.rolling(band_win, min_periods=8).quantile(0.85)
    lower = crsi.rolling(band_win, min_periods=8).quantile(0.15)
    return crsi.values, upper.values, lower.values, rsi_len


def crsi_zone(crsi_val, low_val, up_val) -> str:
    if np.isnan(low_val) or np.isnan(up_val):
        return "neutral"
    if crsi_val <= low_val:
        return "oversold"
    if crsi_val >= up_val:
        return "overbought"
    return "neutral"
