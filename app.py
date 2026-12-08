"""Goertzel-Bartels-Welle -- Streamlit-Oberfläche.

Start:  streamlit run app.py
"""

from datetime import datetime, time as dt_time, timedelta, timezone

import ccxt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from cycles import backtest, data, dsp

st.set_page_config(page_title="Goertzel-Bartels-Welle", page_icon="📡", layout="wide")

st.title("📡 Goertzel-Bartels-Welle")
st.caption(
    "Zyklus-Scanner für Krypto (Kraken) & Aktien/Indizes (Yahoo Finance) | Goertzel-Spektrum, "
    "Bartels-Echtheitstest mit Mehrfachtest-Korrektur, Zufallsvergleich & dynamischer cRSI."
)

ALL_COINS = [
    "BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "AVAX", "DOT", "LINK", "NEAR",
    "SUI", "APT", "LTC", "BCH", "UNI", "ATOM", "ARB", "OP", "FIL", "INJ",
    "TIA", "RUNE", "AAVE", "SEI", "RENDER", "ICP", "PEPE",
]
ALL_STOCKS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD", "NFLX", "PLTR",
    "SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "MBG.DE", "RHM.DE",
    "^GSPC", "^NDX", "^GDAXI", "GC=F",
]
ZONE_LABEL = {"oversold": "Überverkauft (Long)", "overbought": "Überkauft (Short)", "neutral": "Neutral"}
ZONE_ICON = {"oversold": "🟢 Überverkauft", "overbought": "🔴 Überkauft", "neutral": "⚪ Neutral"}


@st.cache_resource
def get_exchange():
    return ccxt.kraken({"enableRateLimit": True})


@st.cache_data(ttl=180, show_spinner=False)
def fetch_candles(asset: str, tf_key: str, stock_mode: bool) -> pd.DataFrame:
    """Lädt Kerzen. Fehler werden als data.DataError geworfen (und nicht gecacht)."""
    if stock_mode:
        return data.load_yahoo(asset, tf_key)
    return data.load_kraken(get_exchange(), asset, tf_key)


@st.cache_data(show_spinner=False)
def cached_stability(prices: tuple, windows: tuple, min_p, max_p, hp_lamb, bartels_min):
    return dsp.stability_scan(np.array(prices), list(windows), min_p, max_p, hp_lamb=hp_lamb,
                              bartels_min=bartels_min)


@st.cache_data(show_spinner=False)
def cached_surrogate_p(prices: tuple, min_p, max_p, hp_lamb, n_surr):
    return dsp.surrogate_pvalue(np.array(prices), min_p, max_p, hp_lamb, n_surrogates=n_surr)


# ----------------- Sidebar -----------------
with st.sidebar:
    st.header("⏳ 1. Prüfzeitpunkt (Replay)")
    eval_mode = st.radio(
        "Berechnungs-Stichtag wählen:",
        ["🔴 Live (Aktuelle Echtzeit)", "⏪ Vor X Tagen / Stunden", "📅 Exaktes Datum & Uhrzeit"],
        help="Es werden nur Kerzen genutzt, die zum Stichtag bereits ABGESCHLOSSEN waren. "
             "Alles danach dient als Realitäts-Check.",
    )
    now_utc = pd.Timestamp(datetime.now(timezone.utc))
    if eval_mode.startswith("🔴"):
        cutoff_dt = now_utc
    elif eval_mode.startswith("⏪"):
        c1, c2 = st.columns(2)
        days_ago = c1.number_input("Tage zurück", 0, 1800, 14, 1)
        hours_ago = c2.number_input("Stunden zurück", 0, 23, 0, 1)
        cutoff_dt = now_utc - timedelta(days=int(days_ago), hours=int(hours_ago))
    else:
        c1, c2 = st.columns(2)
        custom_d = c1.date_input("Prüf-Datum", value=(now_utc - timedelta(days=14)).date())
        custom_t = c2.time_input("Uhrzeit (UTC)", value=dt_time(0, 0), step=3600)
        cutoff_dt = pd.Timestamp(datetime.combine(custom_d, custom_t)).tz_localize("UTC")
    st.caption(f"📌 **Aktiver Stichtag:** `{cutoff_dt.strftime('%d.%m.%Y %H:%M UTC')}`")

    st.markdown("---")
    st.header("⚙️ 2. Markt & Datenfenster")
    market_type = st.radio("Asset-Klasse:", ["🪙 Krypto (Kraken)", "📈 Aktien & Indizes (Yahoo)"])
    is_stock = market_type.startswith("📈")
    if is_stock:
        preset = st.selectbox("Aktie / Index wählen", ALL_STOCKS)
        custom = st.text_input("Oder eigener Ticker (z. B. BMW.DE, SPY, EURUSD=X)", "").strip().upper()
        selected_asset = custom or preset
    else:
        selected_asset = st.selectbox("Coin wählen", ALL_COINS)

    tf_list = list(data.TF_CONFIG)
    tf_choice = st.selectbox("Timeframe", tf_list, index=tf_list.index("1d"))
    tf_def = data.TF_DEFAULTS[tf_choice]
    # Jeder Timeframe hat eigene Standardwerte; beim Wechsel des Timeframes werden sie geladen.
    tf_keys = {k: f"{k}_{tf_choice}" for k in ("lookback", "min_p", "max_p", "threshold")}
    lookback_bars = st.slider(
        "Analyse-Fenster (Kerzen)", 60, 720, tf_def["lookback"], 20, key=tf_keys["lookback"],
        help="Der Bartels-Test braucht mindestens 3 volle Durchläufe eines Zyklus; 6–10 sind besser. "
             "Kraken liefert höchstens 720 Kerzen.",
    )

    st.markdown("---")
    st.subheader("🔬 3. Goertzel & Bartels-Filter")
    min_period = st.number_input("Min. Zykluslänge (Kerzen)", 6, 30, tf_def["min_p"], 1, key=tf_keys["min_p"])
    max_period = st.number_input("Max. Zykluslänge (Kerzen)", 20, 120, tf_def["max_p"], 5, key=tf_keys["max_p"])
    bartels_threshold = st.slider(
        "Min. Bartels-Echtheit (%)", 50, 99, tf_def["threshold"], 1, key=tf_keys["threshold"],
        help="Gilt für den KORRIGIERTEN Wert: berücksichtigt, dass viele Perioden gleichzeitig "
             "getestet werden. Richtwerte (Simulation): 75 % ≈ 4 %, 65 % ≈ 7 %, 50 % ≈ 14 % Fehlalarme "
             "bei reinem Zufall.",
    )
    if st.button(f"↺ Standardwerte für {tf_choice}", use_container_width=True):
        for k in tf_keys.values():
            st.session_state.pop(k, None)
        st.rerun()
    st.caption(f"Standard {tf_choice}: Fenster {tf_def['lookback']}, Zyklen {tf_def['min_p']}–{tf_def['max_p']} "
               f"Kerzen, Schwelle {tf_def['threshold']} %.")
    max_composite_cycles = st.slider("Max. kombinierte echte Zyklen", 1, 4, 2, 1)
    hp_choice = st.select_slider(
        "HP-Filter Glättung (λ)", options=["Auto", 100, 400, 1600, 6400, 14400, 129600], value="Auto",
        help="Auto wählt λ so, dass der längste gesuchte Zyklus nicht weggefiltert wird.",
    )
    hp_lambda = None if hp_choice == "Auto" else float(hp_choice)
    lam_eff = dsp.auto_hp_lambda(max_period) if hp_lambda is None else hp_lambda
    gain_max = dsp.hp_gain(max_period, lam_eff)
    st.caption(f"λ = {lam_eff:,.0f} → vom {int(max_period)}er-Zyklus bleiben {gain_max*100:.0f} % der Amplitude.")
    if gain_max < 0.5:
        st.warning("λ ist zu klein für die maximale Zykluslänge: lange Zyklen werden größtenteils weggefiltert.")
    forecast_bars = st.slider("Projektions-Horizont (Kerzen)", 10, 60, 25, 5)
    n_surrogates = st.select_slider("Zufallsvergleich (Simulationen)", options=[0, 50, 100, 200], value=100,
                                    help="0 = aus. Mischt die Renditen und prüft, wie oft Zufall einen "
                                         "ebenso 'echten' Zyklus erzeugt.")
    st.button("🔄 Analyse aktualisieren", use_container_width=True)

# ----------------- Daten -----------------
with st.spinner(f"Lade {selected_asset} ({tf_choice}) ..."):
    try:
        df_raw = fetch_candles(selected_asset, tf_choice, is_stock)
    except data.DataError as exc:
        st.error(f"❌ {exc}")
        st.stop()

df_known = data.complete_until(df_raw, cutoff_dt)
df_after = df_raw[(df_raw["BarEnd"] > cutoff_dt) & (df_raw["BarEnd"] <= now_utc)]

if len(df_known) < 35:
    st.error(
        f"Nur {len(df_known)} abgeschlossene Kerzen für `{selected_asset}` ({tf_choice}) vor dem Stichtag "
        f"(mind. 35 nötig). Tipp: Yahoo liefert für 1m nur 7 Tage, Kraken max. 720 Kerzen "
        f"(bei 1M also nur ca. 24 Monate)."
    )
    st.stop()

eff_lookback = min(lookback_bars, len(df_known))
df_analysis = df_known.iloc[-eff_lookback:]
prices = df_analysis["Close"].values.astype(float)
N = len(prices)
last_ts = df_analysis.index[-1]

scanner_res = dsp.run_cycle_scanner(prices, min_period, max_period, hp_lamb=hp_lambda,
                                    bartels_min=bartels_threshold, max_comp=max_composite_cycles)
proj_price, comp_wave, wave_dict = dsp.project_genuine_cycles(prices, scanner_res, forecast_bars)
dom = dsp.dominant_cycle(scanner_res)
active_dom_p, active_bartels = dom["Periode"], dom["Bartels (%)"]
crsi_vals, crsi_up, crsi_low, crsi_len = dsp.compute_cyclic_rsi(prices, active_dom_p)
zone_now = dsp.crsi_zone(crsi_vals[-1], crsi_low[-1], crsi_up[-1])

surr_p = None
if n_surrogates:
    with st.spinner("Zufallsvergleich läuft ..."):
        surr_p = cached_surrogate_p(tuple(prices), min_period, max_period, hp_lambda, n_surrogates)

time_diffs = df_analysis.index.to_series().diff().dropna()
time_step = time_diffs.median() if len(time_diffs) else timedelta(hours=data.TF_CONFIG[tf_choice]["hours"])
future_times = [last_ts + time_step * (k + 1) for k in range(forecast_bars)]
all_times = list(df_analysis.index) + future_times

n_overlap = min(forecast_bars, len(df_after))
replay_dir_hit = replay_corr = None
if n_overlap >= 2:
    real_ov = df_after["Close"].values[:n_overlap]
    pred_ov = proj_price[N:N + n_overlap]
    replay_dir_hit = float(np.mean(np.sign(real_ov - prices[-1]) == np.sign(pred_ov - prices[-1]))) * 100.0
    replay_corr = float(np.corrcoef(real_ov, pred_ov)[0, 1]) * 100.0 \
        if np.std(real_ov) > 1e-12 and np.std(pred_ov) > 1e-12 else 0.0

# Schlüssel für Ergebnisse, die per Button berechnet und in session_state gehalten werden
run_key = (selected_asset, tf_choice, is_stock, str(cutoff_dt.floor("h")), eff_lookback, min_period,
           max_period, bartels_threshold, max_composite_cycles, hp_choice)

tab_main, tab_stab, tab_bt, tab_scan, tab_spec = st.tabs([
    "📈 Chart, Zykluswelle & cRSI", "🧭 Stabilität", "📊 Backtest", "🌐 Multi-Asset-Scanner", "🔬 Spektrum",
])

# ================= TAB 1 =================
with tab_main:
    if scanner_res["has_genuine_cycle"]:
        st.success(
            f"✅ **Signifikanter Zyklus ({selected_asset}, {tf_choice}):** {int(active_dom_p)} Kerzen, "
            f"**{active_bartels:.1f} %** Bartels-Echtheit (korrigiert für {scanner_res['k_eff']:.0f} getestete Frequenzen)."
        )
    else:
        st.error(
            f"⛔ **Kein signifikanter Zyklus (Rauschen).** Bester Kandidat: {int(active_dom_p)} Kerzen mit "
            f"{active_bartels:.1f} % korrigierter Echtheit (Limit {bartels_threshold} %)."
        )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🔬 Bartels (korrigiert)", f"{active_bartels:.1f} %", f"roh {dom['Bartels roh (%)']:.1f} %",
              delta_color="off")
    c2.metric("🎯 Dominanter Zyklus", f"{int(active_dom_p)} Kerzen", f"Fenster: {N} Kerzen", delta_color="off")
    if surr_p is not None:
        c3.metric("🎲 Zufallsvergleich", f"p = {surr_p:.2f}",
                  "unwahrscheinlich Zufall" if surr_p <= 0.05 else "mit Zufall vereinbar",
                  delta_color="normal" if surr_p <= 0.05 else "inverse")
    else:
        c3.metric("🎲 Zufallsvergleich", "aus")
    c4.metric(f"⚡ cRSI ({crsi_len})", f"{crsi_vals[-1]:.1f}", ZONE_LABEL[zone_now], delta_color="off")
    if replay_dir_hit is not None:
        c5.metric(f"Replay-Treffer ({n_overlap}b)", f"{replay_dir_hit:.1f} %", f"Korrelation {replay_corr:.1f} %",
                  delta_color="off")
    else:
        c5.metric("Letzte Kerze", last_ts.strftime("%d.%m.%Y %H:%M"), f"Kurs {prices[-1]:,.4g}", delta_color="off")

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.52, 0.24, 0.24],
        subplot_titles=(
            f"{selected_asset} ({tf_choice}) – Kurs & Goertzel-Projektion",
            "Goertzel-Summenwelle (% Abweichung vom HP-Trend)",
            f"Dynamischer cRSI (Länge {crsi_len}, an {int(active_dom_p)}b-Zyklus angepasst)",
        ),
    )
    fig.add_trace(go.Scatter(x=df_analysis.index, y=prices, mode="lines", name="Bekannter Kurs",
                             line=dict(color="#d1d4dc", width=2)), row=1, col=1)
    if len(df_after):
        fig.add_trace(go.Scatter(x=[last_ts] + list(df_after.index),
                                 y=[prices[-1]] + list(df_after["Close"].values),
                                 mode="lines+markers", name="⚪ Realer Kurs nach Stichtag",
                                 line=dict(color="#ffffff", width=2.5), marker=dict(size=4)), row=1, col=1)
    genuine = scanner_res["has_genuine_cycle"]
    proj_color, proj_dash = ("#089981", "solid") if genuine else ("#6b7280", "dot")
    fig.add_trace(go.Scatter(x=[last_ts] + future_times, y=[prices[-1]] + list(proj_price[N:]), mode="lines",
                             name="🔮 Projektion (signifikant)" if genuine else "⚠️ Projektion (nur Rauschen)",
                             line=dict(color=proj_color, width=3, dash=proj_dash)), row=1, col=1)
    fig.add_trace(go.Scatter(x=all_times[:N], y=comp_wave[:N], mode="lines", name="Zykluswelle (Historie)",
                             line=dict(color="#3b82f6", width=1.8)), row=2, col=1)
    fig.add_trace(go.Scatter(x=all_times[N - 1:], y=comp_wave[N - 1:], mode="lines", name="Zykluswelle (Zukunft)",
                             line=dict(color=proj_color, width=2.5, dash=proj_dash)), row=2, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="#4b5563", row=2, col=1)
    fig.add_trace(go.Scatter(x=df_analysis.index, y=crsi_vals, mode="lines", name="cRSI",
                             line=dict(color="#f59e0b", width=2)), row=3, col=1)
    fig.add_trace(go.Scatter(x=df_analysis.index, y=crsi_up, mode="lines", name="Überkauft (85 %)",
                             line=dict(color="#f23645", width=1, dash="dot")), row=3, col=1)
    fig.add_trace(go.Scatter(x=df_analysis.index, y=crsi_low, mode="lines", name="Überverkauft (15 %)",
                             line=dict(color="#089981", width=1, dash="dot")), row=3, col=1)
    for r in (1, 2, 3):
        fig.add_vline(x=last_ts.timestamp() * 1000, line_width=1.5, line_dash="dash", line_color="#f23645",
                      row=r, col=1)
    fig.update_layout(template="plotly_dark", height=760, margin=dict(l=20, r=20, t=50, b=20),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig, use_container_width=True)

# ================= TAB: STABILITÄT =================
with tab_stab:
    st.subheader(f"🧭 Stabilität über Analyse-Fenster ({selected_asset}, {tf_choice})")
    st.caption(
        "Der Scanner läuft für mehrere Fensterlängen, jeweils bis zur letzten Kerze vor dem Stichtag. "
        "Ein belastbarer Zyklus taucht in den meisten Fenstern mit ähnlicher Länge auf. "
        "Erscheint er nur in einem einzelnen Fenster, ist er wahrscheinlich Zufall."
    )
    n_hist = len(df_known)
    max_win_possible = max(60, min(720, n_hist))
    w1, w2 = st.columns([3, 1])
    win_hi = min(int(lookback_bars), int(max_win_possible))
    win_lo = min(max(60, int(round(win_hi / 3 / 10)) * 10), win_hi)
    win_range = w1.slider("Fensterbereich (Kerzen)", 60, int(max_win_possible), (win_lo, win_hi), 10)
    win_step = w2.select_slider("Schritt", options=[20, 40, 60, 80], value=40)
    windows = dsp.default_windows(n_hist, win_range[0], win_range[1], win_step)

    if len(windows) < 2:
        st.warning(f"Zu wenig Historie ({n_hist} abgeschlossene Kerzen) für einen Vergleich mehrerer Fenster.")
    else:
        with st.spinner(f"Rechne {len(windows)} Fenster ..."):
            heat_df, robust_df = cached_stability(tuple(df_known["Close"].values.astype(float)), tuple(windows),
                                                  min_period, max_period, hp_lambda, bartels_threshold)

        if len(robust_df):
            best = robust_df.iloc[0]
            msg = (f"Stabilster Zyklus: **{best['Periode (Median)']:.0f} Kerzen** (Spanne {best['Spanne']}), "
                   f"signifikant in **{best['Bestätigt']}** Fenstern, Ø Bartels {best['Bartels Ø (%)']:.1f} %.")
            {"🟢": st.success, "🟡": st.warning}.get(best["Urteil"][0], st.error)(f"{best['Urteil']} – {msg}")
            dom_p = float(active_dom_p)
            match = robust_df[(robust_df["Periode (Median)"] - dom_p).abs() / dom_p <= 0.12]
            if scanner_res["has_genuine_cycle"]:
                if len(match):
                    st.caption(f"Der aktuelle dominante Zyklus ({int(dom_p)}b, Fenster {N}) wird in "
                               f"{match.iloc[0]['Bestätigt']} Fenstern bestätigt ({match.iloc[0]['Urteil']}).")
                else:
                    st.caption(f"⚠️ Der aktuelle dominante Zyklus ({int(dom_p)}b, Fenster {N}) "
                               "taucht in den anderen Fenstern nicht auf.")
        else:
            st.error("⛔ In keinem Fenster wurde ein signifikanter Zyklus gefunden.")

        fig_h = go.Figure(go.Heatmap(
            x=[str(w) for w in heat_df.columns], y=heat_df.index, z=heat_df.values,
            zmin=0, zmax=100, colorscale=[[0, "#111827"], [bartels_threshold / 100 - 1e-6, "#374151"],
                                          [bartels_threshold / 100, "#0e7c66"], [1, "#22c55e"]],
            colorbar=dict(title="Bartels %"),
            hovertemplate="Fenster %{x}<br>Periode %{y}<br>Bartels %{z:.1f} %<extra></extra>",
        ))
        if str(N) in [str(w) for w in heat_df.columns]:
            fig_h.add_vline(x=str(N), line_dash="dash", line_color="#f23645")
        fig_h.update_layout(template="plotly_dark", height=480, margin=dict(l=20, r=20, t=30, b=20),
                            xaxis_title="Analyse-Fenster (Kerzen)", yaxis_title="Zykluslänge (Kerzen)")
        st.plotly_chart(fig_h, use_container_width=True)
        st.caption(f"Grün = korrigierte Bartels-Echtheit über der Schwelle ({bartels_threshold} %). "
                   "Ein robuster Zyklus bildet ein waagerechtes grünes Band. "
                   "Leere Felder: Periode im Fenster nicht testbar (zu wenige Durchläufe).")

        if len(robust_df):
            st.dataframe(robust_df.drop(columns=["Anteil"]), use_container_width=True, hide_index=True,
                         column_config={"Periode (Median)": st.column_config.NumberColumn(format="%.0f")})

# ================= TAB 2 =================
with tab_bt:
    st.subheader(f"📊 Walk-forward-Backtest ({selected_asset}, {tf_choice})")
    st.caption("Nur Kerzen bis zum aktiven Stichtag. An jedem Prüfpunkt werden ausschließlich die Daten davor genutzt.")
    b1, b2, b3 = st.columns([1, 1, 2])
    bt_horizon = b1.slider("Prüf-Horizont (Kerzen)", 3, 25, 8, 1)
    bt_n = b2.select_slider("Anzahl Stichtage", options=[20, 40, 60, 100, 150, 200], value=60)
    b3.write("")
    if b3.button("🧪 Backtest starten", type="primary", use_container_width=True):
        with st.spinner(f"Berechne {bt_n} historische Stichtage ..."):
            bt_df = backtest.run_backtest(df_known, eff_lookback, bt_horizon, min_period, max_period,
                                          hp_lambda, bartels_threshold, max_composite_cycles, n_tests=bt_n)
        st.session_state["bt"] = {"key": run_key + (bt_horizon, bt_n), "df": bt_df}

    bt_state = st.session_state.get("bt")
    if bt_state and bt_state["key"][:len(run_key)] != run_key:
        st.info("Die Einstellungen haben sich geändert. Bitte den Backtest neu starten.")
    elif bt_state and bt_state["df"] is None:
        st.warning("Zu wenig Historie für einen Backtest mit diesen Einstellungen.")
    elif bt_state:
        bt_df = bt_state["df"]
        n = len(bt_df)
        hits = int(bt_df["_hit"].sum())
        lo, hi = backtest.wilson_interval(hits, n)
        gen = bt_df[bt_df["_genuine"]]
        gen_hits = int(gen["_hit"].sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Zyklus-Richtung (alle)", f"{hits / n * 100:.1f} %",
                  f"95-%-KI {lo:.0f}–{hi:.0f} %, p = {backtest.binom_p_two_sided(hits, n):.2f}", delta_color="off")
        if len(gen):
            glo, ghi = backtest.wilson_interval(gen_hits, len(gen))
            m2.metric(f"Nur signifikante Zyklen ({len(gen)})", f"{gen_hits / len(gen) * 100:.1f} %",
                      f"95-%-KI {glo:.0f}–{ghi:.0f} %", delta_color="off")
        else:
            m2.metric("Nur signifikante Zyklen", "–", "keine Signale", delta_color="off")
        m3.metric("Vergleich: Immer Long", f"{bt_df['_long_hit'].mean() * 100:.1f} %")
        m4.metric("Vergleich: Momentum", f"{bt_df['_mom_hit'].mean() * 100:.1f} %")
        if lo <= 50 <= hi:
            st.caption("ℹ️ Das Konfidenzintervall enthält 50 %: Das Ergebnis ist statistisch nicht von Münzwurf "
                       "zu unterscheiden. Mehr Stichtage oder längere Historie helfen.")
        st.dataframe(bt_df.drop(columns=[c for c in bt_df.columns if c.startswith("_")]),
                     use_container_width=True, hide_index=True)

# ================= TAB 3 =================
with tab_scan:
    universe = ALL_STOCKS if is_stock else ALL_COINS
    st.subheader(f"🌐 Multi-Asset-Scanner ({'Aktien/Indizes' if is_stock else 'Krypto'} – {tf_choice})")
    s1, s2 = st.columns([1, 2])
    num_scan = s1.slider("Anzahl Assets", 5, len(universe), min(15, len(universe)), 5)
    s2.write("")
    if s2.button("🚀 Assets scannen", type="primary", use_container_width=True):
        rows, failed = [], []
        prog = st.progress(0.0)
        for i, sym in enumerate(universe[:num_scan]):
            prog.progress(i / num_scan, text=f"Scanne {sym} ({i + 1}/{num_scan}) ...")
            try:
                dfc = data.complete_until(fetch_candles(sym, tf_choice, is_stock), cutoff_dt)
            except data.DataError:
                failed.append(sym)
                continue
            if len(dfc) < 35:
                failed.append(sym)
                continue
            p_arr = dfc["Close"].values[-min(lookback_bars, len(dfc)):].astype(float)
            res_c = dsp.run_cycle_scanner(p_arr, min_period, max_period, hp_lambda, bartels_threshold,
                                          max_composite_cycles)
            _, cw, _ = dsp.project_genuine_cycles(p_arr, res_c, 10)
            top_c = dsp.dominant_cycle(res_c)
            crsi_c, up_c, low_c, _ = dsp.compute_cyclic_rsi(p_arr, top_c["Periode"])
            rows.append({
                "Asset": sym,
                "Bartels (%)": top_c["Bartels (%)"],
                "Status": "✅ Signifikant" if res_c["has_genuine_cycle"] else "⛔ Rauschen",
                "Dom. Periode": f"{int(top_c['Periode'])} Bars",
                "Zyklus-Richtung (+5b)": "▲ Long" if cw[len(p_arr) + 4] > cw[len(p_arr) - 1] else "▼ Short",
                "cRSI": round(float(crsi_c[-1]), 1),
                "cRSI Zone": ZONE_ICON[dsp.crsi_zone(crsi_c[-1], low_c[-1], up_c[-1])],
            })
        prog.empty()
        scan_df = pd.DataFrame(rows).sort_values("Bartels (%)", ascending=False) if rows else None
        st.session_state["scan"] = {"key": run_key, "df": scan_df, "failed": failed}

    scan_state = st.session_state.get("scan")
    if scan_state and scan_state["key"] != run_key:
        st.info("Die Einstellungen haben sich geändert. Bitte den Scan neu starten.")
    elif scan_state:
        if scan_state["df"] is not None:
            st.dataframe(scan_state["df"], use_container_width=True, hide_index=True, column_config={
                "Bartels (%)": st.column_config.ProgressColumn("Bartels (korrigiert)", format="%.1f %%",
                                                               min_value=0, max_value=100)})
        if scan_state["failed"]:
            st.caption("Keine/zu wenige Daten: " + ", ".join(scan_state["failed"]))

# ================= TAB 4 =================
with tab_spec:
    st.subheader("🔬 Goertzel-Amplitude & Bartels-Echtheit je Zykluslänge")
    sdf = scanner_res["spec_df"]
    fig_s = make_subplots(specs=[[{"secondary_y": True}]])
    fig_s.add_trace(go.Bar(x=sdf["Periode"], y=sdf["Bartels roh (%)"], name="Bartels roh (%)",
                           marker_color="#374151", opacity=0.6), secondary_y=False)
    fig_s.add_trace(go.Bar(x=sdf["Periode"], y=sdf["Bartels (%)"], name="Bartels korrigiert (%)",
                           marker_color=["#089981" if b >= bartels_threshold else "#6b7280" for b in sdf["Bartels (%)"]]),
                    secondary_y=False)
    fig_s.add_trace(go.Scatter(x=sdf["Periode"], y=sdf["Amplitude"] * 100.0, name="Goertzel-Amplitude (%)",
                               line=dict(color="#f59e0b", width=2)), secondary_y=True)
    fig_s.add_hline(y=bartels_threshold, line_dash="dash", line_color="#f23645", secondary_y=False)
    fig_s.update_layout(template="plotly_dark", height=420, barmode="overlay", margin=dict(l=20, r=20, t=30, b=20))
    fig_s.update_yaxes(title_text="Bartels-Echtheit (%)", range=[0, 105], secondary_y=False)
    fig_s.update_yaxes(title_text="Zyklus-Amplitude (%)", secondary_y=True)
    st.plotly_chart(fig_s, use_container_width=True)
    st.caption(
        f"HP-λ = {scanner_res['hp_lambda']:,.0f} · getestete Perioden {scanner_res['period_range'][0]}–"
        f"{scanner_res['period_range'][1]} · Korrekturfaktor (eff. unabhängige Frequenzen) ≈ {scanner_res['k_eff']:.1f}. "
        "Grau = unkorrigierter Einzelwert, farbig = korrigiert."
    )
