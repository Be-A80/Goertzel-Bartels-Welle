import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

from cycles import dsp


def test_hp_filter_matches_textbook_solution():
    rng = np.random.default_rng(0)
    y = np.log(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 150))))
    n, lam = len(y), 1600.0
    D = np.zeros((n - 2, n))
    for i in range(n - 2):
        D[i, i:i + 3] = [1, -2, 1]
    expected = np.linalg.solve(np.eye(n) + lam * D.T @ D, y)
    trend, cycle = dsp.hp_filter_detrend(np.exp(y), lam)
    np.testing.assert_allclose(trend, expected, atol=1e-9)
    np.testing.assert_allclose(trend + cycle, y, atol=1e-12)


def test_hp_trend_does_not_collapse_at_the_edge():
    """Regressionstest: Mit spdiags fiel der Trend am Rand Richtung 0."""
    t = np.arange(200)
    prices = 100 * np.exp(0.05 * np.sin(2 * np.pi * t / 23))
    trend, _ = dsp.hp_filter_detrend(prices, 1600)
    assert np.all(np.abs(trend[-5:] - np.log(100)) < 0.05)


def test_auto_lambda_keeps_longest_cycle():
    lam = dsp.auto_hp_lambda(60)
    assert dsp.hp_gain(60, lam) > 0.9
    assert dsp.hp_gain(120, lam) == pytest.approx(0.5, abs=1e-9)


def test_goertzel_amplitude_and_phase():
    t = np.arange(-199, 1)  # t=0 = letzte Kerze
    for period, amp, phase in [(23.0, 0.7, 0.9), (17.0, 1.3, -2.0)]:
        x = amp * np.cos(2 * np.pi / period * t + phase)
        a, ph, _ = dsp.goertzel_single_period(x, period)
        assert a == pytest.approx(amp, rel=0.02)
        assert np.angle(np.exp(1j * (ph - phase))) == pytest.approx(0, abs=0.05)


def test_bartels_pure_sine_is_genuine_and_noise_is_not_systematically():
    t = np.arange(240)
    pct, M, p = dsp.bartels_test(np.sin(2 * np.pi * t / 20), 20.0)
    assert pct > 99 and M == 12
    rng = np.random.default_rng(1)
    ps = np.array([dsp.bartels_test(rng.normal(size=240), 20.0)[2] for _ in range(2000)])
    # Unter Rauschen ist p ~ gleichverteilt: ca. 25 % liegen unter 0.25
    assert 0.18 < np.mean(ps < 0.25) < 0.32


def test_scanner_rarely_finds_cycles_in_random_walks():
    rng = np.random.default_rng(3)
    hits = sum(
        dsp.run_cycle_scanner(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 200))), 10, 60, None, 75, 2)["has_genuine_cycle"]
        for _ in range(100)
    )
    assert hits <= 10


def test_scanner_finds_and_projects_noisy_cycle():
    rng = np.random.default_rng(4)
    t = np.arange(230)
    log_p = np.cumsum(rng.normal(0, 0.008, 230)) + 0.05 * np.sin(2 * np.pi * t / 23 + 0.4)
    px = 100 * np.exp(log_p)
    res = dsp.run_cycle_scanner(px[:200], 10, 60, None, 75, 2)
    assert res["has_genuine_cycle"]
    assert abs(res["genuine_cycles"][0]["Periode"] - 23) <= 1
    _, wave, _ = dsp.project_genuine_cycles(px[:200], res, 30)
    true_wave = 5 * np.sin(2 * np.pi * t[200:] / 23 + 0.4)
    assert np.corrcoef(wave[200:], true_wave)[0, 1] > 0.8


def test_surrogate_pvalue_separates_cycle_from_noise():
    rng = np.random.default_rng(5)
    t = np.arange(200)
    cyc = 100 * np.exp(np.cumsum(rng.normal(0, 0.008, 200)) + 0.05 * np.sin(2 * np.pi * t / 23))
    assert dsp.surrogate_pvalue(cyc, 10, 60, n_surrogates=60) < 0.05
    noise = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 200)))
    assert dsp.surrogate_pvalue(noise, 10, 60, n_surrogates=60) > 0.05


def test_crsi_bands_have_no_backfill():
    rng = np.random.default_rng(6)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 100)))
    crsi, up, low, length = dsp.compute_cyclic_rsi(px, 20)
    assert length == 10
    assert np.isnan(up[0]) and np.isnan(low[0])
    assert np.all((crsi >= 0) & (crsi <= 100))
    assert dsp.crsi_zone(50, np.nan, np.nan) == "neutral"


def test_stability_scan_marks_real_cycle_robust_and_noise_not():
    rng = np.random.default_rng(10)
    t = np.arange(400)
    cyc = 100 * np.exp(np.cumsum(rng.normal(0, 0.008, 400)) + 0.05 * np.sin(2 * np.pi * t / 23))
    windows = dsp.default_windows(len(cyc))
    assert windows == [120, 160, 200, 240, 280, 320, 360, 400]
    heat, robust = dsp.stability_scan(cyc, windows, 10, 60)
    assert list(heat.columns) == windows
    top = robust.iloc[0]
    assert abs(top["Periode (Median)"] - 23) <= 2
    assert top["Urteil"] == "🟢 robust"

    hits = 0
    for _ in range(20):
        noise = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 400)))
        _, r = dsp.stability_scan(noise, windows, 10, 60)
        hits += bool(len(r)) and (r["Urteil"] == "🟢 robust").any()
    assert hits <= 2


def test_default_windows_respects_history():
    assert dsp.default_windows(150) == [120]
    assert dsp.default_windows(100) == [100]
    assert dsp.default_windows(20) == []
