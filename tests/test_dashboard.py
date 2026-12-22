"""End-to-end and numerical checks. No network: Yahoo Finance is replaced with synthetic bars.

Run with: python3 -m unittest discover tests
"""

import pathlib
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import BARS_PER_YEAR, INTERVAL_MAPPING  # noqa: E402
from indicators import rsi  # noqa: E402
from spectral import band_power, power_spectral_density, stft_spectrogram  # noqa: E402
from stats import fit_regime_hmm, returns_distribution, rolling_sharpe  # noqa: E402

LAST_DAY = "2026-12-18"
APP = str(ROOT / "stock_dashboard.py")


def bars(interval, n=120):
    """Synthetic bars indexed the way yfinance indexes them: dates without a timezone, times in UTC."""
    if interval in ("1m", "5m", "1h"):
        index = pd.date_range(end=f"{LAST_DAY} 21:00", periods=n, freq=interval.replace("m", "min"), tz="UTC")
    else:
        index = pd.date_range(end=LAST_DAY, periods=n, freq={"1d": "B", "1wk": "W-FRI", "1mo": "MS"}[interval])
    close = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0.0005, 0.01, n)))
    return pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1000}, index=index
    )


def open_app(n=120):
    """Run the app against `n` synthetic bars. Returns the app and the live patch on Yahoo Finance."""
    st.cache_data.clear()
    download = patch("yfinance.download", side_effect=lambda ticker, period, interval, **_: bars(interval, n))
    return AppTest.from_file(APP, default_timeout=30), download


class App(unittest.TestCase):
    def test_every_window_renders_without_errors(self):
        app, download = open_app()
        with download:
            app.run()
            for window in INTERVAL_MAPPING:
                app.sidebar.selectbox[0].set_value(window).run()
                self.assertFalse(app.exception, window)
                self.assertFalse(app.error, window)
                self.assertGreater(len(app.get("plotly_chart")), 8, window)

    def test_a_price_that_never_moves_does_not_crash_the_app(self):
        app, _ = open_app()

        def flat(ticker, period, interval, **_):
            frame = bars(interval)
            frame[["Open", "High", "Low", "Close"]] = 5.0
            return frame

        with patch("yfinance.download", side_effect=flat):
            app.run()
            for box in app.sidebar.checkbox:
                box.check()
            app.run()
        self.assertFalse(app.exception)

    def test_every_panel_renders_including_regimes(self):
        app, download = open_app()
        with download:
            app.run()
            for box in app.sidebar.checkbox:
                box.check()
            app.sidebar.selectbox[1].set_value("Line")
            app.sidebar.multiselect[0].set_value(["SMA", "EMA", "Bollinger Bands"])
            app.run()
        self.assertFalse(app.exception)

    def test_few_bars_never_crash_the_app(self):
        for n in (1, 2, 3, 4, 5, 7, 8, 9, 20, 63, 64):
            with self.subTest(bars=n):
                app, download = open_app(n)
                with download:
                    app.run()
                    app.sidebar.button[0].click().run()
                self.assertFalse(app.exception)

    def test_changing_a_setting_keeps_the_results(self):
        app, download = open_app()
        with download:
            app.run()
            app.sidebar.button[0].click().run()
            before = len(app.get("plotly_chart"))
            app.sidebar.checkbox[0].uncheck().run()
        self.assertEqual(len(app.get("plotly_chart")), before - 1)

    def test_update_fetches_fresh_data(self):
        app, download = open_app()
        with download as fetch:
            app.run()
            app.sidebar.checkbox[0].uncheck().run()
            calls = fetch.call_count
            app.sidebar.button[0].click().run()
            self.assertGreater(fetch.call_count, calls)

    def test_no_data_is_explained(self):
        app, _ = open_app()
        with patch("yfinance.download", return_value=pd.DataFrame()):
            app.run()
        self.assertFalse(app.exception)
        self.assertIn("No data found", app.error[0].value)

    def last_time(self, window):
        app, download = open_app()
        with download:
            app.run()
            app.sidebar.selectbox[0].set_value(window).run()
            app.sidebar.button[0].click().run()
        return pd.Timestamp(app.dataframe[0].value["Datetime"].iloc[-1])

    def test_a_daily_bar_keeps_its_date(self):
        self.assertEqual(self.last_time("3mo").strftime("%Y-%m-%d %H:%M"), f"{LAST_DAY} 00:00")

    def test_an_intraday_bar_shows_new_york_time(self):
        self.assertEqual(self.last_time("5d").tz_convert("US/Eastern").strftime("%H:%M"), "16:00")


class Numbers(unittest.TestCase):
    def test_every_window_has_an_annualisation(self):
        self.assertEqual(set(INTERVAL_MAPPING.values()), set(BARS_PER_YEAR))

    def test_sharpe_agrees_across_sampling_intervals(self):
        """One strategy, measured daily and weekly, has roughly one annualised Sharpe ratio."""
        returns = np.random.default_rng(1).normal(0.001, 0.01, 252 * 200)
        close = pd.Series(100 * np.exp(np.cumsum(returns)))
        weekly = close.iloc[::5]
        daily_sr = rolling_sharpe(close, BARS_PER_YEAR["1d"], window=len(close) - 1).iloc[-1]
        weekly_sr = rolling_sharpe(weekly, BARS_PER_YEAR["1wk"], window=len(weekly) - 1).iloc[-1]
        self.assertAlmostEqual(daily_sr, 0.1 * np.sqrt(252), delta=0.15)
        self.assertAlmostEqual(weekly_sr, daily_sr, delta=0.1)

    def test_rsi_limits(self):
        rising, falling, flat = (pd.Series(v, dtype=float) for v in (range(1, 40), range(40, 1, -1), [5] * 40))
        self.assertEqual(rsi(rising).iloc[-1], 100)
        self.assertEqual(rsi(falling).iloc[-1], 0)
        self.assertEqual(rsi(flat).iloc[-1], 50)
        self.assertTrue(rsi(rising).iloc[1:].between(0, 100).all())

    def test_band_power_finds_a_sine_in_its_own_band(self):
        psd = power_spectral_density(pd.Series(np.sin(2 * np.pi * 0.1 * np.arange(1024))))
        self.assertAlmostEqual(band_power(psd, 0.05, 0.15), 0.5, delta=0.02)
        self.assertLess(band_power(psd, 0.2, 0.5), 1e-3)
        self.assertAlmostEqual(psd.peak_freqs[0], 0.1, delta=0.01)

    def test_spectrogram_handles_any_length(self):
        for n in range(1, 200):
            result = stft_spectrogram(pd.Series(np.random.default_rng(n).normal(size=n)))
            self.assertEqual(result.power_db.shape, (result.freqs.size, result.times.size), n)

    def test_returns_distribution_tells_normal_from_heavy_tailed(self):
        rng = np.random.default_rng(3)
        normal, heavy = (
            returns_distribution(pd.Series(100 * np.exp(np.cumsum(0.01 * r))))
            for r in (rng.normal(size=2000), rng.standard_t(2, size=2000))
        )
        self.assertGreater(normal.ks_pvalue, 0.05)
        self.assertLess(heavy.ks_pvalue, 1e-6)
        self.assertAlmostEqual(normal.sigma, 0.01, delta=0.001)

    def test_regimes_separate_a_calm_rise_from_a_volatile_fall(self):
        rng = np.random.default_rng(2)
        returns = np.concatenate([rng.normal(0.01, 0.002, 200), rng.normal(-0.02, 0.01, 200)])
        regime = fit_regime_hmm(pd.Series(100 * np.exp(np.cumsum(returns))), n_states=2)
        bear = regime.states == regime.ordering[0]
        self.assertLess(bear[:195].mean(), 0.05)
        self.assertGreater(bear[205:].mean(), 0.95)
        np.testing.assert_allclose(np.sort(regime.means), [-0.02, 0.01], atol=0.003)
        np.testing.assert_allclose(np.sort(np.sqrt(regime.variances)), [0.002, 0.01], rtol=0.3)


if __name__ == "__main__":
    unittest.main()
