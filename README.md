# Real-Time Stock Dashboard

This started as a toy for my grandmother, who loves investing. It showed a price
and a chart.

![The first version, August 2024](Example.png)

Look at what trading indicators actually compute, though, and they turn out to be
signal processing under other names. A moving average is a low-pass filter. MACD is
a band-pass filter. A Bollinger Band is a rough outlier test. People who study brain
signals use the same mathematics every day.

So the toy grew into this: every indicator written from scratch, side by side with
the spectral tools used on EEG.

![The dashboard today, on simulated prices](Dashboard.png)

<sub>The dashboard today, shown here with simulated prices. The shading marks regimes found by a hidden Markov model.</sub>

## Run it

```bash
git clone https://github.com/peterajhgraham/real-time-stock-dashboard.git
cd real-time-stock-dashboard
python3 -m pip install -r requirements.txt
python3 -m streamlit run stock_dashboard.py
```

Type any Yahoo Finance ticker, pick a window from one day to its full history, and
switch panels on or off. Prices are reused for up to a minute, and **Update**
fetches them again right away.

## One idea, two vocabularies

| On the trading floor | In signal processing | What it tells you |
|---|---|---|
| Simple moving average | FIR low-pass filter | The trend, half a window late |
| Exponential moving average | First-order IIR low-pass filter | The trend, favoring recent prices |
| MACD | Band-pass filter: fast average minus slow | Whether momentum is building or fading |
| Bollinger Bands | Rolling mean ± 2 standard deviations | When a price is unusual for its recent past |
| RSI | Rectify, smooth, take a ratio | How one-sided recent moves have been, 0 to 100 |
| Average true range | Amplitude envelope | How far prices swing |
| On-balance volume | Signed running sum | Whether volume follows the rises or the falls |
| Rolling z-score | Local standardization | How far from normal, in standard deviations |

RSI is in the indicator table at the bottom of the page. The rest have a chart.

## Beyond the usual indicators

| Panel | The question it answers |
|---|---|
| Welch spectrum | Does the price repeat at any particular rhythm? |
| Spectrogram | Does that rhythm change over time? |
| Autocorrelation | Do past returns say anything about the next one? |
| Returns distribution | Are returns normal, or are the tails fatter? |
| Rolling Sharpe ratio | How much return per unit of risk, per year? |
| Drawdown | How far below its peak is it? |
| Regimes (off by default) | Which days look like they came from the same market? |

The regime panel fits three states and calls them bear, sideways and bull in order
of average return. The names are only a ranking, so check the table under the chart.

## Point it at something else

Only the loader knows about stocks. Replace `fetch_stock_data` in
`stock_dashboard.py` with an EEG or spike-rate reader that returns the same columns,
and the same panels read brain signals. My
[honors thesis](https://github.com/peterajhgraham/honors-thesis) uses the same
spectral methods on synthetic EEG.

## The code

| File | What it holds |
|---|---|
| `stock_dashboard.py` | The page, and the only code that fetches prices |
| `indicators.py` | The eight indicators |
| `spectral.py` | Spectrum, spectrogram and band power |
| `stats.py` | Autocorrelation, returns, Sharpe, drawdown and regimes |
| `ui.py` | The charts |
| `config.py` | Every window length and setting |
| `tests/` | `python3 -m unittest discover tests`, no network needed |

This is a learning project, not investment advice. MIT License.
