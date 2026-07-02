# Hybrid ARIMA-LSTM Stock Return Forecasting

## Overview

ARIMA models the linear structure of daily log returns; a small, heavily regularized LSTM models the residuals ARIMA leaves behind. Forecasts are combined and evaluated with a strict walk-forward loop that uses only data available up to each prediction point — no look-ahead bias.

## Pipeline

1. **Data** — yfinance OHLCV download, cached locally to `data/raw_prices.csv`, converted to log returns
2. **Stationarity** — Augmented Dickey-Fuller test on training log returns
3. **ARIMA baseline** — pmdarima `auto_arima` with AIC-based order selection and `trend='c'` to force a constant term
4. **Residual diagnostic** — Ljung-Box test to check whether ARIMA residuals carry exploitable autocorrelation before committing to LSTM training
5. **LSTM** — 1 layer, 16 units, Dropout(0.4), L2(0.001) on both LSTM and Dense kernels; trained on ARIMA's in-sample residuals using a chronological train/val split
6. **Walk-forward evaluation** — one-step-ahead forecasts only; the true residual for each timestep is appended to the sliding window history only after that step's forecast is produced
7. **Metrics** — MAE, RMSE, MAPE, Directional Accuracy compared between ARIMA-only and Hybrid

## Results (AAPL, 5-year window, 9-month test set)

Auto-ARIMA selected order **(0, 0, 0)**. `trend='c'` was required: without it pmdarima returns a flat zero forecast (no intercept estimated), which makes MAPE trivially 100% and Directional Accuracy 0%.

Ljung-Box test at lag 10: **statistic = 11.45, p = 0.3237** — residuals are statistically indistinguishable from white noise.

| Metric               | ARIMA-only | Hybrid   |
|----------------------|------------|----------|
| MAE                  | 0.0105     | 0.0107   |
| RMSE                 | 0.0147     | 0.0149   |
| MAPE                 | 115.52%    | 117.84%  |
| Directional Accuracy | 53.19%     | 47.87%   |

The hybrid did not improve on the ARIMA baseline. White-noise residuals contain no learnable temporal pattern, so the LSTM's output on them is effectively noise, which adds variance to an already-adequate constant forecast. This is the expected, correct outcome for near-random-walk daily returns on a liquid stock — not a bug. The Ljung-Box check is what lets the pipeline diagnose this in advance rather than discovering it only from the final metrics.

## Forecast Comparison

![ARIMA vs Hybrid forecast comparison](outputs/plots/forecast_comparison.png)

Actual test-set log returns (solid) vs ARIMA-only constant forecast (dashed) vs Hybrid ARIMA+LSTM forecast (dashed), plotted over the 9-month walk-forward test period.

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

`DEFAULT_TICKER`, `DEFAULT_PERIOD`, and `DEFAULT_TEST_MONTHS` are constants near the top of `main.py`. The LSTM window size (default 15) is the `window` parameter passed in `main()`.

## Project Structure

```
main.py             # all pipeline logic
requirements.txt
.gitignore
data/               # generated at runtime, gitignored
outputs/plots/      # generated at runtime, gitignored
```
