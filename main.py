"""
Stock Forecasting — Phases 1 & 2
Phase 1: data fetching, log-return computation, chronological splitting,
         stationarity checking.
Phase 2: ARIMA fitting, in-sample residual extraction, static test
         forecasts, and evaluation metrics.
"""

import sys
import io
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import os
import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf
from pmdarima import auto_arima
import keras
from keras.layers import LSTM, Dropout, Dense, Input
from keras.regularizers import l2
from keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Config — edit these defaults rather than hunting through logic
# ---------------------------------------------------------------------------
DEFAULT_TICKER = "AAPL"
DEFAULT_PERIOD = "5y"
DEFAULT_TEST_MONTHS = 9

DATA_DIR = "data"
CACHE_PATH = os.path.join(DATA_DIR, "raw_prices.csv")


# ---------------------------------------------------------------------------
# Phase 1 functions
# ---------------------------------------------------------------------------

def fetch_data(ticker: str = DEFAULT_TICKER, period: str = DEFAULT_PERIOD) -> pd.DataFrame:
    """
    Pull daily OHLCV data for *ticker* via yfinance.

    Results are cached to data/raw_prices.csv on the first run; subsequent
    calls read from the cache to avoid re-downloading.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol (default: "AAPL").
    period : str
        Lookback period accepted by yfinance, e.g. "5y", "2y" (default: "5y").

    Returns
    -------
    pd.DataFrame
        OHLCV DataFrame with a DatetimeIndex.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(CACHE_PATH):
        print(f"[fetch_data] Loading cached data from {CACHE_PATH}")
        df = pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True,
                         date_format="%Y-%m-%d")
    else:
        print(f"[fetch_data] Downloading {ticker} ({period}) from yfinance …")
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)

        if df.empty:
            raise ValueError(f"yfinance returned no data for ticker '{ticker}'.")

        # yfinance MultiIndex column order varies by version — (field, ticker) or
        # (ticker, field).  Hardcoding level 0 breaks the round-trip when the
        # ticker name ends up as every column header.  Detect the field level.
        if isinstance(df.columns, pd.MultiIndex):
            ohlcv_fields = {"Open", "High", "Low", "Close", "Volume"}
            field_level = next(
                i for i in range(df.columns.nlevels)
                if ohlcv_fields & set(df.columns.get_level_values(i))
            )
            df.columns = df.columns.get_level_values(field_level)

        df.to_csv(CACHE_PATH)
        print(f"[fetch_data] Cached {len(df)} rows to {CACHE_PATH}")

    ohlcv = ["Open", "High", "Low", "Close", "Volume"]
    for col in [c for c in ohlcv if c in df.columns]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(how="all", inplace=True)

    return df


def compute_log_returns(df: pd.DataFrame) -> pd.Series:
    """
    Compute daily log returns from the 'Close' column.

    Formula: r_t = ln(P_t / P_{t-1})

    The NaN produced in the first row (no prior close) is dropped so the
    returned Series is free of missing values and safe to pass directly to
    model-fitting functions in later phases.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame as returned by fetch_data().

    Returns
    -------
    pd.Series
        Daily log returns with the same DatetimeIndex (minus the first date).
    """
    close = df["Close"].squeeze()  # handle single-ticker MultiIndex columns
    log_returns = np.log(close / close.shift(1)).dropna()
    log_returns.name = "log_return"
    return log_returns


def train_test_split_chrono(
    returns: pd.Series,
    test_months: int = DEFAULT_TEST_MONTHS,
) -> tuple[pd.Series, pd.Series]:
    """
    Split *returns* chronologically: the last *test_months* calendar months
    become the test set; everything before is train.

    No shuffling — temporal order is strictly preserved.

    Parameters
    ----------
    returns : pd.Series
        Log-return Series with a DatetimeIndex.
    test_months : int
        Number of trailing months to hold out as the test set (default: 9).

    Returns
    -------
    (train, test) : tuple of pd.Series
        Both Series retain their original DatetimeIndex.
    """
    if returns.empty:
        raise ValueError("returns Series is empty.")

    last_date = returns.index[-1]

    # Roll back test_months months from the last date to find the cut-off
    cutoff_month = last_date.month - test_months
    cutoff_year = last_date.year + cutoff_month // 12
    cutoff_month = cutoff_month % 12
    if cutoff_month <= 0:
        cutoff_month += 12
        cutoff_year -= 1

    cutoff = datetime(cutoff_year, cutoff_month, last_date.day)

    train = returns[returns.index < cutoff]
    test = returns[returns.index >= cutoff]
    return train, test


def check_stationarity(series: pd.Series, label: str = "") -> None:
    """
    Run the Augmented Dickey-Fuller test on *series* and print results.

    Prints the ADF statistic, p-value, and a plain-English verdict
    ("stationary" if p < 0.05, else "not stationary"). Does NOT transform
    or difference the series — reporting only.

    Parameters
    ----------
    series : pd.Series
        Time series to test (log returns recommended).
    label : str
        Optional human-readable label printed in the output header.
    """
    header = f"ADF Stationarity Test — {label}" if label else "ADF Stationarity Test"
    print(f"\n{'─' * len(header)}")
    print(header)
    print("─" * len(header))

    result = adfuller(series.dropna(), autolag="AIC")
    adf_stat, p_value = result[0], result[1]

    verdict = "stationary ✓" if p_value < 0.05 else "NOT stationary ✗"

    print(f"  ADF statistic : {adf_stat:.6f}")
    print(f"  p-value       : {p_value:.6f}")
    print(f"  Verdict       : {verdict}")
    print()


# ---------------------------------------------------------------------------
# Phase 2 functions
# ---------------------------------------------------------------------------

def fit_arima(train_returns: pd.Series):
    """Fit an ARIMA model via auto_arima (AIC criterion, stepwise search)."""
    model = auto_arima(
        train_returns,
        stepwise=True,
        information_criterion="aic",
        error_action="ignore",
        suppress_warnings=True,
        trend="c",
    )
    print(f"[fit_arima] Selected order: {model.order}, trend='c' applied")
    return model


def get_in_sample_residuals(fitted_model, train_returns: pd.Series) -> pd.Series:
    """Return training residuals (actual − fitted) indexed like train_returns."""
    fitted_values = fitted_model.predict_in_sample()
    residuals = train_returns.values - fitted_values
    return pd.Series(residuals, index=train_returns.index, name="arima_residual")


def arima_forecast_test(fitted_model, test_returns: pd.Series) -> pd.Series:
    """
    Static ARIMA forecasts for the full test period.

    Calls predict() once from the end of training — no updating, no
    walk-forward refitting. Intentionally simplified; replaced in Phase 5.
    """
    raw = fitted_model.predict(n_periods=len(test_returns))
    print(f"[arima_forecast_test] raw predict[:5]: {raw[:5]}")
    # np.asarray() before pd.Series() is required: if predict() returns a pandas
    # Series with a RangeIndex, passing it directly with a datetime index triggers
    # label-based alignment and NaNs every value.
    forecast_series = pd.Series(np.asarray(raw), index=test_returns.index, name="arima_forecast")
    print(f"[arima_forecast_test] forecast stats — mean: "
          f"{forecast_series.mean():.6f}, std: {forecast_series.std():.6f}, "
          f"min: {forecast_series.min():.6f}, max: {forecast_series.max():.6f}")
    return forecast_series


def compute_metrics(actual: pd.Series, predicted: pd.Series) -> dict:
    """Return MAE, RMSE, MAPE, and Directional Accuracy for a forecast."""
    # Use numpy arrays throughout — pandas would silently align by index and
    # produce all-NaN errors if the two series carry different index types.
    a = actual.values
    p = predicted.values
    if len(a) != len(p):
        raise ValueError(
            f"actual and predicted must have the same length ({len(a)} vs {len(p)})"
        )
    errors = a - p
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    # Near-zero actuals make MAPE undefined; skip them rather than clip or
    # substitute, so the reported number reflects only meaningful periods.
    mask = np.abs(a) > 1e-8
    mape = (np.mean(np.abs(errors[mask] / a[mask])) * 100
            if mask.any() else float("nan"))

    # Exclude predicted == 0 exactly: sign(0) is undefined for direction,
    # so those points are dropped rather than counted as wrong.
    actual_arr = np.asarray(actual)
    predicted_arr = np.asarray(predicted)
    nonzero_mask = predicted_arr != 0
    if nonzero_mask.sum() > 0:
        directional_acc = (
            np.sign(actual_arr[nonzero_mask]) ==
            np.sign(predicted_arr[nonzero_mask])
        ).mean() * 100
    else:
        directional_acc = float("nan")

    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "Directional Accuracy": directional_acc}


# ---------------------------------------------------------------------------
# Phase 3 functions
# ---------------------------------------------------------------------------

def build_lstm_sequences(
    residuals: pd.Series, window: int = 15
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Scale residuals and build sliding-window sequences for LSTM input."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(residuals.values.reshape(-1, 1)).flatten()

    n = len(scaled) - window
    X = np.array([scaled[i : i + window] for i in range(n)])
    y = np.array([scaled[i + window] for i in range(n)])
    assert len(X) == len(residuals) - window, "sequence count mismatch"

    # LSTM expects (n_samples, timesteps, features).
    return X.reshape(n, window, 1), y, scaler


def build_lstm_model(window: int = 15) -> keras.Model:
    """Single-layer LSTM for ARIMA residual forecasting."""
    inputs = Input(shape=(window, 1))
    x = LSTM(16, kernel_regularizer=l2(0.001))(inputs)
    x = Dropout(0.4)(x)
    outputs = Dense(1, kernel_regularizer=l2(0.001))(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    model.summary()
    return model


def train_lstm(
    model: keras.Model,
    X: np.ndarray,
    y: np.ndarray,
    val_fraction: float = 0.15,
    epochs: int = 100,
    batch_size: int = 32,
) -> keras.callbacks.History:
    """Fit the LSTM; validation is the chronologically last val_fraction slice."""
    n_val = int(len(X) * val_fraction)
    X_train, X_val = X[:-n_val], X[-n_val:]
    y_train, y_val = y[:-n_val], y[-n_val:]

    early_stop = EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        shuffle=True,
        verbose=1,
    )
    return history


# ---------------------------------------------------------------------------
# Phase 3.5 diagnostic
# ---------------------------------------------------------------------------

def check_residual_autocorrelation(
    residuals: pd.Series,
    lags: int = 10,
    save_path: str = "outputs/plots/residual_acf.png",
) -> None:
    """Ljung-Box test + ACF plot to assess whether ARIMA residuals are white noise."""
    lb = acorr_ljungbox(residuals, lags=lags, return_df=True)
    stat  = lb["lb_stat"].iloc[-1]
    pval  = lb["lb_pvalue"].iloc[-1]

    print(f"  Ljung-Box (lag {lags}) stat : {stat:.4f}  p-value : {pval:.4f}")
    if pval > 0.05:
        print("  Verdict : residuals are consistent with white noise "
              "(no significant autocorrelation — limited learnable structure for LSTM)")
    else:
        print("  Verdict : residuals show significant autocorrelation "
              "(real structure present — LSTM has signal to learn)")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig = plot_acf(residuals, lags=lags, title="ARIMA Residual ACF")
    fig.savefig(save_path, bbox_inches="tight")
    print(f"  ACF plot saved to {save_path}")


# ---------------------------------------------------------------------------
# Phase 4 functions
# ---------------------------------------------------------------------------

def walk_forward_hybrid(
    arima_model,
    lstm_model: keras.Model,
    scaler: StandardScaler,
    train_residuals: pd.Series,
    test_returns: pd.Series,
    window: int = 15,
) -> pd.DataFrame:
    """One-step-ahead walk-forward evaluation; ARIMA is not refit during the loop."""
    scaled_train = scaler.transform(train_residuals.values.reshape(-1, 1)).flatten()
    resid_history = list(scaled_train[-window:])

    records = []
    n_test = len(test_returns)

    for i, t in enumerate(test_returns.index):
        arima_forecast_t = float(np.asarray(arima_model.predict(n_periods=1))[0])

        lstm_input = np.array(resid_history[-window:]).reshape(1, window, 1)
        scaled_pred = float(lstm_model.predict(lstm_input, verbose=0)[0, 0])
        lstm_resid_t = float(scaler.inverse_transform([[scaled_pred]])[0, 0])

        hybrid_forecast_t = arima_forecast_t + lstm_resid_t
        actual_t = float(test_returns.loc[t])

        # No-look-ahead guarantee: the true residual for t is computed and
        # appended to history only after this timestep's forecast is finalised.
        true_resid_scaled = float(scaler.transform([[actual_t - arima_forecast_t]])[0, 0])
        resid_history.append(true_resid_scaled)
        resid_history.pop(0)

        records.append({
            "arima_forecast":      arima_forecast_t,
            "lstm_resid_forecast": lstm_resid_t,
            "hybrid_forecast":     hybrid_forecast_t,
            "actual":              actual_t,
        })

        if (i + 1) % 50 == 0:
            print(f"  step {i + 1}/{n_test}")

    return pd.DataFrame(records, index=test_returns.index)


def evaluate_and_report(results_df: pd.DataFrame) -> dict:
    """Print ARIMA-only vs hybrid walk-forward metrics table and per-metric deltas."""
    arima_m  = compute_metrics(results_df["actual"], results_df["arima_forecast"])
    hybrid_m = compute_metrics(results_df["actual"], results_df["hybrid_forecast"])

    rows = [
        ("MAE",                  arima_m["MAE"],                  hybrid_m["MAE"],                  "",  False),
        ("RMSE",                 arima_m["RMSE"],                 hybrid_m["RMSE"],                 "",  False),
        ("MAPE",                 arima_m["MAPE"],                 hybrid_m["MAPE"],                 "%", False),
        ("Directional Accuracy", arima_m["Directional Accuracy"], hybrid_m["Directional Accuracy"], "%", True),
    ]

    print(f"  {'Metric':<24}  {'ARIMA-only':>12}  {'Hybrid':>12}")
    print("  " + "─" * 50)
    for name, a_val, h_val, suffix, _ in rows:
        print(f"  {name:<24}  {a_val:.4f}{suffix:>1}  {h_val:>11.4f}{suffix}")

    print()
    for name, a_val, h_val, suffix, higher_is_better in rows:
        delta = h_val - a_val
        if delta == 0:
            direction = "no change"
        elif higher_is_better:
            direction = "improvement" if delta > 0 else "worse"
        else:
            direction = "improvement" if delta < 0 else "worse"
        print(f"  {name}: delta {delta:+.4f}{suffix} ({direction})")

    return {"arima": arima_m, "hybrid": hybrid_m}


def make_plots(results_df: pd.DataFrame, save_dir: str = "outputs/plots") -> None:
    """Save forecast comparison, residual, and cumulative return plots."""
    os.makedirs(save_dir, exist_ok=True)
    idx = results_df.index

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(idx, results_df["actual"],          label="Actual",  linewidth=1)
    ax.plot(idx, results_df["arima_forecast"],  label="ARIMA",   linewidth=1, linestyle="--")
    ax.plot(idx, results_df["hybrid_forecast"], label="Hybrid",  linewidth=1, linestyle="--")
    ax.set_title("Walk-Forward Forecast Comparison")
    ax.set_xlabel("Date")
    ax.set_ylabel("Log Return")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(save_dir, "forecast_comparison.png")
    plt.savefig(path)
    plt.close()
    print(f"  Saved {path}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(idx, results_df["hybrid_forecast"] - results_df["actual"],
            linewidth=1, label="Hybrid error")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Hybrid Forecast Residuals")
    ax.set_xlabel("Date")
    ax.set_ylabel("Forecast − Actual")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(save_dir, "residual_plot.png")
    plt.savefig(path)
    plt.close()
    print(f"  Saved {path}")

    def cumret(log_r: pd.Series) -> np.ndarray:
        return np.exp(np.cumsum(log_r.values)) - 1

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(idx, cumret(results_df["actual"]),          label="Actual",  linewidth=1)
    ax.plot(idx, cumret(results_df["arima_forecast"]),  label="ARIMA",   linewidth=1, linestyle="--")
    ax.plot(idx, cumret(results_df["hybrid_forecast"]), label="Hybrid",  linewidth=1, linestyle="--")
    ax.set_title("Cumulative Returns (indicative only)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(save_dir, "cumulative_returns.png")
    plt.savefig(path)
    plt.close()
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

def main() -> None:
    """Phases 1–4 — data pipeline, ARIMA fit, LSTM training, walk-forward evaluation."""

    # 1. Fetch (or load cached) raw prices
    df = fetch_data(ticker=DEFAULT_TICKER, period=DEFAULT_PERIOD)
    print(f"\nRaw price data shape : {df.shape}")

    # 2. Compute log returns
    log_returns = compute_log_returns(df)
    print(f"Log-return series    : {len(log_returns)} observations "
          f"({log_returns.index[0].date()} → {log_returns.index[-1].date()})")

    # 3. Chronological train/test split
    train, test = train_test_split_chrono(log_returns, test_months=DEFAULT_TEST_MONTHS)
    print(f"\nTrain set : {len(train)} obs  "
          f"({train.index[0].date()} → {train.index[-1].date()})")
    print(f"Test  set : {len(test)} obs  "
          f"({test.index[0].date()} → {test.index[-1].date()})")

    # 4. Stationarity check on training log returns
    check_stationarity(train, label=f"{DEFAULT_TICKER} training log returns")

    # Phase 2 ----------------------------------------------------------------

    fitted_arima = fit_arima(train)

    residuals = get_in_sample_residuals(fitted_arima, train)
    print(f"In-sample residuals  — mean: {residuals.mean():.6f}  "
          f"std: {residuals.std():.6f}")

    arima_preds = arima_forecast_test(fitted_arima, test)
    print(f"ARIMA forecast sample:\n{arima_preds.describe()}")

    metrics = compute_metrics(test, arima_preds)
    print("\nARIMA-only baseline")
    print("───────────────────")
    print(f"  MAE                : {metrics['MAE']:.6f}")
    print(f"  RMSE               : {metrics['RMSE']:.6f}")
    print(f"  MAPE               : {metrics['MAPE']:.4f}%")
    print(f"  Directional Acc.   : {metrics['Directional Accuracy']:.2f}%")

    # Phase 3 ----------------------------------------------------------------

    WINDOW = 15
    X, y, residual_scaler = build_lstm_sequences(residuals, window=WINDOW)
    print(f"\nLSTM sequences  X: {X.shape}  y: {y.shape}")

    lstm_model = build_lstm_model(window=WINDOW)

    history = train_lstm(lstm_model, X, y)

    final_train_loss = history.history["loss"][-1]
    final_val_loss   = history.history["val_loss"][-1]
    print(f"\nFinal train loss : {final_train_loss:.6f}")
    print(f"Final val loss   : {final_val_loss:.6f}")

    lstm_layer    = next(l for l in lstm_model.layers if isinstance(l, LSTM))
    dropout_layer = next(l for l in lstm_model.layers if isinstance(l, Dropout))
    dense_layer   = next(l for l in lstm_model.layers if isinstance(l, Dense))
    print("\nLSTM architecture")
    print("─────────────────")
    print(f"  Layer count       : {len(lstm_model.layers)}")
    print(f"  LSTM units        : {lstm_layer.units}")
    print(f"  Dropout rate      : {dropout_layer.rate}")
    print(f"  L2 (LSTM kernel)  : {lstm_layer.kernel_regularizer.l2}")
    print(f"  L2 (Dense kernel) : {dense_layer.kernel_regularizer.l2}")

    # Phase 3.5 — residual diagnostic --------------------------------------

    print("\nResidual autocorrelation check")
    print("──────────────────────────────")
    check_residual_autocorrelation(residuals)

    # Phase 4 ----------------------------------------------------------------

    print("\nWalk-forward hybrid evaluation")
    print("──────────────────────────────")
    results_df = walk_forward_hybrid(
        fitted_arima, lstm_model, residual_scaler, residuals, test,
        window=WINDOW,
    )

    print("\nWalk-forward metrics comparison")
    print("────────────────────────────────")
    all_metrics = evaluate_and_report(results_df)

    print("\nPlots")
    print("─────")
    make_plots(results_df)

    hybrid_rmse = all_metrics["hybrid"]["RMSE"]
    arima_rmse  = all_metrics["arima"]["RMSE"]
    pct = abs(hybrid_rmse - arima_rmse) / arima_rmse * 100
    if hybrid_rmse < arima_rmse:
        verdict = f"Hybrid RMSE beat ARIMA-only by {pct:.2f}%."
    elif hybrid_rmse > arima_rmse:
        verdict = f"Hybrid RMSE was {pct:.2f}% worse than ARIMA-only."
    else:
        verdict = "Hybrid RMSE matched ARIMA-only exactly."
    print(f"\n{verdict}")
    print("Log returns on liquid stocks are close to a random walk — "
          "a modest or neutral result here is expected and honest, not a trading system.")


if __name__ == "__main__":
    main()
