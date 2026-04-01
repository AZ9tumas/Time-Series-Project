# ─────────────────────────────────────────────────────────────────────
# src/models.py — Complete rewrite
#
# KEY DESIGN DECISIONS
# ─────────────────────────────────────────────────────────────────────
# 1. WALK-FORWARD (one-step-ahead) prediction for Auto ARIMA & SARIMA.
#    Multi-step ARIMA forecasts decay to a flat line after max(p,q)
#    steps because AR/MA memory decays as phi^h.  Walk-forward updates
#    the model with each actual observation via pmdarima .update(),
#    keeping forecasts responsive over any horizon.
#
# 2. SEASONAL PERIOD detected via scipy.signal.periodogram evaluated
#    at candidate periods {5, 10, 21, 63} (weekly, fortnightly,
#    monthly, quarterly trading cycles).  Falls back to 5 (weekly).
#
# 3. AUTO_ARIMA: d=None (let pmdarima decide), max_p=5, max_q=5,
#    max_order=8, stepwise=True, information_criterion='aic'.
#
# 4. SARIMA: non-seasonal (p,d,q) from auto_arima(seasonal=False);
#    seasonal order fixed at (1, 0, 1, s) with D=0 to prevent the
#    double-differencing collapse that kills forecasts.
#
# 5. MOVING AVERAGE: trailing 30-day window mean. No recursive feedback.
#
# 6. METRICS computed in original dollar space via exp() before RMSE/MAE.
#
# 7. INTERFACE: functions receive log-transformed DataFrames from
#    app.py and return log-space predictions. app.py applies exp().
# ─────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from pmdarima.arima import auto_arima, ARIMA as PmdARIMA
from statsmodels.tsa.stattools import acf, pacf, adfuller
from scipy.signal import periodogram
import warnings

warnings.filterwarnings('ignore')


# ── Helpers ──────────────────────────────────────────────────────────

def _metrics_in_price_space(valid_log, preds_log):
    """RMSE and MAE in original dollar space."""
    actual = np.exp(np.asarray(valid_log, dtype=np.float64))
    predicted = np.exp(np.asarray(preds_log, dtype=np.float64))
    residuals = actual - predicted
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))
    return rmse, mae


def _fallback_mean_forecast(train_log, n_steps):
    """Emergency fallback: constant forecast at training mean."""
    return [float(np.mean(train_log))] * n_steps


# ── Seasonal Period Detection ────────────────────────────────────────

def detect_seasonal_period(timeseries):
    """
    Auto-detect dominant seasonal period via spectral analysis.

    Evaluates a periodogram of the first-differenced series at candidate
    periods {5, 10, 21, 63} and picks the one with highest spectral
    power.  Returns 5 (weekly) if no clear dominant period is found.

    Parameters
    ----------
    timeseries : array-like
        Log-transformed price series.

    Returns
    -------
    int
        Detected seasonal period in trading days.
    """
    ts = np.asarray(timeseries, dtype=np.float64)
    ts_diff = np.diff(ts)

    if len(ts_diff) < 126:
        return 5

    freqs, power = periodogram(ts_diff, detrend='linear')

    candidates = [5, 10, 21, 63]
    scores = {}
    for period in candidates:
        target = 1.0 / period
        idx = int(np.argmin(np.abs(freqs - target)))
        scores[period] = float(power[idx])

    vals = list(scores.values())
    hi, lo = max(vals), min(vals)
    if hi == 0 or (hi - lo) / hi < 0.20:
        return 5

    return max(scores, key=scores.get)


# ── ACF / PACF Parameter Determination ──────────────────────────────

def determine_arima_parameters(timeseries, adf_pvalue=None):
    """
    Determine ARIMA (p, d, q) from ACF/PACF significance.

    Parameters
    ----------
    timeseries : array-like or pd.Series
        Log-transformed series.
    adf_pvalue : float or None
        p-value from a prior ADF test.  If < 0.05 -> d = 0.

    Returns
    -------
    tuple
        (p, d, q, pacf_values, acf_values)
    """
    ts = pd.Series(timeseries) if isinstance(timeseries, np.ndarray) else timeseries

    d = 0 if (adf_pvalue is not None and adf_pvalue < 0.05) else 1
    ts_work = ts.diff().dropna() if d > 0 else ts.dropna()

    nlags = min(20, len(ts_work) // 2)
    if nlags < 1:
        return 0, d, 0, np.array([1.0]), np.array([1.0])

    pacf_vals = pacf(ts_work, nlags=nlags, method='ywmle')
    acf_vals = acf(ts_work, nlags=nlags)

    ci = 1.96 / np.sqrt(len(ts_work))

    sig_p = [i for i in range(1, len(pacf_vals)) if abs(pacf_vals[i]) > ci]
    sig_q = [i for i in range(1, len(acf_vals)) if abs(acf_vals[i]) > ci]

    p = min(max(sig_p), 5) if sig_p else 0
    q = min(max(sig_q), 5) if sig_q else 0

    return p, d, q, pacf_vals, acf_vals


def determine_seasonal_parameters(timeseries, Period=None):
    """Return seasonal order (P, D, Q, s).  D is always 0."""
    if Period is None:
        Period = detect_seasonal_period(np.asarray(timeseries))
    return 1, 0, 1, Period


# ── Model Functions ──────────────────────────────────────────────────

def train_historic_mean(train_set, valid_set):
    """Historic Mean baseline: constant at training-set mean."""
    mean_val = float(train_set['Open'].mean())
    preds = [mean_val] * len(valid_set)
    rmse, mae = _metrics_in_price_space(valid_set['Open'].values, preds)
    return preds, rmse, mae


def train_seasonal_naive(train_set, valid_set, season_length=5):
    """Seasonal Naive: each forecast equals the value from one season ago."""
    history = list(train_set['Open'].values)
    preds = []

    for _ in range(len(valid_set)):
        lag = len(history) - season_length
        pred = history[lag] if lag >= 0 else float(np.mean(history))
        preds.append(pred)
        history.append(pred)

    rmse, mae = _metrics_in_price_space(valid_set['Open'].values, preds)
    return preds, rmse, mae


def train_moving_average(train_set, valid_set):
    """Trailing-window Moving Average: mean of last 30 training observations."""
    window = min(30, len(train_set))
    trailing_mean = float(train_set['Open'].iloc[-window:].mean())
    preds = [trailing_mean] * len(valid_set)
    rmse, mae = _metrics_in_price_space(valid_set['Open'].values, preds)
    return preds, rmse, mae


def train_auto_arima(train_set, valid_set):
    """
    Auto ARIMA with walk-forward one-step-ahead evaluation.

    pmdarima selects (p, d, q) via AIC.  The model then predicts one
    step at a time, updating its state with each actual observation so
    forecasts track the series instead of decaying flat.
    """
    train_log = train_set['Open'].values.astype(np.float64)
    valid_log = valid_set['Open'].values.astype(np.float64)
    n_valid = len(valid_log)

    try:
        model = auto_arima(
            train_log,
            start_p=1, start_q=1,
            max_p=5, max_q=5,
            max_order=8,
            d=None,
            seasonal=False,
            stepwise=True,
            information_criterion='aic',
            error_action='ignore',
            suppress_warnings=True,
            trace=False,
        )

        preds = []
        for i in range(n_valid):
            fc = model.predict(n_periods=1)
            preds.append(float(fc[0]))
            model.update([valid_log[i]])

    except Exception:
        preds = _fallback_mean_forecast(train_log, n_valid)

    rmse, mae = _metrics_in_price_space(valid_log, preds)
    return preds, rmse, mae


def train_sarima(train_set, valid_set, use_acf_pacf=True):
    """
    SARIMA with auto-detected seasonal period and walk-forward
    one-step-ahead evaluation.

    Non-seasonal (p, d, q) found via auto_arima(seasonal=False).
    Seasonal order fixed at (1, 0, 1, s) with D=0.
    """
    train_log = train_set['Open'].values.astype(np.float64)
    valid_log = valid_set['Open'].values.astype(np.float64)
    n_valid = len(valid_log)

    try:
        ns_model = auto_arima(
            train_log,
            start_p=1, start_q=1,
            max_p=5, max_q=5,
            max_order=8,
            d=None,
            seasonal=False,
            stepwise=True,
            information_criterion='aic',
            error_action='ignore',
            suppress_warnings=True,
            trace=False,
        )
        p, d, q = ns_model.order

        s = detect_seasonal_period(train_log)
        P, D, Q = 1, 0, 1

        sarima = PmdARIMA(
            order=(p, d, q),
            seasonal_order=(P, D, Q, s),
            suppress_warnings=True,
        )
        sarima.fit(train_log)

        preds = []
        for i in range(n_valid):
            fc = sarima.predict(n_periods=1)
            preds.append(float(fc[0]))
            sarima.update([valid_log[i]])

        params_info = {
            'p': p, 'd': d, 'q': q,
            'P': P, 'D': D, 'Q': Q,
            'seasonal_period': s,
            'method': 'Auto + Spectral',
        }

    except Exception:
        preds = _fallback_mean_forecast(train_log, n_valid)
        params_info = {
            'p': 0, 'd': 0, 'q': 0,
            'P': 0, 'D': 0, 'Q': 0,
            'seasonal_period': 5,
            'method': 'Fallback (expanding mean)',
        }

    rmse, mae = _metrics_in_price_space(valid_log, preds)
    return preds, rmse, mae, params_info


# ── Future Forecast Engine ───────────────────────────────────────────

def generate_future_forecast(data, model_type, days):
    """
    Train on 100% of data and project ``days`` business days forward.
    Returns actual prices (not log).

    Parameters
    ----------
    data : pd.DataFrame
        Raw (non-log) DataFrame with 'Open' column, date-indexed.
    model_type : str
        One of the five model names.
    days : int
        Future business days to forecast (1-30).

    Returns
    -------
    pd.Series
        Forecast prices indexed by future business dates.
    """
    prices = pd.to_numeric(data['Open'], errors='coerce').dropna()
    train_log = np.log(prices.values.astype(np.float64))

    try:
        if model_type == "Auto ARIMA":
            model = auto_arima(
                train_log,
                start_p=1, start_q=1,
                max_p=5, max_q=5, max_order=8,
                d=None, seasonal=False,
                stepwise=True,
                information_criterion='aic',
                error_action='ignore',
                suppress_warnings=True,
            )
            forecast_log = model.predict(n_periods=days)

        elif model_type == "SARIMA":
            s = detect_seasonal_period(train_log)
            ns = auto_arima(
                train_log, seasonal=False, d=None,
                start_p=1, start_q=1,
                max_p=5, max_q=5, max_order=8,
                stepwise=True, error_action='ignore',
                suppress_warnings=True,
            )
            p, d, q = ns.order
            sarima = PmdARIMA(
                order=(p, d, q),
                seasonal_order=(1, 0, 1, s),
                suppress_warnings=True,
            )
            sarima.fit(train_log)
            forecast_log = sarima.predict(n_periods=days)

        elif model_type == "Historic Mean":
            forecast_log = np.full(days, np.mean(train_log))

        elif model_type == "Seasonal Naive":
            s = detect_seasonal_period(train_log)
            last_season = train_log[-s:]
            forecast_log = np.tile(last_season, (days // s) + 1)[:days]

        else:  # Moving Average / fallback
            window = min(30, len(train_log))
            forecast_log = np.full(days, np.mean(train_log[-window:]))

    except Exception:
        forecast_log = np.full(days, np.mean(train_log))

    forecast_prices = pd.Series(np.exp(forecast_log))

    last_date = data.index[-1]
    if isinstance(last_date, pd.Timestamp):
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=days,
            freq='B',
        )
    else:
        future_dates = np.arange(len(data), len(data) + days)

    forecast_prices.index = future_dates
    return forecast_prices
