import numpy as np
import pandas as pd
from pmdarima.arima import auto_arima
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf, pacf, adfuller
import matplotlib.pyplot as plt

def train_historic_mean(train_set, valid_set):
    """
    Predicts the historical mean of the training set for every validation step.
    Expects log-transformed prices in the 'Open' column (consistent with the
    main workflow that applies np.log() before calling this function).
    """
    mean_price = train_set['Open'].mean()
    preds_hm = [mean_price] * len(valid_set)

    rms_hm = np.sqrt(np.mean(np.power((np.array(valid_set['Open']) - preds_hm), 2)))
    mae_hm = np.mean(np.abs(np.array(valid_set['Open']) - preds_hm))

    return preds_hm, rms_hm, mae_hm


def train_seasonal_naive(train_set, valid_set, season_length=5):
    """
    Seasonal Naive model: each forecast equals the observation from one season ago.
    Default season_length=5 represents one trading week.
    Operates on log-transformed prices (consistent with the main workflow).
    """
    # Build a rolling buffer: start with training values, fill validation slots as we predict
    history = list(train_set['Open'].values)
    preds_sn = []

    for i in range(len(valid_set)):
        lag_idx = len(history) - season_length
        if lag_idx >= 0:
            preds_sn.append(history[lag_idx])
        else:
            preds_sn.append(train_set['Open'].mean())
        # Append the prediction so subsequent steps can reference it as a lag
        history.append(preds_sn[-1])

    rms_sn = np.sqrt(np.mean(np.power((np.array(valid_set['Open']) - preds_sn), 2)))
    mae_sn = np.mean(np.abs(np.array(valid_set['Open']) - preds_sn))

    return preds_sn, rms_sn, mae_sn


def train_moving_average(train_set, valid_set):
    """
    Trains a simple Moving Average model.
    """
    preds_ma = []
    
    # Simple moving average over the trained set
    for i in range(len(valid_set)):
        # Getting the sum of last elements matching validation set length
        last_train_elements = train_set['Open'].iloc[-len(valid_set) + i:].sum() if len(train_set) >= len(valid_set) else train_set['Open'].sum()
        a = last_train_elements + sum(preds_ma)
        b = a / len(valid_set)
        preds_ma.append(b)
        
    rms_ma = np.sqrt(np.mean(np.power((np.array(valid_set['Open']) - preds_ma), 2)))
    mae_ma = np.mean(np.abs(np.array(valid_set['Open']) - preds_ma))
    
    return preds_ma, rms_ma, mae_ma

def train_auto_arima(train_set, valid_set):
    """
    Trains an Auto ARIMA model using pmdarima to automatically find optimal parameters.
    """
    model_arima = auto_arima(
        train_set['Open'], 
        start_p=0, start_q=0, 
        max_p=3, max_q=3, 
        seasonal=False, d=1, 
        trace=False, 
        error_action='ignore', 
        suppress_warnings=True
    )
    
    forecast_arima = model_arima.predict(n_periods=len(valid_set))
    
    rms_arima = np.sqrt(np.mean(np.power((np.array(valid_set['Open']) - forecast_arima), 2)))
    mae_arima = np.mean(np.abs(np.array(valid_set['Open']) - forecast_arima))
    
    return forecast_arima, rms_arima, mae_arima

def determine_arima_parameters(timeseries, adf_pvalue=None):
    """
    Determine ARIMA parameters (p, d, q) using ACF and PACF analysis.
    
    Parameters:
    - timeseries: Log-transformed, differenced time series data
    - adf_pvalue: p-value from ADF test to determine differencing (d)
    
    Returns:
    - (p, d, q): ARIMA order parameters
    """
    # Convert to pandas Series if it's a numpy array
    if isinstance(timeseries, np.ndarray):
        ts = pd.Series(timeseries)
    else:
        ts = timeseries
    
    # Determine differencing order (d)
    if adf_pvalue is not None and adf_pvalue < 0.05:
        d = 0  # Already stationary
    else:
        d = 1  # Need one level of differencing
    
    # Apply differencing if needed
    if d > 0:
        ts_diff = ts.diff().dropna()
    else:
        ts_diff = ts.dropna()
    
    # Calculate PACF and ACF
    pacf_values = pacf(ts_diff, nlags=min(20, len(ts_diff)//2), method='ywmle')
    acf_values = acf(ts_diff, nlags=min(20, len(ts_diff)//2))
    
    # Determine p from PACF (count all significant spikes)
    # Using 95% confidence interval: ~1.96/sqrt(n)
    confidence_interval = 1.96 / np.sqrt(len(ts_diff))
    
    # Use stricter threshold: 1.2x confidence interval (20% stricter)
    # This avoids counting barely-significant spikes
    strict_threshold = confidence_interval * 1.2
    
    # Find all significant lags in PACF
    significant_pacf_lags = [i for i in range(1, len(pacf_values)) 
                             if abs(pacf_values[i]) > strict_threshold]
    p = max(significant_pacf_lags) if significant_pacf_lags else 0
    p = min(p, 5)  # Cap at 5 for stability
    
    # Find all significant lags in ACF
    significant_acf_lags = [i for i in range(1, len(acf_values)) 
                            if abs(acf_values[i]) > strict_threshold]
    q = max(significant_acf_lags) if significant_acf_lags else 0
    q = min(q, 5)  # Cap at 5 for stability
    
    return p, d, q, pacf_values, acf_values


def determine_seasonal_parameters(timeseries, Period=12):
    """
    Determine SARIMA seasonal parameters (P, D, Q, s) using ACF/PACF at seasonal lags.
    
    Parameters:
    - timeseries: Log-transformed time series data
    - Period: Seasonal period (12 for monthly, 4 for quarterly, 5 for daily trading week)
    
    Returns:
    - (P, D, Q, Period): SARIMA seasonal order parameters
    """
    # Convert to pandas Series if it's a numpy array
    if isinstance(timeseries, np.ndarray):
        ts = pd.Series(timeseries)
    else:
        ts = timeseries
    
    # For stock trading data, we typically use a shorter seasonal period
    # 5 for weekly patterns, 20 for monthly patterns
    if len(ts) < 50:
        # If dataset is too small, use minimal seasonal parameters
        return 0, 0, 0, Period
    
    # Apply first differencing to the original series
    ts_diff = ts.diff().dropna()
    
    # Apply seasonal differencing
    ts_seasonal_diff = ts_diff.diff(Period).dropna()
    
    # Check if we need seasonal differencing
    try:
        adf_result = adfuller(ts_seasonal_diff.values, autolag='AIC')
        D = 1 if adf_result[1] >= 0.05 else 0
    except:
        D = 0
    
    if D > 0:
        ts_for_seasonal = ts_seasonal_diff.values
    else:
        ts_for_seasonal = ts_diff.values
    
    # Calculate seasonal ACF and PACF at seasonal lags
    if len(ts_for_seasonal) > Period * 2:
        pacf_values = pacf(ts_for_seasonal, nlags=Period*2, method='ywmle')
        acf_values = acf(ts_for_seasonal, nlags=Period*2)
        
        confidence_interval = 1.96 / np.sqrt(len(ts_for_seasonal))
        
        # Check seasonal PACF lag (at Period intervals)
        P = 1 if abs(pacf_values[Period]) > confidence_interval else 0
        
        # Check seasonal ACF lag
        Q = 1 if abs(acf_values[Period]) > confidence_interval else 0
    else:
        P, Q = 0, 0
    
    return P, D, Q, Period


def train_sarima(train_set, valid_set, use_acf_pacf=True):
    """
    Trains a SARIMA model using either ACF/PACF-determined parameters or defaults.
    
    Parameters:
    - train_set: Training data with 'Open' column
    - valid_set: Validation data with 'Open' column
    - use_acf_pacf: If True, determine parameters from ACF/PACF; else use defaults
    
    Returns:
    - (forecast_sarima, rms_sarima, mae_sarima, parameters_info): Predictions and metrics
    """
    if use_acf_pacf:
        # Apply log transformation
        log_data = np.log(train_set['Open'].values)
        
        # Perform ADF test to get p-value
        adf_result = adfuller(log_data, autolag='AIC')
        adf_pvalue = adf_result[1]
        
        # Determine ARIMA parameters
        p, d, q, _, _ = determine_arima_parameters(log_data, adf_pvalue)
        
        # Determine seasonal parameters
        P, D, Q, Period = determine_seasonal_parameters(log_data, Period=5)
        
        parameters_info = {
            'p': p, 'd': d, 'q': q,
            'P': P, 'D': D, 'Q': Q,
            'seasonal_period': Period,
            'method': 'ACF/PACF'
        }
    else:
        # Use default parameters
        p, d, q = 1, 1, 1
        P, D, Q, Period = 1, 1, 1, 12
        parameters_info = {
            'p': p, 'd': d, 'q': q,
            'P': P, 'D': D, 'Q': Q,
            'seasonal_period': Period,
            'method': 'Default'
        }
    
    try:
        model_sarima = SARIMAX(
            train_set['Open'],
            order=(p, d, q),
            seasonal_order=(P, D, Q, Period),
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        
        results_sarima = model_sarima.fit(disp=False, maxiter=100)
        forecast_sarima = results_sarima.get_forecast(steps=len(valid_set)).predicted_mean.values
    except:
        # Fallback to default if determined parameters fail
        model_sarima = SARIMAX(
            train_set['Open'],
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        results_sarima = model_sarima.fit(disp=False, maxiter=100)
        forecast_sarima = results_sarima.get_forecast(steps=len(valid_set)).predicted_mean.values
    
    rms_sarima = np.sqrt(np.mean(np.power((np.array(valid_set['Open']) - forecast_sarima), 2)))
    mae_sarima = np.mean(np.abs(np.array(valid_set['Open']) - forecast_sarima))
    
    return forecast_sarima, rms_sarima, mae_sarima, parameters_info

def generate_future_forecast(data, model_type, days):
    """
    Trains on 100% of the provided data and predicts 'days' into the unknown future.
    Automatically handles log-transforms and exponential back-transformation.
    """
    
    # Work on a copy and log-transform for stability
    train_data = data[['Open']].copy()
    train_data['Open'] = np.log(train_data['Open'])
    
    if model_type == "Auto ARIMA":
        model_arima = auto_arima(
            train_data['Open'], 
            start_p=0, start_q=0, 
            max_p=3, max_q=3, 
            seasonal=False, d=1, 
            trace=False, 
            error_action='ignore', 
            suppress_warnings=True
        )
        forecast_log = model_arima.predict(n_periods=days)
    elif model_type == "SARIMA":
        # Determine parameters from ACF/PACF
        log_values = train_data['Open'].values
        adf_result = adfuller(log_values, autolag='AIC')
        adf_pvalue = adf_result[1]
        
        p, d, q, _, _ = determine_arima_parameters(log_values, adf_pvalue)
        P, D, Q, Period = determine_seasonal_parameters(log_values, Period=5)
        
        try:
            model_sarima = SARIMAX(
                train_data['Open'],
                order=(p, d, q),
                seasonal_order=(P, D, Q, Period),
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            results = model_sarima.fit(disp=False, maxiter=100)
            forecast_log = results.get_forecast(steps=days).predicted_mean
        except:
            # Fallback to default
            model_sarima = SARIMAX(
                train_data['Open'],
                order=(1, 1, 1),
                seasonal_order=(1, 1, 1, 12),
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            results = model_sarima.fit(disp=False, maxiter=100)
            forecast_log = results.get_forecast(steps=days).predicted_mean
    elif model_type == "Historic Mean":
        mean_val = train_data['Open'].mean()
        forecast_log = pd.Series([mean_val] * days)
    elif model_type == "Seasonal Naive":
        season_length = 5
        last_season = train_data['Open'].iloc[-season_length:].values
        repeated = np.tile(last_season, (days // season_length) + 1)[:days]
        forecast_log = pd.Series(repeated)
    else:
        # Fallback for Simple Moving Average: flat line at last known log-price
        last_val = train_data['Open'].iloc[-1]
        forecast_log = pd.Series([last_val] * days)

    # Convert back to actual true prices
    forecast_prices = np.exp(forecast_log)
    
    # Generate future business days
    last_date = data.index[-1]
    if isinstance(last_date, pd.Timestamp):
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=days, freq='B')
    else:
        future_dates = np.arange(len(data), len(data) + days)
        
    # Ensure it's a cleanly indexed pandas Series
    forecast_prices.index = future_dates
    return forecast_prices
