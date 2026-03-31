import numpy as np
import pandas as pd
from pmdarima.arima import auto_arima
from statsmodels.tsa.statespace.sarimax import SARIMAX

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

def train_sarima(train_set, valid_set):
    """
    Trains a SARIMA model using statsmodels (predicting seasonal aspects).
    """
    # Using generic parameters (1,1,1) x (1,1,1,12) as a baseline SARIMA
    model_sarima = SARIMAX(
        train_set['Open'], 
        order=(1, 1, 1), 
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False, 
        enforce_invertibility=False
    )
    
    results_sarima = model_sarima.fit(disp=False)
    forecast_sarima = results_sarima.get_forecast(steps=len(valid_set)).predicted_mean.values
    
    rms_sarima = np.sqrt(np.mean(np.power((np.array(valid_set['Open']) - forecast_sarima), 2)))
    mae_sarima = np.mean(np.abs(np.array(valid_set['Open']) - forecast_sarima))
    
    return forecast_sarima, rms_sarima, mae_sarima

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
        model_sarima = SARIMAX(
            train_data['Open'], 
            order=(1, 1, 1), 
            seasonal_order=(1, 1, 1, 12),
            enforce_stationarity=False, 
            enforce_invertibility=False
        )
        results = model_sarima.fit(disp=False)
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
