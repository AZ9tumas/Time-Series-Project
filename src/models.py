import numpy as np
from pmdarima.arima import auto_arima
from statsmodels.tsa.statespace.sarimax import SARIMAX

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
