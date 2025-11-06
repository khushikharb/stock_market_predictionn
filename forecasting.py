import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Import the data loader
from data_loader import load_alpha_vantage_data

@st.cache_data
def train_prophet_model(ticker, api_key, period):
    """
    Trains a Prophet model. (This was correct)
    """
    _df = load_alpha_vantage_data(ticker, api_key)
    if _df is None or _df.empty:
        return None, None
            
    df_train = _df[['Date', 'Close']].copy()
    df_train = df_train.rename(columns={"Date": "ds", "Close": "y"})
    
    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=True
    )
    model.fit(df_train)
    future = model.make_future_dataframe(periods=period)
    forecast = model.predict(future)
    return model, forecast

# --- NEW: Helper function for the recursive forecast ---
# This is NOT cached. It's called by the main cached function.
def _generate_ml_forecast(_model, _df_model, days_to_predict, features):
    """
    Generates a recursive forecast for the future using the single ML model.
    """
    # Get the last 3 prices in the correct order [latest, latest-1, latest-2]
    last_lags = list(_df_model['Close'].iloc[-3:][::-1])
    last_date = _df_model['Date'].iloc[-1]
    
    future_predictions = []
    
    for _ in range(days_to_predict):
        input_data = pd.DataFrame([last_lags], columns=features)
        next_price = _model.predict(input_data)[0]
        next_date = last_date + pd.Timedelta(days=1)
        future_predictions.append({'Date': next_date, 'Predicted_Close': next_price})
        
        # Update lags for the next loop
        last_lags.pop(-1)
        last_lags.insert(0, next_price)
        last_date = next_date
        
    return pd.DataFrame(future_predictions)

@st.cache_data
def train_and_forecast_ml(ticker, api_key):
    """
    --- THIS IS THE MAIN FIX ---
    One single cached function that does all ML tasks.
    It is cached by 'ticker', so it will re-run for each new stock.
    """
    # 1. Load data
    _df = load_alpha_vantage_data(ticker, api_key)
    if _df is None or _df.empty:
        return None, None, None, None, None, None

    # 2. Create Features (Lags)
    df_model = _df[['Date', 'Close']].copy()
    df_model['lag_1'] = df_model['Close'].shift(1)
    df_model['lag_2'] = df_model['Close'].shift(2)
    df_model['lag_3'] = df_model['Close'].shift(3)
    df_model['Target'] = df_model['Close']
    df_model.dropna(inplace=True)
    
    features = ['lag_1', 'lag_2', 'lag_3']
    X = df_model[features]
    y = df_model['Target']
    date_col = df_model['Date']
    
    # 3. Split data
    X_train, X_test, y_train, y_test, dates_train, dates_test = train_test_split(
        X, y, date_col, test_size=0.2, shuffle=False
    )
    
    # 4. Train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # 5. Backtest
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    # 6. Create plot_df for backtest plot
    plot_df = pd.DataFrame({
        'Date': dates_test.reset_index(drop=True),
        'Actual': y_test.reset_index(drop=True),
        'Predicted': y_pred
    })
    
    # 7. Generate Future Forecast
    days_to_predict = 30
    future_forecast_df = _generate_ml_forecast(model, df_model, days_to_predict, features)
    
    return model, plot_df, rmse, features, future_forecast_df