import streamlit as st
from plotly import graph_objs as go
import yfinance as yf
import pandas as pd
from prophet import Prophet

@st.cache_data
def load_data(ticker, start, end):
    try:
        data = yf.download(ticker, start, end, auto_adjust=True)
        data.reset_index(inplace=True)
        return data
    except Exception as e:
        st.error(f"Error loading data for {ticker}: {str(e)}")
        return None

# FIX 4: Create a new cached function for model training
@st.cache_data
def get_forecast(stock, start, end, period):
    """
    Loads, cleans, trains, and predicts a forecast for a single stock.
    This entire function is cached to prevent re-training on every app interaction.
    """
    single_data = load_data(stock, start, end)
    
    # Data validation
    required_cols = {'Date', 'Close'}
    if single_data is None or single_data.empty or not required_cols.issubset(single_data.columns):
        return None  # Return None if data is bad

    # Data cleaning
    df_train_c = single_data.loc[:, ["Date", "Close"]].copy()
    df_train_c.rename(columns={"Date": "ds", "Close": "y"}, inplace=True)
    df_train_c['ds'] = pd.to_datetime(df_train_c['ds'], errors='coerce')
    df_train_c['y'] = pd.to_numeric(df_train_c['y'], errors='coerce')
    df_train_c.dropna(subset=['ds', 'y'], inplace=True)

    if df_train_c.empty:
        return None  # Return None if no valid data

    try:
        # Model training & prediction
        model_c = Prophet()
        model_c.fit(df_train_c)
        future_c = model_c.make_future_dataframe(periods=period)
        forecast_c = model_c.predict(future_c)
        
        # Filter to only future dates
        end_date_datetime = pd.to_datetime(end)
        forecast_c = forecast_c[forecast_c['ds'] >= end_date_datetime]
        
        return forecast_c
    except Exception as e:
        st.error(f"Error training model for {stock}: {e}")
        return None

def plot_data(data):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Open'], name="stock_open"))
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Close'], name="stock_close"))
    fig.update_layout(title_text="Stock Prices Over Time", xaxis_rangeslider_visible=True)
    st.plotly_chart(fig, use_container_width=True)

def plot_multiple_data(data, stock_names):
    fig = go.Figure()
    
    # FIX 5: Make sure data and stock_names have the same length
    if len(data) != len(stock_names):
        st.error("Data and stock name lists have different lengths. Cannot plot comparison.")
        return

    for i, stock_data in enumerate(data):
        fig.add_trace(go.Scatter(x=stock_data['ds'], y=stock_data['yhat'], name=f"{stock_names[i]}"))
    fig.update_layout(title_text="Forecast Comparison", xaxis_rangeslider_visible=True)
    st.plotly_chart(fig, use_container_width=True)

def plot_volume(data):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Volume'], name="stock_volume"))
    fig.update_layout(title_text="Stock Volume Over Time", xaxis_rangeslider_visible=True)
    st.plotly_chart(fig, use_container_width=True)