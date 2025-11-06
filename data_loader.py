import streamlit as st
import pandas as pd
from alpha_vantage.timeseries import TimeSeries
import ta # Technical Analysis library

@st.cache_data
def load_alpha_vantage_data(ticker, api_key):
    """
    Loads historical stock data using the Alpha Vantage API.
    Uses the free 'get_daily' endpoint.
    """
    try:
        ts = TimeSeries(key=api_key, output_format='pandas')
        data, meta_data = ts.get_daily(symbol=ticker, outputsize='full')
        
        data.reset_index(inplace=True)
        
        # Rename columns for consistency
        data = data.rename(columns={
            'date': 'Date',
            '1. open': 'Open',
            '2. high': 'High',
            '3. low': 'Low',
            '4. close': 'Close',
            '5. volume': 'Volume'
        })
        
        # Convert columns to correct types
        data['Date'] = pd.to_datetime(data['Date'])
        
        # Convert all price/volume columns to numeric, handling errors
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            data[col] = pd.to_numeric(data[col], errors='coerce')
            
        data.sort_values(by='Date', ascending=True, inplace=True)
        return data
        
    except Exception as e:
        st.error(f"Error loading data from Alpha Vantage: {e}")
        st.info("Please make sure your API key is correct and the stock ticker is valid.")
        return None

@st.cache_data
def add_technical_indicators(df):
    """
    Calculates technical indicators (SMA, RSI) and adds them to the dataframe.
    """
    # Simple Moving Average (SMA)
    df['SMA_50'] = ta.trend.sma_indicator(df['Close'], window=50)
    df['SMA_200'] = ta.trend.sma_indicator(df['Close'], window=200)
    
    # Relative Strength Index (RSI)
    df['RSI'] = ta.momentum.rsi(df['Close'], window=14)
    
    # Drop rows with NaN values created by the indicators
    df.dropna(inplace=True)
    
    return df