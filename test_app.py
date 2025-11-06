import streamlit as st
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly
from alpha_vantage.timeseries import TimeSeries  # This is the new library
from plotly import graph_objs as go
from datetime import date
import warnings

# Suppress Prophet's informational messages
warnings.filterwarnings('ignore', category=FutureWarning, module='prophet.forecaster')

# --- Page Configuration ---
st.set_page_config(
    page_title="Stock Forecast Report",
    page_icon="📈",
    layout="wide"
)

# --- Helper Functions (Cached) ---

@st.cache_data
def load_data(ticker, api_key):
    """
    Loads historical stock data using the Alpha Vantage API.
    """
    try:
        ts = TimeSeries(key=api_key, output_format='pandas')
        
        # --- FIX 1 ---
        # Use 'get_daily' (free) instead of 'get_daily_adjusted' (premium)
        data, meta_data = ts.get_daily(symbol=ticker, outputsize='full')
        
        data.reset_index(inplace=True) # Move the date index to a column
        
        # --- FIX 2 ---
        # Rename '4. close' (free) instead of '5. adjusted close' (premium)
        data = data.rename(columns={
            'date': 'Date',
            '4. close': 'Close'
        })
        
        # Convert columns to the correct types
        data['Date'] = pd.to_datetime(data['Date'])
        data['Close'] = data['Close'].astype(float)
        
        # Sort data to be chronological
        data.sort_values(by='Date', ascending=True, inplace=True)
        
        return data
        
    except Exception as e:
        # This will catch errors if the API key is wrong or the ticker is bad
        st.error(f"Error loading data from Alpha Vantage: {e}")
        st.info("Please make sure your API key is correct and the stock ticker is valid.")
        return None

@st.cache_data
def train_and_forecast(_df_train, _period):
    """
    Trains a Prophet model and returns the model and forecast.
    """
    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=True
    )
    model.fit(_df_train)
    future = model.make_future_dataframe(periods=_period)
    forecast = model.predict(future)
    return model, forecast

def plot_historical_data(data):
    """
    Plots the historical stock close price.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=data['Date'],
        y=data['Close'],
        name="Close Price",
        line=dict(color='blue')
    ))
    fig.update_layout(
        title_text="Historical Stock Price (from Alpha Vantage)",
        xaxis_title="Date",
        yaxis_title="Stock Price (USD)",
        xaxis_rangeslider_visible=True
    )
    st.plotly_chart(fig, use_container_width=True)

# --- Sidebar ---
st.sidebar.title("Stock Predictor 📈")
st.sidebar.markdown("---")

# Input for the API Key
api_key = st.sidebar.text_input("Enter your Alpha Vantage API Key", type="password")
st.sidebar.markdown("---")

# --- Sidebar Inputs ---
stocks = ("AAPL", "GOOG", "MSFT", "TSLA", "AMZN", "NFLX", "NVDA")
selected_stock = st.sidebar.selectbox("Select stock for prediction", stocks)
years_to_predict = st.sidebar.slider("Years of prediction:", 1, 5, 1)
period = years_to_predict * 365

# --- Main Application ---
st.title(f"{selected_stock} Stock Forecast Report")

# Check if API key has been entered
if not api_key:
    st.warning("Please enter your Alpha Vantage API key in the sidebar to load data.")
    st.stop()

# 1. Load Data
with st.spinner(f"Loading data for {selected_stock} from Alpha Vantage..."):
    # Pass the API key to the load function
    data = load_data(selected_stock, api_key)

# Check if data loading failed
if data is None or data.empty:
    st.error("Data could not be loaded. Check your API key or stock symbol.")
    st.stop()
else:
    st.success(f"Successfully loaded data for {selected_stock}.")

# 2. Display Historical Data
st.subheader("1. Historical Data")
st.write(f"Showing raw data for **{selected_stock}** (latest 5 days).")
st.dataframe(data.tail())

plot_historical_data(data)

# 3. Prepare Data for Prophet
df_train = data[['Date', 'Close']].copy()
df_train = df_train.rename(columns={"Date": "ds", "Close": "y"})
df_train['y'] = df_train['y'].astype(float) # Ensure correct type

# Check for sufficient data
if len(df_train) < 10:
    st.error("Not enough data to train the model.")
    st.stop()

# 4. Train Model & Generate Forecast
st.subheader("2. Prophet Model Forecast")
with st.spinner("Training model and generating forecast..."):
    model, forecast = train_and_forecast(df_train, period)

st.success("Model trained and forecast generated successfully.")

# Display the future-only part of the forecast
st.write("Future Forecast Data (Sample)")
forecast_future = forecast[forecast['ds'] > df_train['ds'].max()]
st.dataframe(forecast_future[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())

# 5. Plot Forecast
st.write("Full Forecast Plot (Historical Data + Future Prediction)")
fig_forecast = plot_plotly(model, forecast)
fig_forecast.update_layout(
    title_text="Forecast Plot",
    xaxis_title="Date",
    yaxis_title="Forecasted Price (USD)"
)
st.plotly_chart(fig_forecast, use_container_width=True)

# 6. Plot Forecast Components
st.subheader("3. Forecast Components")
st.write("These plots show the model's understanding of patterns in the data.")
fig_components = model.plot_components(forecast)
st.write(fig_components)