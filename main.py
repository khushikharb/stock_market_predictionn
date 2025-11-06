import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu
from datetime import date
from prophet import Prophet
from prophet.plot import plot_plotly
from time import sleep

# Import the new cached function 'get_forecast' from services
from services import load_data, plot_data, plot_multiple_data, plot_volume, get_forecast

# Set page config
st.set_page_config(layout="wide", page_title="Forcastify", page_icon="📈")

# --- Sidebar ---
st.sidebar.markdown(
    "<h1 style='text-align: center; font-size: 30px;'><b>Forcasti.</b><b style='color: orange'>fy</b></h1>", unsafe_allow_html=True)
st.sidebar.title("Options")

# FIX 1: Use static string keys. Using uuid was breaking the app's state.
start_date = st.sidebar.date_input("Start date", date(2018, 1, 1), key="start_date")
end_date = st.sidebar.date_input("End date", date.today(), key="end_date")

stocks = ("AAPL", "GOOG", "MSFT", "GME", "AMC", "TSLA", "AMZN", "NFLX", "NVDA", "AMD", "PYPL")
selected_stock = st.sidebar.selectbox("Select stock for prediction", stocks)
selected_stocks = st.sidebar.multiselect("Select stocks for comparison", stocks)
years_to_predict = st.sidebar.slider("Years of prediction:", 1, 5)
period = years_to_predict * 365

# --- Main Page ---
st.markdown("<h1 style='text-align: center;'>Stock Forecast App 📈</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align: center;'><b>Forcasti.</b><b style='color: orange'>fy</b> is a simple web app for stock price prediction using Prophet.</p>",
    unsafe_allow_html=True)

selected_tab = option_menu(
    menu_title=None,
    options=["Dataframes", "Plots", "Statistics", "Forecasting", "Comparison"],
    icons=["table", "bar-chart", "calculator", "graph-up-arrow", "arrow-down-up"],
    menu_icon="📊",
    default_index=0,
    orientation="horizontal",
)

# --- Data Loading and Cleaning ---
with st.spinner("Loading data..."):
    data = load_data(selected_stock, start_date, end_date)

# FIX 2: Removed unnecessary sleep() calls
success_message = st.success("Data loaded successfully!")
sleep(0.5)  # Short sleep for user experience
success_message.empty()

# Check if data is valid
required_cols = {'Date', 'Close'}
if data is None or data.empty or not required_cols.issubset(data.columns):
    st.error("Downloaded stock data is empty or missing required columns. Try a different stock or date range.")
    st.stop()

# Prepare data for Prophet
df_train = data.loc[:, ["Date", "Close"]].copy()
df_train.rename(columns={"Date": "ds", "Close": "y"}, inplace=True)
df_train['ds'] = pd.to_datetime(df_train['ds'], errors='coerce')
df_train['y'] = pd.to_numeric(df_train['y'], errors='coerce')
df_train.dropna(subset=['ds', 'y'], inplace=True)

if df_train.empty:
    st.error("No valid time series data after cleaning. Try a different stock or range.")
    st.stop()

# --- Model Training ---
# This model is for the main 'Forecasting' tab
model = Prophet()
model.fit(df_train)
future = model.make_future_dataframe(periods=period)
# FIX 3: Get the full forecast first for plotting
full_forecast = model.predict(future)


# --- Tab Content ---

if selected_tab == "Dataframes":
    st.markdown(f"<h2><span style='color: orange;'>{selected_stock} Historical Data</span></h2>", unsafe_allow_html=True)
    st.dataframe(data.drop(columns=['Adj Close', 'Volume'], errors='ignore'), use_container_width=True)
    st.markdown(f"<h2><span style='color: orange;'>{selected_stock} Forecast Data</span></h2>", unsafe_allow_html=True)

    # FIX 3 (Continued): Filter the forecast HERE, only for the dataframe view
    end_date_datetime = pd.to_datetime(end_date)
    filtered_forecast = full_forecast[full_forecast['ds'] >= end_date_datetime]

    result_cols = ['ds', 'yhat', 'yhat_lower', 'yhat_upper', 'trend']
    result_cols = [col for col in result_cols if col in filtered_forecast.columns]
    new_forecast = filtered_forecast[result_cols].rename(
        columns={"ds": "Date", "yhat": "Close", "yhat_lower": "Close Lower", "yhat_upper": "Close Upper"})
    st.dataframe(new_forecast, use_container_width=True)

if selected_tab == "Plots":
    plot_data(data)
    plot_volume(data)

if selected_tab == "Statistics":
    stats_data = data.drop(columns=['Date', 'Adj Close', 'Volume'], errors='ignore')
    st.table(stats_data.describe())

if selected_tab == "Forecasting":
    # FIX 3 (Continued): Use the 'full_forecast' for plotting
    st.markdown(f"<h2><span style='color: orange;'>{selected_stock} Forecast Plot</span></h2>", unsafe_allow_html=True)
    forecast_plot = plot_plotly(model, full_forecast)
    st.plotly_chart(forecast_plot, use_container_width=True)

    st.markdown(f"<h2><span style='color: orange;'>{selected_stock} Forecast Components</span></h2>", unsafe_allow_html=True)
    components = model.plot_components(full_forecast)
    st.write(components)

if selected_tab == "Comparison":
    # FIX 4: Use the new cached 'get_forecast' function from services.py
    if selected_stocks:
        with st.spinner("Training comparison models... This may take a moment."):
            forcasted_data = []
            valid_stocks = []  # To handle failed stocks

            for stock in selected_stocks:
                # This function is now cached in services.py
                forecast_c = get_forecast(stock, start_date, end_date, period)

                if forecast_c is not None and not forecast_c.empty:
                    forcasted_data.append(forecast_c)
                    valid_stocks.append(stock)  # Only add name if successful
                else:
                    st.warning(f"Could not generate forecast for {stock}.")

            if forcasted_data:
                # Pass the 'valid_stocks' list to match the data
                plot_multiple_data(forcasted_data, valid_stocks)
    else:
        st.warning("Please select at least one stock for comparison.")