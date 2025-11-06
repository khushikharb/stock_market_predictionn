import streamlit as st
import pandas as pd
from datetime import date

# Import our modular functions
from data_loader import load_alpha_vantage_data, add_technical_indicators
from forecasting import train_prophet_model, train_and_forecast_ml 
from plotting import (
    plot_historical_data, 
    plot_technical_indicators,
    plot_prophet_forecast, 
    plot_prophet_components,
    plot_ml_results,
    plot_ml_forecast
)

# --- Page Configuration ---
st.set_page_config(
    page_title="Stock Market Predictor",
    page_icon="🚀",
    layout="wide"
)

# --- Sidebar ---
st.sidebar.title("Stock Market Predictor 🚀")
st.sidebar.markdown("---")

# API Key Input
api_key = st.sidebar.text_input("Enter your Alpha Vantage API Key", type="password")
st.sidebar.markdown("---")

# Stock and Date Inputs
stocks = ("AAPL", "GOOG", "MSFT", "TSLA", "AMZN", "NFLX", "NVDA")
selected_stock = st.sidebar.selectbox("Select stock for prediction", stocks)
years_to_predict = st.sidebar.slider("Years of prediction:", 1, 5, 1)
period = years_to_predict * 365

# --- Main Application ---
st.title(f"📈 {selected_stock} Stock Analysis & Forecast")

if not api_key:
    st.warning("Please enter your Alpha Vantage API key in the sidebar to start.")
    st.stop()

# --- Create Tabs for UI ---
tab1, tab2, tab3 = st.tabs([
    "📈 Historical Data & TA", 
    "🤖 Prophet Forecast", 
    "🧠 ML Regression Forecast"
])

# --- Tab 1: Historical Data & Technical Analysis ---
with tab1:
    with st.spinner(f"Loading data for {selected_stock}..."):
        # Use caching for data loading here too
        data = load_alpha_vantage_data(selected_stock, api_key) 
    
    if data is None or data.empty:
        st.error("Data could not be loaded for this tab.")
    else:
        with st.spinner("Calculating technical indicators..."):
            # Ensure we pass a copy to avoid modifying cached data
            data_with_ta = add_technical_indicators(data.copy()) 
        
        st.header("Historical Price & Technical Analysis")
        plot_historical_data(data)
        st.subheader("Technical Indicators")
        plot_technical_indicators(data_with_ta)
        st.subheader("Data with Technical Indicators")
        st.dataframe(data_with_ta.tail(10))

# --- Tab 2: Prophet Forecasting ---
with tab2:
    st.header("Time-Series Forecast with Prophet")
    st.markdown("Prophet is a forecasting tool by Facebook. It excels at finding patterns like daily, weekly, and yearly trends (seasonality).")

    with st.spinner(f"Training Prophet model for {selected_stock}..."):
        # Prophet model is cached based on ticker in forecasting.py
        model, forecast = train_prophet_model(selected_stock, api_key, period) 
    
    if model is None:
        st.error(f"Failed to load data or train Prophet model for {selected_stock}.")
    else:
        st.success("Prophet model trained successfully.")
        st.subheader("Prophet Forecast Plot")
        plot_prophet_forecast(model, forecast)
        st.subheader("Prophet Forecast Components")
        plot_prophet_components(model, forecast)

# --- Tab 3: ML Regression Model ---
with tab3:
    st.header("Prediction with Machine Learning (Linear Regression)")
    st.markdown("""
    This model predicts the next day's price based on the 3 previous days' prices.
    First, the **Backtest** shows how well the model performed on past data.
    Second, the **Future Forecast** shows the model's prediction for the next 30 days.
    """)

    with st.spinner(f"Training ML model and generating forecast for {selected_stock}..."):
        # ML model and forecast are cached based on ticker in forecasting.py
        ml_model, plot_df, rmse, features, future_forecast_df = train_and_forecast_ml(selected_stock, api_key) 
    
    if ml_model is None:
        st.error(f"Failed to load data or train ML model for {selected_stock}.")
    else:
        st.success("ML model trained successfully.")
        
        # --- Backtest Section ---
        st.subheader("1. 📊 Model Backtest & Performance")
        st.markdown("This shows how well our model would have performed on *past data* it hadn't seen before.")
        
        st.metric(label="Model Root Mean Squared Error (RMSE)", value=f"${rmse:.2f}")

        with st.expander("❓ What is RMSE and what does this mean?"):
            st.markdown(f"""
            **RMSE** stands for **Root Mean Squared Error**. It's the standard way to measure the error of a prediction model.
            
            * **Simple Analogy:** Think of it like a weather forecast. If the forecast says it will be 25°C and it's actually 27°C, the error is 2°C. RMSE is simply the *average error* of our model.
            
            * **What your number means:** Your model has an RMSE of **${rmse:.2f}**. This means that during the backtest, its predictions were, on average, about **${rmse:.2f}** away from the *actual* stock price.
            
            You can see the "Predicted Price" line (red) in the chart below. It follows the "Actual Price" (blue) very closely, which confirms the model is performing well!
            """)
        
        st.write("**Backtest Plot: Actual vs. Predicted Prices**")
        plot_ml_results(plot_df)
        
        # --- Feature Importance Section ---
        st.subheader("2. 🧠 Model Feature Importance")
        st.markdown("This shows how much the model 'weighs' each of the last 3 days.")
        
        st.markdown("**Linear Regression** (Coefficients)")
        importance_df = pd.DataFrame({
            'Feature': features,
            'Coefficient (Weight)': ml_model.coef_
        })
        st.dataframe(importance_df, use_container_width=True)

        # --- Future Forecast Section ---
        st.subheader("3. 🚀 ML Future Forecast")
        st.markdown("This plot shows the *actual future forecast* for the next 30 days. The model uses its own predictions to project forward.")
        
        with st.spinner(f"Analyzing 30-day trend..."):
            # Need raw data again for the last price (cached)
            data_raw = load_alpha_vantage_data(selected_stock, api_key) 
            if data_raw is not None:
                last_known_price = data_raw['Close'].iloc[-1]
                final_predicted_price = future_forecast_df['Predicted_Close'].iloc[-1]
                
                delta = final_predicted_price - last_known_price
                percent_change = (delta / last_known_price) * 100
                
                if delta > 0:
                    trend = "Bullish Trend"
                else:
                    trend = "Bearish Trend" 
                
                st.markdown(f"**Trend Analysis (Next 30 Days)**")
                col1, col2 = st.columns(2)
                
                # --- THIS IS THE FIX ---
                # Let st.metric handle the color automatically based on the sign of 'delta'
                col1.metric(
                    label="30-Day ML Trend",
                    value=trend,
                    delta=f"{percent_change:.2f}%" 
                    # No delta_color argument needed here
                )
                col2.metric(
                    label="30-Day Price Target",
                    value=f"${final_predicted_price:.2f}",
                    delta=f"${delta:.2f}"
                    # No delta_color argument needed here
                )
                # --- END OF FIX ---
                
                plot_ml_forecast(data_raw, future_forecast_df)
                
                st.write(f"**Forecasted Prices (Next {30} Days)**")
                st.dataframe(future_forecast_df, use_container_width=True)
            else:
                st.error("Could not load raw data for final plot.")