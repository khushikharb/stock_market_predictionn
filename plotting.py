import streamlit as st
import plotly.graph_objs as go
from prophet.plot import plot_plotly

def plot_historical_data(data):
    """
    Plots historical stock data (Close price and Volume).
    """
    # Plot Close Price
    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(
        x=data['Date'],
        y=data['Close'],
        name="Close Price",
        line=dict(color='blue')
    ))
    fig_price.update_layout(
        title_text="Historical Stock Price",
        xaxis_title="Date",
        yaxis_title="Stock Price (USD)",
        xaxis_rangeslider_visible=True
    )
    st.plotly_chart(fig_price, use_container_width=True)

    # Plot Volume
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Bar(
        x=data['Date'],
        y=data['Volume'],
        name="Volume",
        marker_color='red'
    ))
    fig_vol.update_layout(
        title_text="Historical Volume",
        xaxis_title="Date",
        yaxis_title="Volume",
        xaxis_rangeslider_visible=True
    )
    st.plotly_chart(fig_vol, use_container_width=True)

def plot_technical_indicators(data_with_ta):
    """
    Plots the Close price with its Simple Moving Averages (SMAs).
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=data_with_ta['Date'],
        y=data_with_ta['Close'],
        name="Close Price",
        line=dict(color='blue', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=data_with_ta['Date'],
        y=data_with_ta['SMA_50'],
        name="SMA 50",
        line=dict(color='orange', width=1.5, dash='dash')
    ))
    fig.add_trace(go.Scatter(
        x=data_with_ta['Date'],
        y=data_with_ta['SMA_200'],
        name="SMA 200",
        line=dict(color='red', width=1.5, dash='dash')
    ))
    fig.update_layout(
        title_text="Price with Simple Moving Averages (SMA)",
        xaxis_title="Date",
        yaxis_title="Stock Price (USD)",
        xaxis_rangeslider_visible=True
    )
    st.plotly_chart(fig, use_container_width=True)

def plot_prophet_forecast(model, forecast):
    """
    Plots the Prophet forecast.
    """
    fig_forecast = plot_plotly(model, forecast)
    fig_forecast.update_layout(
        title_text="Prophet Forecast",
        xaxis_title="Date",
        yaxis_title="Forecasted Price (USD)"
    )
    st.plotly_chart(fig_forecast, use_container_width=True)
    
def plot_prophet_components(model, forecast):
    """
    Plots the Prophet forecast components (trend, seasonality).
    """
    st.write("Forecast Components")
    fig_components = model.plot_components(forecast)
    st.write(fig_components)
    
def plot_ml_results(plot_df):
    """
    REVERTED: Plots the single Linear Regression model's test results.
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=plot_df['Date'],  
        y=plot_df['Actual'],
        name="Actual Price",
        line=dict(color='blue', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=plot_df['Date'],
        y=plot_df['Predicted'],
        name="Predicted Price",
        line=dict(color='red', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title_text="Linear Regression: Actual vs. Predicted (on Test Data)",
        xaxis_title="Date",
        yaxis_title="Stock Price (USD)"
    )
    st.plotly_chart(fig, use_container_width=True)

def plot_ml_forecast(historical_data, forecast_data):
    """
    Plots the historical price and the new ML forecast.
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=historical_data['Date'],
        y=historical_data['Close'],
        name="Historical Price",
        line=dict(color='blue', width=2)
    ))
    
    # Renamed for clarity
    fig.add_trace(go.Scatter(
        x=forecast_data['Date'],
        y=forecast_data['Predicted_Close'],
        name="ML Forecast", 
        line=dict(color='red', width=2, dash='dash')
    ))
    
    fig.update_layout(
        # Renamed for clarity
        title_text="Linear Regression: Future Forecast",
        xaxis_title="Date",
        yaxis_title="Stock Price (USD)",
        xaxis_rangeslider_visible=True
    )
    st.plotly_chart(fig, use_container_width=True)