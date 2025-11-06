# 🚀 Advanced Stock Forecaster 📈

A Streamlit web application for analyzing historical stock data, calculating technical indicators, and generating forecasts using both Prophet and a Machine Learning (Linear Regression) model.

## ✨ Features

* **Historical Data Visualization:** Plots historical closing prices and trading volume.
* **Technical Analysis (TA):** Calculates and plots Simple Moving Averages (SMA 50, SMA 200) and Relative Strength Index (RSI).
* **Prophet Forecasting:** Uses Facebook's Prophet library to generate a time-series forecast, showing long-term trends and seasonal patterns.
* **Machine Learning Prediction:**
    * Trains a Linear Regression model based on the previous 3 days' closing prices.
    * Provides a **backtest** plot showing how well the model performed on past data.
    * Calculates the **RMSE** (Root Mean Squared Error) to quantify the model's backtest accuracy.
    * Displays **feature importance** (coefficients) to show how the model weighs past prices.
    * Generates a **30-day recursive forecast** using the trained ML model.
* **Trend Analysis:** Analyzes the 30-day ML forecast to provide a **Bullish** or **Bearish** outlook with percentage change and a price target.
* **Modular Code:** Organized into separate Python files for data loading, forecasting, plotting, and the main app logic.
* **Interactive Interface:** Built with Streamlit, allowing users to select stocks and view results dynamically.

## 📁 Project Structure
