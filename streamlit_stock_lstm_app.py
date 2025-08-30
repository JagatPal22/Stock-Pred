import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import Dense, LSTM
import streamlit as st
import datetime

# ---------------- Streamlit UI ----------------
st.title("📊 Multi-Stock Price Prediction App (LSTM)")
st.write("Enter stock tickers separated by commas (e.g., AAPL, MSFT, TSLA, RELIANCE.NS)")

# User input (multiple tickers)
tickers_input = st.text_input("Enter stock tickers:", "AAPL, MSFT")

# Date range
start_date = st.date_input("Start Date", datetime.date(2015, 1, 1))
end_date = st.date_input("End Date", datetime.date.today())

# Forecast days
forecast_days = st.slider("How many days to forecast?", min_value=5, max_value=60, value=30, step=5)

tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

# ---------------- Process Each Stock ----------------
for ticker in tickers:
    st.header(f"📈 Stock: {ticker}")

    try:
        df = yf.download(ticker, start=start_date, end=end_date)

        if df.empty:
            st.error(f"❌ No data found for {ticker}. Skipping...")
            continue

        # Ensure dataset has 'Close'
        if 'Close' in df.columns:
            dataset = df[['Close']]
        elif 'Adj Close' in df.columns:
            dataset = df[['Adj Close']].rename(columns={'Adj Close': 'Close'})
        else:
            st.error(f"❌ {ticker} has no 'Close' or 'Adj Close'. Skipping...")
            continue

        # Show last few data points
        st.subheader(f"Raw Data for {ticker}")
        st.write(df.tail())

        # Plot closing price
        st.subheader(f"Closing Price History of {ticker}")
        fig, ax = plt.subplots(figsize=(12,6))
        ax.plot(df['Close'], label=f'{ticker} Close Price')
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.legend()
        st.pyplot(fig)

        # ---------------- Preprocessing ----------------
        scaler = MinMaxScaler(feature_range=(0,1))
        scaled_data = scaler.fit_transform(dataset)

        training_data_len = int(np.ceil(len(scaled_data) * 0.8))

        # Training dataset
        train_data = scaled_data[0:training_data_len, :]
        x_train, y_train = [], []

        for i in range(60, len(train_data)):
            x_train.append(train_data[i-60:i, 0])
            y_train.append(train_data[i, 0])

        x_train, y_train = np.array(x_train), np.array(y_train)
        x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

        # ---------------- Build LSTM ----------------
        model = Sequential()
        model.add(LSTM(50, return_sequences=True, input_shape=(x_train.shape[1],1)))
        model.add(LSTM(50, return_sequences=False))
        model.add(Dense(25))
        model.add(Dense(1))

        # Compile and fit
        model.compile(optimizer='adam', loss='mean_squared_error')
        model.fit(x_train, y_train, batch_size=1, epochs=1, verbose=0)

        # ---------------- Testing ----------------
        test_data = scaled_data[training_data_len - 60:, :]
        x_test, y_test = [], dataset.values[training_data_len:]

        for i in range(60, len(test_data)):
            x_test.append(test_data[i-60:i, 0])

        x_test = np.array(x_test)
        x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

        predictions = model.predict(x_test, verbose=0)
        predictions = scaler.inverse_transform(predictions)

        # ---------------- Visualization ----------------
        train = dataset[:training_data_len]
        valid = dataset[training_data_len:]
        valid['Predictions'] = predictions

        st.subheader(f"Predicted vs Actual Closing Price for {ticker}")
        fig2, ax2 = plt.subplots(figsize=(12,6))
        ax2.plot(train['Close'], label='Training Data')
        ax2.plot(valid['Close'], label='Actual Price')
        ax2.plot(valid['Predictions'], label='Predicted Price')
        ax2.set_xlabel("Date")
        ax2.set_ylabel("Price")
        ax2.legend()
        st.pyplot(fig2)

        st.subheader(f"Prediction Results for {ticker}")
        st.write(valid.tail())

              # ---------------- Future Forecast ----------------
        st.subheader(f"🔮 {forecast_days}-Day Future Forecast for {ticker}")

        last_60_days = scaled_data[-60:]
        forecast_input = last_60_days.reshape(1, -1).tolist()[0]

        forecast_output = []

        for _ in range(forecast_days):
            X = np.array(forecast_input[-60:])
            X = np.reshape(X, (1, 60, 1))
            pred = model.predict(X, verbose=0)
            forecast_output.append(pred[0,0])
            forecast_input.append(pred[0,0])

        forecast_output = scaler.inverse_transform(np.array(forecast_output).reshape(-1,1))

        # Create future dates
        last_date = df.index[-1]
        future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=forecast_days)

        forecast_df = pd.DataFrame(forecast_output, index=future_dates, columns=["Forecast"])

        # ---------------- Improved Forecast Plot ----------------
        fig3, ax3 = plt.subplots(figsize=(12,6))

        # Plot last 200 days for context
        ax3.plot(dataset['Close'].iloc[-200:], label='Historical Price', color="blue")

        # Plot forecast prices
        ax3.plot(forecast_df.index, forecast_df['Forecast'], label=f'{forecast_days}-Day Forecast',
                 linestyle='dashed', color='orange')

        # Vertical line separating history & forecast
        ax3.axvline(x=last_date, color='red', linestyle='--', label="Forecast Start")

        ax3.set_title(f"{ticker} Stock Price Prediction", fontsize=14)
        ax3.set_xlabel("Date")
        ax3.set_ylabel("Price")
        ax3.legend()

        st.pyplot(fig3)

        # Show forecast table
        st.write("📊 Forecasted Prices:")
        st.dataframe(forecast_df)


    except Exception as e:
        st.error(f"⚠️ Error with {ticker}: {e}")
