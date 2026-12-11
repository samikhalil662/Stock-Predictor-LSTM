# Reading a stock-price forecast

1. Start the dashboard with `streamlit run frontend.py` from the repository root.
2. Select a company and a target date. The forecast starts after the last date in the selected company's historical CSV.
3. Compare the historical closing prices with the forecast line. Use the **Detailed Predictions** table to inspect the estimates by date.

## How the forecast moves forward

The model uses past closing prices as its input. After predicting a weekday close, it feeds that estimate back into the input window for the next prediction. Forecasts farther from the last recorded close rely on more model-generated values. On weekends, the dashboard carries forward the last estimated close.

## How to check accuracy

Use a chronological holdout. Fit the model and scaler using data through a cutoff date, then forecast the dates after that cutoff and compare the estimates with the actual closes. Compare mean absolute error (MAE) against a simple baseline that repeats the last known close. Use the same dates for both methods and compare short and long forecast horizons separately.
