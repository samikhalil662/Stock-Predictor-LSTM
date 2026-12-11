import streamlit as st
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import plotly.graph_objects as go
from datetime import timedelta
from pathlib import Path
import pickle

# Page configuration
st.set_page_config(page_title="Stock Price Predictor", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for modern UI
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: white;
        text-align: center;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.4);
        margin: 1rem 0;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
    }
    .metric-label {
        font-size: 1rem;
        opacity: 0.9;
    }
    .trend-up { color: #00d26a; }
    .trend-down { color: #ff6b6b; }
    .stButton>button {
        width: 100%;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 0.5rem;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
    }
</style>
""", unsafe_allow_html=True)


# LSTM Model Definition (must match training model)
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        out = self.dropout(last_output)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out


# Company files mapping
COMPANY_FILES = {
    'PTC': 'PTC Stocks.csv',
    'PSO': 'PSO Stocks .csv',
    'KML': 'KML Stocks.csv',
    'BOP': 'BOP Stocks.csv',
    'HASCOL': 'HASCOL Stocks.csv'
}

PROJECT_DIR = Path(__file__).resolve().parent
SEQUENCE_LENGTH = 60


@st.cache_data
def load_stock_data(filepath):
    """Load and parse stock data from CSV file."""
    df = pd.read_csv(PROJECT_DIR / filepath)
    df['DATE'] = pd.to_datetime(df['DATE'], format='%b %d, %Y')
    
    numeric_cols = ['OPEN', 'HIGH', 'LOW', 'CLOSE', 'VOLUME']
    for col in numeric_cols:
        if df[col].dtype == 'object':
            df[col] = df[col].str.replace(',', '').astype(float)
        else:
            df[col] = df[col].astype(float)
    
    df = df.sort_values('DATE').reset_index(drop=True)
    df = df.ffill().dropna(subset=['DATE', 'CLOSE']).reset_index(drop=True)
    if len(df) < SEQUENCE_LENGTH:
        raise ValueError(f"At least {SEQUENCE_LENGTH} price records are required.")
    if not np.isfinite(df['CLOSE']).all() or (df['CLOSE'] <= 0).any():
        raise ValueError("Closing prices must be finite and greater than zero.")
    return df


@st.cache_resource
def load_model_and_scaler(company):
    """Load trained model and scaler for a company."""
    model = LSTMModel(input_size=1, hidden_size=128, num_layers=2, dropout=0.2)
    model.load_state_dict(torch.load(PROJECT_DIR / 'models' / f'{company}_model.pt', map_location='cpu', weights_only=True))
    model.eval()
    
    with open(PROJECT_DIR / 'models' / f'{company}_scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    return model, scaler


def predict_future(model, scaled_data, scaler, last_date, target_date, seq_length):
    """Predict stock prices up to the target date including all calendar days."""
    model.eval()
    
    if target_date <= last_date:
        return None, None, "Target date must be after the last known date."
    
    current_sequence = scaled_data[-seq_length:].copy()
    predictions = []
    prediction_dates = []
    
    # Store the last predicted value to carry over weekends
    last_scaled_pred = current_sequence[-1, 0]  # Close is now at index 0
    current_date = last_date
    
    with torch.no_grad():
        while current_date < target_date:
            current_date = current_date + timedelta(days=1)
            
            # Only run the model on weekdays (0-4 are Mon-Fri)
            if current_date.weekday() < 5:
                input_seq = torch.FloatTensor(current_sequence).unsqueeze(0)
                pred = model(input_seq).numpy()[0, 0]
                
                # Update sequence for next prediction (univariate - single value)
                new_row = np.array([[pred]])
                current_sequence = np.vstack([current_sequence[1:], new_row])
                
                last_scaled_pred = pred
            
            # Record the date and the current price (carried over if weekend)
            prediction_dates.append(current_date)
            predictions.append(last_scaled_pred)
    
    # Inverse transform all predictions at once (univariate)
    predictions_scaled = np.array(predictions).reshape(-1, 1)
    if not np.isfinite(predictions_scaled).all():
        return None, None, "The model returned a non-finite forecast."
    predictions_actual = scaler.inverse_transform(predictions_scaled).flatten()
    
    return prediction_dates, predictions_actual, None


# ==================== MAIN APP ====================

st.markdown('<h1 class="main-header">Stock Price Predictor</h1>', unsafe_allow_html=True)
st.markdown("<p style='text-align:center; font-size:1.2rem; color:#666;'>LSTM Neural Network</p>", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("Settings")
    company = st.selectbox("Select Company", list(COMPANY_FILES.keys()))
    
    try:
        df = load_stock_data(COMPANY_FILES[company])
    except (OSError, KeyError, ValueError) as error:
        st.error(f"Could not load historical prices for {company}. {error}")
        st.stop()
    last_date = df['DATE'].max()
    
    st.info(f"Last available date: {last_date.strftime('%Y-%m-%d')}")
    
    min_date = last_date + timedelta(days=1)
    max_date = last_date + timedelta(days=365)
    target_date = st.date_input(
        "Select Target Date", 
        value=min_date, 
        min_value=min_date, 
        max_value=max_date
    )
    target_date = pd.Timestamp(target_date)
    
    predict_btn = st.button("Predict", use_container_width=True)

# Metrics row
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Last Recorded Close", f"Rs. {df['CLOSE'].iloc[-1]:.2f}")
with col2:
    change = df['CLOSE'].iloc[-1] - df['CLOSE'].iloc[-2]
    pct_change = (change / df['CLOSE'].iloc[-2]) * 100
    st.metric("Change Since Prior Close", f"Rs. {change:.2f}", delta=f"{pct_change:.2f}%")
with col3:
    latest_volume = df['VOLUME'].iloc[-1]
    st.metric("Last Recorded Volume", f"{latest_volume:,.0f}" if pd.notna(latest_volume) else "Unavailable")

# Prediction logic
if predict_btn:
    with st.spinner("Loading model and generating predictions..."):
        try:
            model, scaler = load_model_and_scaler(company)
            feature_cols = ['CLOSE']
            scaled_data = scaler.transform(df[feature_cols].values)
            
            dates, preds, error = predict_future(
                model, scaled_data, scaler, last_date, target_date, SEQUENCE_LENGTH
            )
            
            if error:
                st.error(error)
            else:
                st.success("✅ Prediction completed!")
                
                # Prediction result card
                predicted_price = preds[-1]
                price_change = predicted_price - df['CLOSE'].iloc[-1]
                trend = {1: "↑", 0: "→", -1: "↓"}[np.sign(price_change)]
                trend_color = {1: "trend-up", 0: "", -1: "trend-down"}[np.sign(price_change)]
                pct_change = (price_change / df['CLOSE'].iloc[-1]) * 100
                
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Predicted Price for {target_date.strftime('%Y-%m-%d')}</div>
                    <div class="metric-value">Rs. {predicted_price:.2f} <span class="{trend_color}">{trend}</span></div>
                    <div class="metric-label">Change: Rs. {price_change:.2f} ({pct_change:.2f}%)</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Interactive chart
                fig = go.Figure()
                
                # Historical data (last 90 records)
                hist_df = df.tail(90)
                fig.add_trace(go.Scatter(
                    x=hist_df['DATE'], 
                    y=hist_df['CLOSE'],
                    mode='lines', 
                    name='Historical',
                    line=dict(color='#667eea', width=2)
                ))
                
                # Predictions
                fig.add_trace(go.Scatter(
                    x=dates, 
                    y=preds,
                    mode='lines+markers', 
                    name='Predicted',
                    line=dict(color='#00d26a', width=2, dash='dash'),
                    marker=dict(size=8)
                ))
                
                fig.update_layout(
                    title=f'{company} Stock Price Prediction',
                    xaxis_title='Date',
                    yaxis_title='Price (Rs.)',
                    template='plotly_dark',
                    height=500,
                    hovermode='x unified'
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Prediction table
                st.subheader("Detailed Predictions")
                pred_df = pd.DataFrame({
                    'Date': [d.strftime('%Y-%m-%d') for d in dates], 
                    'Predicted Close': [f"Rs. {p:.2f}" for p in preds]
                })
                st.dataframe(pred_df, use_container_width=True)
                
        except FileNotFoundError:
            st.error("❌ Model files not found. Please run the notebook to train models first.")
            st.info("Make sure the 'models' directory exists with trained model files.")
        except Exception as e:
            st.error(f"Error: {str(e)}")

else:
    # Show historical line chart
    st.subheader(f"{company} Historical Performance (Last 90 Records)")
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['DATE'].tail(90), 
        y=df['CLOSE'].tail(90),
        mode='lines', 
        name='Close Price',
        line=dict(color='#667eea', width=3)
    ))
    
    fig.update_layout(
        template='plotly_dark', 
        height=500,
        xaxis_title='Date',
        yaxis_title='Price (Rs.)',
        hovermode='x unified',
        showlegend=True
    )
    
    st.plotly_chart(fig, use_container_width=True)
