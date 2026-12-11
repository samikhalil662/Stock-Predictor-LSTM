# Stock Price Prediction System (LSTM)

A **Time-Series Forecasting System** built with PyTorch and Streamlit. This system uses Long Short-Term Memory (LSTM) networks to predict future stock prices for five companies **PTC, PSO, KML, BOP, and HASCOL**.

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

---

## 🚀 Key Features

- **Univariate Forecasting**: Optimized LSTM models trained exclusively on historical closing prices for stable future predictions.
- **Interactive Dashboard**: A modern, dark-themed Streamlit UI with metrics from the latest record in the selected CSV and detailed visualizations.
- **Smart Training**:
  - **Early Stopping**: Prevents overfitting by monitoring validation loss.
  - **Learning Rate Scheduling**: Automatically adjusts learning rates for optimal convergence.
- **Multi-Stock Support**: Individual models tailored for each company (PTC, PSO, KML, BOP, HASCOL).
- **Weekend Awareness**: Intelligent prediction logic that carries over Friday's close price to weekends, ensuring continuous charts.

## 🛠️ Technology Stack

- **Backend**: PyTorch (LSTM Neural Networks)
- **Frontend**: Streamlit
- **Data Engineering**: Pandas, NumPy, Scikit-Learn
- **Visualization**: Plotly (Interactive Charts)
- **Progress Monitoring**: TQDM

## 📂 Project Structure

```text
├── models/                     # Saved model checkpoints (.pt) and scalers (.pkl)
├── Stock_Price_Prediction.ipynb # Data processing and training pipeline
├── frontend.py                  # Streamlit dashboard application
├── Report.md                    # Detailed project report
├── *.csv                        # Historical stock data files
└── README.md                    # You are here!
```

## ⚙️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/samikhalil662/Stock-Predictor-LSTM.git
   cd Stock-Predictor-LSTM
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 📖 Usage Guide

### 1. Training the Models
Open and run all cells in `Stock_Price_Prediction.ipynb`. This notebook performs:
- Data preprocessing and univariate scaling.
- Training for each company with **Early Stopping**.
- Exporting trained models and scalers to the `models/` directory.

### 2. Launching the Dashboard
With the selected company's checkpoint and scaler in `models/`, start the Streamlit app:
```bash
streamlit run frontend.py
```
Wait for the local URL (usually `http://localhost:8501`) to appear in your terminal.

### 3. Reading the Forecast

Select a company and a target date in the dashboard. The last recorded close comes from the bundled historical CSV. The date picker uses that record as its starting point. The [forecast guide](docs/forecast-guide.md) explains how the model predicts multiple days ahead, handles weekends, and can be evaluated against a simple baseline.

## 📊 Model Performance
The models utilize stacked LSTM layers with ~207,000 trainable parameters. Training monitors **Mean Squared Error (MSE)** and uses the **Adam optimizer**. See the forecast guide for evaluating accuracy on held-out data.

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

