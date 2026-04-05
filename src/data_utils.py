import yfinance as yf
import pandas as pd
from finta import TA  # Switched from pandas_ta to finta
from sklearn.preprocessing import StandardScaler
import numpy as np

def get_ai_ready_data(symbol="^NSEI", period="10y"):
    # 1. Download Data
    df = yf.download(symbol, period=period, interval="1d")
    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

    # 2. Feature Engineering with finta
    df['returns'] = df['Close'].pct_change()
    df['rsi'] = TA.RSI(df)
    df['macd'] = TA.MACD(df)['MACD']
    # Volatility (Standard Deviation of returns)
    df['volatility'] = df['returns'].rolling(window=5).std()
    
    # 3. Clean and Scale
    features = ['returns', 'rsi', 'macd', 'volatility']
    df.dropna(inplace=True)
    
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df[features]), 
                             columns=features, 
                             index=df.index)
    
    return df_scaled, df['Close'], scaler

# Test run
try:
    features_df, price_df, scaler = get_ai_ready_data()
    print("Success! Data is ready for the AI. 🚀")
    print(features_df.head())
except Exception as e:
    print(f"Error: {e}")