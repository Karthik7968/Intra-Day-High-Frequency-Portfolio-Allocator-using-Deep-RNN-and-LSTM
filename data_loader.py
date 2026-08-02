import yfinance as yf
import pandas as pd
import numpy as np

def fetch_data(ticker, period='730d', interval='1h'):
    """Fetches high-frequency intraday market data from Yahoo Finance."""
    print(f"Fetching intraday data for {ticker} (Interval: {interval})...")
    df = yf.download(ticker, period=period, interval=interval)
    
    # Fallback to shorter periods if Yahoo rejects the request (newer listings)
    if df.empty and interval == '1h':
        for fallback_period in ['365d', '180d', '60d']:
            print(f"  Retrying with period={fallback_period}...")
            df = yf.download(ticker, period=fallback_period, interval=interval)
            if not df.empty:
                break
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
        
    # Standardize index timezone conversion explicitly for output formatting 
    if str(df.index.tzinfo) == 'UTC':
        df.index = df.index.tz_convert('Asia/Kolkata')
        
    return df

def compute_indicators(df):
    """
    Compute technical indicators from a DataFrame with 'Close' and optionally 'Volume'.
    Can be called during both training and the prediction loop.
    """
    df = df.copy()
    
    # RSI (14-period)
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=14, min_periods=14).mean()
    avg_loss = loss.rolling(window=14, min_periods=14).mean()
    rs = avg_gain / avg_loss
    df['RSI_14'] = 100 - (100 / (1 + rs))
    
    # MACD Histogram (MACD line - Signal line)
    ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = macd_line - signal_line
    
    # Bollinger %B (position within Bollinger Bands, 0-1 range)
    sma_20 = df['Close'].rolling(window=20).mean()
    std_20 = df['Close'].rolling(window=20).std()
    upper_band = sma_20 + 2 * std_20
    lower_band = sma_20 - 2 * std_20
    band_width = upper_band - lower_band
    df['BB_Pct'] = (df['Close'] - lower_band) / band_width.replace(0, 1)
    
    # SMA 20
    df['SMA_20'] = sma_20
    
    # EMA 12
    df['EMA_12'] = ema_12
    
    # Volume normalized by 20-period rolling mean
    if 'Volume' in df.columns:
        vol_mean = df['Volume'].rolling(window=20, min_periods=1).mean()
        df['Volume_Norm'] = df['Volume'] / vol_mean.replace(0, 1)
    else:
        df['Volume_Norm'] = 1.0
    
    return df

def feature_engineering(df):
    """Calculates technical indicators and prepares data."""
    df = df.copy()
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    df = compute_indicators(df)
    df.dropna(inplace=True)
    return df
