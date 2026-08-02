import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from config import TRAIN_SPLIT, FEATURE_COLS, PCT_CHANGE_SCALE

def scale_data(df, feature_cols=FEATURE_COLS):
    """Scales multi-feature data using MinMax Normalization."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    data = df[feature_cols].values
    scaled_data = scaler.fit_transform(data)
    return scaled_data, scaler

def create_sequences(scaled_data, look_back, raw_close):
    """
    Creates multi-feature sliding window sequences (X) and % change targets (y).
    
    Args:
        scaled_data: Array of shape (n_samples, n_features) — scaled feature values
        look_back: Number of timesteps in each input window
        raw_close: Array of raw (unscaled) close prices for computing % change target
    
    Returns:
        X: Array of shape (samples, look_back, n_features)
        y: Array of % change targets (scaled by PCT_CHANGE_SCALE)
    """
    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i-look_back:i, :])  # All features for the window
        # Target: % change of raw close price, scaled for better gradient signal
        prev_close = raw_close[i-1]
        curr_close = raw_close[i]
        if prev_close != 0:
            pct_change = (curr_close - prev_close) / prev_close * PCT_CHANGE_SCALE
        else:
            pct_change = 0.0
        y.append(pct_change)
    
    X = np.array(X)  # shape: (samples, look_back, n_features)
    return X, np.array(y)

def prepare_train_test(X, y, train_split=TRAIN_SPLIT):
    """Splits data sequentially into train and test sets."""
    train_size = int(len(X) * train_split)
    
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    return X_train, X_test, y_train, y_test
