import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import argparse
import joblib
import pandas as pd
import numpy as np
from config import WATCHLIST, LOOK_BACK, INTERVAL, FEATURE_COLS, PCT_CHANGE_SCALE, LSTM_MODEL_PATH_TEMPLATE, RNN_MODEL_PATH_TEMPLATE, HIST_PATH_TEMPLATE, SCALER_PATH_TEMPLATE
from data_loader import fetch_data, compute_indicators
from trading_calendar import map_steps_to_time

def main():
    parser = argparse.ArgumentParser(description='Predict next price for a single stock')
    parser.add_argument('--ticker', type=str, default=WATCHLIST[0], help=f'Stock ticker (default: {WATCHLIST[0]})')
    args = parser.parse_args()
    TICKER = args.ticker
    LSTM_MODEL_PATH = LSTM_MODEL_PATH_TEMPLATE.format(ticker=TICKER)
    RNN_MODEL_PATH = RNN_MODEL_PATH_TEMPLATE.format(ticker=TICKER)
    SCALER_PATH = SCALER_PATH_TEMPLATE.format(ticker=TICKER)

    print(f"\n--- Predicting Next Candle Price for {TICKER} ---")
    
    if not os.path.exists(LSTM_MODEL_PATH) or not os.path.exists(RNN_MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print(f"Error: Models or scaler file not found for {TICKER}.")
        print(f"Please run 'python screener_train.py --tickers {TICKER} --model_type both' first.")
        return

    from tensorflow.keras.models import load_model
    print("Loading pre-trained models and scaler...")
    lstm_model = load_model(LSTM_MODEL_PATH)
    rnn_model = load_model(RNN_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    # Fetch and merge data
    print(f"Fetching recent market data for {TICKER} from Yahoo Finance...")
    hist_path = HIST_PATH_TEMPLATE.format(ticker=TICKER)
    if os.path.exists(hist_path):
        df_hist = pd.read_csv(hist_path, index_col=0, parse_dates=True)
        df_hist.dropna(inplace=True)
    else:
        df_hist = fetch_data(TICKER, period='730d', interval=INTERVAL)
        df_hist.dropna(inplace=True)

    df_recent = fetch_data(TICKER, period='5d', interval=INTERVAL)
    
    df = pd.concat([df_hist, df_recent])
    df = df[~df.index.duplicated(keep='last')]
    df.sort_index(inplace=True)
    df.dropna(inplace=True)
    
    # Compute technical indicators
    df_ind = compute_indicators(df.tail(LOOK_BACK + 50).copy())
    df_ind.dropna(inplace=True)
    
    if len(df_ind) < LOOK_BACK:
        print(f"Error: Not enough data. Got {len(df_ind)} rows, need {LOOK_BACK}.")
        return
    
    current_price = df['Close'].values[-1]
    last_tick_ts = df.index[-1]
    
    # Scale and predict
    window = df_ind[FEATURE_COLS].values[-LOOK_BACK:]
    scaled_window = scaler.transform(window)
    input_window = scaled_window.reshape((1, LOOK_BACK, len(FEATURE_COLS)))
    
    print("Generating predictions...")
    lstm_pred_pct = lstm_model.predict(input_window, verbose=0)[0, 0] / PCT_CHANGE_SCALE
    rnn_pred_pct = rnn_model.predict(input_window, verbose=0)[0, 0] / PCT_CHANGE_SCALE
    
    lstm_pred_price = current_price * (1 + lstm_pred_pct)
    rnn_pred_price = current_price * (1 + rnn_pred_pct)
    
    # Calculate Next Trading Hour using holiday-aware calendar
    next_tick_str = map_steps_to_time(last_tick_ts, 1)

    print("\n" + "="*50)
    print(f"      ASSET FORECAST ENGINE : {TICKER}")
    print("="*50)
    print(f"Last Market Tick:         {last_tick_ts.strftime('%Y-%m-%d %H:%M IST')}")
    print(f"Current Price:            Rs {current_price:.2f}")
    print("-" * 50)
    print(f"PREDICTED TARGET TIME:    {next_tick_str}")
    print(f"LSTM Predicted Price:     Rs {lstm_pred_price:.2f} ({lstm_pred_pct*100:.3f}%)")
    print(f"Deep RNN Predicted Price: Rs {rnn_pred_price:.2f} ({rnn_pred_pct*100:.3f}%)")
    
    lstm_diff = lstm_pred_price - current_price
    rnn_diff = rnn_pred_price - current_price
    
    if lstm_diff > 0 and rnn_diff > 0:
        print("\n🔥 BOTH MODELS RECOMMEND:  BUY / LONG POSITION 📈")
    elif lstm_diff < 0 and rnn_diff < 0:
        print("\n❤️  BOTH MODELS RECOMMEND:  SELL / SHORT / AVOID 📉")
    else:
        print("\n⚠️  MODELS DISAGREE: CAUTION ADVISED ⚠️")
    print("="*50 + "\n")
    print("* Disclaimer: This is an experimental intra-day hourly projection.")
    print("  Do not base actual financial decisions on this output.")

if __name__ == '__main__':
    main()
