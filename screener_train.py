import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import argparse
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import WATCHLIST, PERIOD, INTERVAL, LOOK_BACK, EPOCHS, BATCH_SIZE, FEATURE_COLS, HIST_PATH_TEMPLATE, LSTM_MODEL_PATH_TEMPLATE, RNN_MODEL_PATH_TEMPLATE, LOSS_PLOT_TEMPLATE, SCALER_PATH_TEMPLATE
from data_loader import fetch_data, feature_engineering
from preprocessing import scale_data, create_sequences, prepare_train_test
from model import build_deep_rnn_model, build_lstm_model

def plot_history(history, ticker):
    plt.figure(figsize=(10,6))
    plt.plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'{ticker} Hourly Intraday Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    loss_plot_path = LOSS_PLOT_TEMPLATE.format(ticker=ticker)
    plt.savefig(loss_plot_path)
    plt.close()
    print(f"Loss plot saved to {loss_plot_path}")

def train_for_ticker(ticker, model_type):
    print(f"\n{'='*40}")
    print(f"   STARTING HOURLY TRAINING FOR: {ticker} ({model_type.upper()})")
    print(f"{'='*40}")
    
    try:
        print("Step 1: Fetching intraday data...")
        df = fetch_data(ticker, period=PERIOD, interval=INTERVAL)
        
        if df.empty or len(df) < LOOK_BACK + 50:
            print(f"  [X] No data or insufficient data fetched for {ticker}. Skipping.")
            print(f"      (Got {len(df)} rows, need at least {LOOK_BACK + 50})")
            print(f"      Check if the ticker symbol is correct on Yahoo Finance.")
            return
        
        df.to_csv(HIST_PATH_TEMPLATE.format(ticker=ticker))
        
        print("Step 2: Feature Engineering (RSI, MACD, Bollinger, SMA, EMA)...")
        df = feature_engineering(df)
        
        print(f"Step 3: Scaling {len(FEATURE_COLS)} features...")
        raw_close = df['Close'].values
        scaled_data, scaler = scale_data(df, FEATURE_COLS)
        
        # Save the scaler for consistent inference later
        scaler_path = SCALER_PATH_TEMPLATE.format(ticker=ticker)
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        joblib.dump(scaler, scaler_path)
        print(f"  Scaler saved to {scaler_path}")
        
        print("Step 4: Creating Multi-Feature Sequences (target: % change)...")
        X, y = create_sequences(scaled_data, LOOK_BACK, raw_close)
        
        print("Step 5: Train/Test Split...")
        X_train, X_test, y_train, y_test = prepare_train_test(X, y)
        
        n_features = len(FEATURE_COLS)
        print(f"Step 6: Building {model_type.upper()} Model (input: {LOOK_BACK} steps x {n_features} features)...")
        if model_type == 'lstm':
            model = build_lstm_model(input_shape=(X_train.shape[1], n_features))
            model_path = LSTM_MODEL_PATH_TEMPLATE.format(ticker=ticker)
        else:
            model = build_deep_rnn_model(input_shape=(X_train.shape[1], n_features))
            model_path = RNN_MODEL_PATH_TEMPLATE.format(ticker=ticker)
        
        print("Step 7: Training Model...")
        history = model.fit(
            X_train, y_train, 
            batch_size=BATCH_SIZE, 
            epochs=EPOCHS, 
            validation_data=(X_test, y_test),
            verbose=1
        )
        
        plot_history(history, ticker)
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        print(f"Step 8: Saving model to {model_path}...")
        model.save(model_path)
        print(f"Multi-feature {model_type.upper()} training for {ticker} complete!")
    except Exception as e:
        print(f"  [X] Failed to train {ticker}: {e}")
        import traceback
        traceback.print_exc()
        print(f"      Skipping to next ticker...")

def main():
    parser = argparse.ArgumentParser(description='Train Deep RNN and LSTM models for stocks')
    parser.add_argument('--tickers', nargs='+', default=None, help='Specific tickers to train (e.g. --tickers TATAMOTORS.NS RELIANCE.NS)')
    parser.add_argument('--model_type', choices=['lstm', 'deep_rnn', 'both'], default='both', help='Which model to train')
    args = parser.parse_args()
    
    tickers = args.tickers if args.tickers else WATCHLIST
    
    for ticker in tickers:
        if args.model_type in ['lstm', 'both']:
            train_for_ticker(ticker, 'lstm')
        if args.model_type in ['deep_rnn', 'both']:
            train_for_ticker(ticker, 'deep_rnn')
        
    print("\nAll hourly models have been successfully trained and cached!")

if __name__ == '__main__':
    main()
