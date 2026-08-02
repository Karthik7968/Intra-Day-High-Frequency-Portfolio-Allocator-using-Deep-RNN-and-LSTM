import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TF warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
from config import WATCHLIST, PERIOD, INTERVAL, LOOK_BACK, EPOCHS, BATCH_SIZE, LSTM_MODEL_PATH_TEMPLATE, HIST_PATH_TEMPLATE, LOSS_PLOT_TEMPLATE
from data_loader import fetch_data, feature_engineering
from preprocessing import scale_data, create_sequences, prepare_train_test
from model import build_lstm_model

def plot_history(history, ticker):
    """Plots training and validation loss."""
    plt.figure(figsize=(10,6))
    plt.plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'Model Loss for {ticker}')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    loss_plot_path = LOSS_PLOT_TEMPLATE.format(ticker=ticker)
    plt.savefig(loss_plot_path)
    plt.close()
    print(f"Loss plot saved to {loss_plot_path}")

def main():
    parser = argparse.ArgumentParser(description='Train LSTM Model for a single ticker from watchlist')
    parser.add_argument('--ticker', type=str, default=WATCHLIST[0], help=f'Stock ticker (default: {WATCHLIST[0]})')
    args = parser.parse_args()
    TICKER = args.ticker
    MODEL_PATH = LSTM_MODEL_PATH_TEMPLATE.format(ticker=TICKER)
    HIST_PATH = HIST_PATH_TEMPLATE.format(ticker=TICKER)
    
    print(f"\n--- Starting Training for {TICKER} ---")
    
    print(f"Step 1: Fetching intraday data ({PERIOD}, {INTERVAL})...")
    df = fetch_data(TICKER, period=PERIOD, interval=INTERVAL)
    df.to_csv(HIST_PATH)
    
    print("Step 2: Feature Engineering...")
    df = feature_engineering(df)
    
    print("Step 3: Scaling Data...")
    scaled_data, scaler = scale_data(df, target_col='Close')
    
    print("Step 4: Creating Sequences...")
    X, y = create_sequences(scaled_data, LOOK_BACK)
    
    print("Step 5: Train/Test Split...")
    X_train, X_test, y_train, y_test = prepare_train_test(X, y)
    
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    
    print("Step 6: Building Model...")
    model = build_lstm_model(input_shape=(X_train.shape[1], 1))
    
    print("Step 7: Training Model...")
    history = model.fit(
        X_train, y_train, 
        batch_size=BATCH_SIZE, 
        epochs=EPOCHS, 
        validation_data=(X_test, y_test),
        verbose=1
    )
    
    plot_history(history, TICKER)
    
    print(f"Step 8: Saving model to {MODEL_PATH}...")
    model.save(MODEL_PATH)
    print(f"Training for {TICKER} complete!")

if __name__ == '__main__':
    main()
