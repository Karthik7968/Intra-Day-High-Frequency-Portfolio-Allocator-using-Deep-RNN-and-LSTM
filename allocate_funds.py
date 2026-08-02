import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import argparse
import joblib
import pandas as pd
import numpy as np
from config import WATCHLIST, LOOK_BACK, PREDICT_INTERVALS, INTERVAL, FEATURE_COLS, PCT_CHANGE_SCALE, LSTM_MODEL_PATH_TEMPLATE, RNN_MODEL_PATH_TEMPLATE, HIST_PATH_TEMPLATE, SCALER_PATH_TEMPLATE
from data_loader import fetch_data, feature_engineering, compute_indicators
from trading_calendar import map_steps_to_time

def parse_arguments():
    parser = argparse.ArgumentParser(description='Deep RNN Intraday HF Allocator')
    parser.add_argument('--capital', type=float, default=100000.0, help='Total capital to invest')
    parser.add_argument('--tickers', nargs='+', default=None, help='Specific tickers to evaluate (e.g. --tickers IDEA.NS OLAELEC.NS)')
    parser.add_argument('--model_type', choices=['lstm', 'deep_rnn', 'both'], default='both', help='Which model to use for allocation')
    return parser.parse_args()

def predict_future_intervals(model, scaler, df_history, max_safe_intervals=100):
    """
    Predict future prices using multi-feature Deep RNN with % change output.
    Recomputes technical indicators at each step for accurate predictions.
    """
    # We need enough raw history to compute indicators (at least 26 rows for MACD)
    close_history = list(df_history['Close'].values)
    volume_history = list(df_history['Volume'].values) if 'Volume' in df_history.columns else [1.0] * len(df_history)
    
    predictions = []
    
    for _ in range(max_safe_intervals):
        # Build temp DataFrame and compute indicators from running price history
        df_temp = pd.DataFrame({'Close': close_history, 'Volume': volume_history})
        df_temp = compute_indicators(df_temp)
        df_temp.dropna(inplace=True)
        
        if len(df_temp) < LOOK_BACK:
            break
        
        # Get the last LOOK_BACK rows of features, scale, and predict
        window = df_temp[FEATURE_COLS].values[-LOOK_BACK:]
        scaled_window = scaler.transform(window)
        
        rnn_input = scaled_window.reshape((1, LOOK_BACK, len(FEATURE_COLS)))
        pred_pct_scaled = model.predict(rnn_input, verbose=0)[0, 0]
        pred_pct = pred_pct_scaled / PCT_CHANGE_SCALE  # Convert back to raw % change
        
        current_close = close_history[-1]
        next_close = current_close * (1 + pred_pct)
        predictions.append(next_close)
        close_history.append(next_close)
        volume_history.append(volume_history[-1])  # Use last known volume
        
        # Stop only if a sustained downward trend has formed (5 consecutive declines)
        # Wait at least 10 predictions before checking, to let models explore recovery patterns
        if len(predictions) > 10:
            last5 = predictions[-5:]
            if all(last5[i] > last5[i+1] for i in range(4)):
                break
                
    return np.array(predictions)

def evaluate_ticker(ticker, model_type):
    print(f"Evaluating Intra-Day Trend: {ticker} ({model_type.upper()})...")
    if model_type == 'lstm':
        model_path = LSTM_MODEL_PATH_TEMPLATE.format(ticker=ticker)
    else:
        model_path = RNN_MODEL_PATH_TEMPLATE.format(ticker=ticker)
    hist_path = HIST_PATH_TEMPLATE.format(ticker=ticker)
    scaler_path = SCALER_PATH_TEMPLATE.format(ticker=ticker)
    
    if not os.path.exists(model_path) or not os.path.exists(hist_path) or not os.path.exists(scaler_path):
        print(f"  [X] Missing trained model, data, or scaler for {ticker}. Skipping.")
        return None
        
    from tensorflow.keras.models import load_model
    model = load_model(model_path)
    scaler = joblib.load(scaler_path)
    
    df_hist = pd.read_csv(hist_path, index_col=0, parse_dates=True)
    df_recent = fetch_data(ticker, period='5d', interval=INTERVAL)
    
    # Normalize timezones before concat (CSV loads as 'UTC+05:30', yfinance as 'Asia/Kolkata')
    if df_hist.index.tz is not None:
        df_hist.index = df_hist.index.tz_convert('Asia/Kolkata')
    else:
        df_hist.index = df_hist.index.tz_localize('Asia/Kolkata')
    if not df_recent.empty:
        if df_recent.index.tz is not None:
            df_recent.index = df_recent.index.tz_convert('Asia/Kolkata')
        else:
            df_recent.index = df_recent.index.tz_localize('Asia/Kolkata')
        df = pd.concat([df_hist, df_recent])
        df = df[~df.index.duplicated(keep='last')]
    else:
        df = df_hist.copy()
    
    df.sort_index(inplace=True)
    df.dropna(inplace=True)
    
    # Only use data up to the current time — no future leakage
    now = pd.Timestamp.now(tz='Asia/Kolkata')
    df = df[df.index <= now]
    print(f"  Using historical data up to: {df.index[-1]} ({len(df)} data points)")
    
    current_price = df['Close'].values[-1]
    
    # Pass enough raw history for indicator computation + LOOK_BACK window
    df_for_prediction = df.tail(LOOK_BACK + 50).copy()
    
    future_prices = predict_future_intervals(model, scaler, df_for_prediction, PREDICT_INTERVALS)
    
    # Real predicted return: current price → final predicted price
    if len(future_prices) > 0:
        final_price = future_prices[-1]
        real_return_pct = ((final_price - current_price) / current_price) * 100
    else:
        real_return_pct = 0.0
    
    # Find absolute highest point in the entire forecast (The Global Exit)
    all_prices = [current_price] + list(future_prices)
    
    best_exit = np.argmax(all_prices)
    
    # If the peak is literally right now (0), we shouldn't trade it.
    if best_exit == 0:
        optimal_entry_price = current_price
        optimal_exit_price = current_price
        best_entry = 0
        best_profit = 0
    else:
        # Scan everything BEFORE the peak to find the absolute lowest dip to Enter
        prices_before_exit = all_prices[:best_exit]
        best_entry = np.argmin(prices_before_exit)
        
        optimal_entry_price = all_prices[best_entry]
        optimal_exit_price = all_prices[best_exit]
        best_profit = optimal_exit_price - optimal_entry_price

    pct_return = (best_profit / optimal_entry_price) * 100 if optimal_entry_price > 0 else 0
    
    last_timestamp_seen = df.index[-1]

    entry_time_str = map_steps_to_time(last_timestamp_seen, best_entry)
    exit_time_str = map_steps_to_time(last_timestamp_seen, best_exit)
    
    return {
        'ticker': ticker,
        'current_price': current_price,
        'entry_price': optimal_entry_price,
        'exit_price': optimal_exit_price,
        'entry_time': entry_time_str,
        'exit_time': exit_time_str,
        'expected_return_pct': pct_return,
        'real_return_pct': real_return_pct
    }

def print_single_model_report(results, capital, model_label):
    """Print portfolio allocation report for a single model."""
    results.sort(key=lambda x: x['expected_return_pct'], reverse=True)
    
    print(f"\n{'='*50}")
    print(f"  INTRA-DAY HF PORTFOLIO ALLOCATOR ({model_label})")
    print(f"{'='*50}")
    
    top_picks = [r for r in results if r['expected_return_pct'] > 0]
    
    if not top_picks:
        print("  CRITICAL ALERT: No profitable short-term yield found.")
        print("  Recommendation: KEEP FUNDS IN CASH / AVOID TRADING.")
        return
        
    weights = [0.6, 0.4] if len(top_picks) == 2 else ([0.5, 0.3, 0.2] if len(top_picks) >= 3 else [1.0])
    
    for i, stock in enumerate(top_picks[:len(weights)]):
        allocation = capital * weights[i]
        shares = allocation / stock['entry_price']
        
        print(f"\n🎯 PRIORITY {i+1}: {stock['ticker']} (+{stock['expected_return_pct']:.2f}% Upside)")
        print(f"  - Recommended Entry: Buy {shares:.2f} shares for ₹{stock['entry_price']:.2f} on [{stock['entry_time']}]")
        print(f"  - Target Exit:       Sell on [{stock['exit_time']}]")
        print(f"  - Exit Valuation:    ₹{stock['exit_price']:.2f}")
        
    print(f"\n{'-'*50}")
    print("Other Screened Assets:")
    for stock in results[len(weights):]:
        print(f"  - {stock['ticker']}: Expected Max Return {stock['expected_return_pct']:.2f}%")

def main():
    args = parse_arguments()
    capital = args.capital
    tickers = args.tickers if args.tickers else WATCHLIST
    
    model_types = ['lstm', 'deep_rnn'] if args.model_type == 'both' else [args.model_type]
    
    print(f"\nScanning Watchlist: {tickers}")
    print(f"Targeting next {PREDICT_INTERVALS} active market hours. Capital: ₹{capital:,.2f}")
    print(f"Model(s): {', '.join(m.upper() for m in model_types)}\n")
    
    all_results = {}  # { model_type: [results] }
    
    for model_type in model_types:
        results = []
        for ticker in tickers:
            try:
                res = evaluate_ticker(ticker, model_type)
                if res:
                    res['model_type'] = model_type
                    results.append(res)
            except Exception as e:
                print(f"  [X] Failed to evaluate {ticker} ({model_type}): {e}")
        all_results[model_type] = results
    
    # Print reports
    for model_type in model_types:
        results = all_results[model_type]
        if not results:
            print(f"\nNo valid models found for {model_type.upper()}. Skipping.")
            continue
        print_single_model_report(results, capital, model_type.upper())
    
    # If both models were run, print a comparison summary
    if len(model_types) == 2 and all(all_results.get(m) for m in model_types):
        print(f"\n{'='*50}")
        print("    📊 SIDE-BY-SIDE MODEL COMPARISON 📊")
        print(f"{'='*50}")
        print(f"{'Ticker':<16} {'LSTM Return':>14} {'Deep RNN Return':>16}")
        print(f"{'-'*50}")
        
        lstm_map = {r['ticker']: r for r in all_results['lstm']}
        rnn_map = {r['ticker']: r for r in all_results['deep_rnn']}
        all_tickers = set(list(lstm_map.keys()) + list(rnn_map.keys()))
        
        for t in sorted(all_tickers):
            lstm_ret = lstm_map[t]['real_return_pct'] if t in lstm_map else None
            rnn_ret = rnn_map[t]['real_return_pct'] if t in rnn_map else None
            
            lstm_str = f"{lstm_ret:+.2f}%" if lstm_ret is not None else "N/A"
            rnn_str = f"{rnn_ret:+.2f}%" if rnn_ret is not None else "N/A"
            
            print(f"{t:<16} {lstm_str:>14} {rnn_str:>16}")
        
        print(f"{'='*50}")
    
    print("\n* Disclaimer: Output is an experimental intra-day maximum profit projection.")

if __name__ == '__main__':
    main()
