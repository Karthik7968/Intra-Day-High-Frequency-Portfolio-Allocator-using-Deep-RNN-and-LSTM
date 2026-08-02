import backtrader as bt
import pandas as pd
import numpy as np
import os
import argparse
import joblib
from tensorflow.keras.models import load_model
from config import WATCHLIST, LOOK_BACK, FEATURE_COLS, PCT_CHANGE_SCALE, LSTM_MODEL_PATH_TEMPLATE, RNN_MODEL_PATH_TEMPLATE, HIST_PATH_TEMPLATE, SCALER_PATH_TEMPLATE
from data_loader import compute_indicators

class LSTMStrategy(bt.Strategy):
    params = (
        ('model', None),
        ('scaler', None),
        ('look_back', 60),
        ('full_df', None),
    )

    def __init__(self):
        self.dataclose = self.datas[0].close
        self.model = self.params.model
        self.scaler = self.params.scaler
        self.look_back = self.params.look_back
        self.full_df = self.params.full_df
        
        self.step_idx = 0
        
    def next(self):
        self.step_idx += 1
        
        if self.step_idx <= self.look_back:
            return
        
        current_price = self.dataclose[0]
        
        # Get the window from the pre-computed indicator DataFrame
        start_idx = self.step_idx - self.look_back
        end_idx = self.step_idx
        
        if end_idx > len(self.full_df):
            return
            
        window = self.full_df[FEATURE_COLS].values[start_idx:end_idx]
        
        if len(window) < self.look_back:
            return
            
        scaled_window = self.scaler.transform(window)
        lstm_input = scaled_window.reshape((1, self.look_back, len(FEATURE_COLS)))
        
        # Model predicts % change
        pred_pct_scaled = self.model(lstm_input, training=False)
        pred_pct = pred_pct_scaled[0, 0].numpy() / PCT_CHANGE_SCALE
        pred_price = current_price * (1 + pred_pct)
        
        if pred_price > current_price * 1.001:  # 0.1% threshold to avoid noise
            if not self.position:
                self.buy()
        elif pred_price < current_price * 0.999:
            if self.position:
                self.sell()

def main():
    parser = argparse.ArgumentParser(description='Backtest LSTM Strategy locally')
    parser.add_argument('--ticker', type=str, default=WATCHLIST[0], help=f'Ticker to backtest (default: {WATCHLIST[0]})')
    parser.add_argument('--model_type', choices=['lstm', 'deep_rnn'], default='lstm', help='Which model to backtest')
    args = parser.parse_args()
    
    TICKER = args.ticker
    if args.model_type == 'lstm':
        MODEL_PATH = LSTM_MODEL_PATH_TEMPLATE.format(ticker=TICKER)
    else:
        MODEL_PATH = RNN_MODEL_PATH_TEMPLATE.format(ticker=TICKER)
    HIST_PATH = HIST_PATH_TEMPLATE.format(ticker=TICKER)
    SCALER_PATH = SCALER_PATH_TEMPLATE.format(ticker=TICKER)
    
    print(f"--- Backtesting Strategy for {TICKER} ---")
    
    if not os.path.exists(MODEL_PATH) or not os.path.exists(HIST_PATH) or not os.path.exists(SCALER_PATH):
        print(f"Error: Missing model, data, or scaler for {TICKER}. Run screener_train.py first.")
        return

    print("Loading data for backtesting...")
    df = pd.read_csv(HIST_PATH, index_col=0, parse_dates=True)
    df.dropna(inplace=True)

    print("Loading Model and Scaler...")
    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    
    # Pre-compute indicators on full dataset
    print("Computing technical indicators...")
    df_ind = compute_indicators(df)
    df_ind.dropna(inplace=True)
    
    cerebro = bt.Cerebro()
    
    # Ensure pandas index is datetime format
    df_ind.index = pd.to_datetime(df_ind.index)
    
    data = bt.feeds.PandasData(dataname=df_ind)
    cerebro.adddata(data)
    
    cerebro.addstrategy(LSTMStrategy, model=model, scaler=scaler, look_back=LOOK_BACK, full_df=df_ind)
    cerebro.broker.setcash(10000.0)
    cerebro.broker.setcommission(commission=0.001) # 0.1% transaction cost
    
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    
    print('Starting Portfolio Value: %.2f' % cerebro.broker.getvalue())
    results = cerebro.run()
    print('Final Portfolio Value: %.2f' % cerebro.broker.getvalue())
    
    strat = results[0]
    
    sharpe_analysis = strat.analyzers.sharpe.get_analysis()
    sharpe_ratio = sharpe_analysis.get('sharperatio') if sharpe_analysis else 'N/A'
    print('Sharpe Ratio:', sharpe_ratio)
    
    drawdown_analysis = strat.analyzers.drawdown.get_analysis()
    max_drawdown = drawdown_analysis.max.drawdown if drawdown_analysis and hasattr(drawdown_analysis, 'max') else 'N/A'
    print('Max DrawDown:', max_drawdown)
    
    try:
        print(f"Plotting results for {TICKER}...")
        cerebro.plot(style='candlestick', savefig=True, volume=False, figfilename=f'plots/backtest_plot_{TICKER}.png')
    except Exception as e:
        print(f"Could not plot: {e}")

if __name__ == '__main__':
    main()
