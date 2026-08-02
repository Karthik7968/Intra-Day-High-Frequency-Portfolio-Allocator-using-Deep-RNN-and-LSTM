# ============================================================
#  config.py — Central Configuration for LSTM Trading Bot
# ============================================================
# All tuneable parameters in one place.  Every other module
# imports from here, so changing a value here propagates
# everywhere automatically.
# ============================================================

# -------------------- WATCHLIST -----------------------------
# Default list of NSE tickers to train / allocate / backtest.
# Override at runtime with  --tickers  or  --ticker  flags.
WATCHLIST = [
    'OLAELEC.NS',
    'SOUTHBANK.NS',
    'IDEA.NS',
    'JPPOWER.NS',
    'UCOBANK.NS',
    'YESBANK.NS',
    'RELIANCE.NS',
    'IRFC.NS',
]

# -------------------- DATA FETCHING -------------------------
PERIOD   = '730d'    # Max historical span Yahoo allows for 1h data
INTERVAL = '1h'      # Intra-day timeframe resolution (candle width)
TIMEZONE = 'Asia/Kolkata'   # Convert all timestamps to IST

# Fallback periods tried when Yahoo rejects the primary PERIOD
# (common for recently-listed stocks)
FALLBACK_PERIODS = ['365d', '180d', '60d']

# -------------------- PREPROCESSING -------------------------
LOOK_BACK    = 105   # Sliding-window size (hours).  105 h ≈ 15 trading days
TRAIN_SPLIT  = 0.8   # Fraction of data used for training (rest → validation)
FEATURE_RANGE = (0, 1)  # MinMaxScaler range

# Feature columns used by the multi-feature LSTM model
FEATURE_COLS = ['Close', 'Volume_Norm', 'RSI_14', 'MACD_Hist', 'BB_Pct', 'SMA_20', 'EMA_12']
PCT_CHANGE_SCALE = 100  # Multiply raw % change by this for training targets

# -------------------- MODEL ARCHITECTURE --------------------
LSTM_UNITS_1  = 128   # Units in the first LSTM layer
LSTM_UNITS_2  = 128   # Units in the second LSTM layer
DROPOUT_RATE  = 0.2   # Dropout after each LSTM layer
DENSE_UNITS   = 64    # Units in the intermediate Dense layer
OPTIMIZER     = 'adam'
LOSS_FUNCTION = 'mean_squared_error'

# -------------------- TRAINING ------------------------------
EPOCHS     = 10       # Number of training passes over the dataset
BATCH_SIZE = 32       # Mini-batch size for SGD

# -------------------- PREDICTION / ALLOCATION ---------------
PREDICT_INTERVALS = 35    # Forecast horizon: 35 h ≈ 5 trading days
DEFAULT_CAPITAL   = 100_000.0   # Default capital (₹) for the allocator

# Allocation weights by number of top picks:
#   1 pick  → 100 %
#   2 picks → 60 / 40
#   3+ picks → 50 / 30 / 20
ALLOCATION_WEIGHTS = {
    1: [1.0],
    2: [0.6, 0.4],
    3: [0.5, 0.3, 0.2],
}

# -------------------- BACKTESTING ---------------------------
BACKTEST_CASH       = 10_000.0   # Starting cash for Backtrader
BACKTEST_COMMISSION = 0.001      # 0.1 % per trade

# -------------------- NSE TRADING HOURS ---------------------
NSE_OPEN_HOUR    = 9
NSE_OPEN_MINUTE  = 15
NSE_CLOSE_HOUR   = 15
NSE_CLOSE_MINUTE = 30

# NSE Trading Holidays 2026 (dates when the market is CLOSED)
NSE_HOLIDAYS_2026 = [
    '2026-01-26',  # Republic Day
    '2026-03-03',  # Holi
    '2026-03-26',  # Shri Ram Navami
    '2026-03-31',  # Shri Mahavir Jayanti
    '2026-04-03',  # Good Friday
    '2026-04-14',  # Dr. Baba Saheb Ambedkar Jayanti
    '2026-05-01',  # Maharashtra Day
    '2026-05-28',  # Bakri Id
    '2026-06-26',  # Muharram
    '2026-09-14',  # Ganesh Chaturthi
    '2026-10-02',  # Mahatma Gandhi Jayanti
    '2026-10-20',  # Dussehra
    '2026-11-10',  # Diwali-Balipratipada
    '2026-11-24',  # Prakash Gurpurb Sri Guru Nanak Dev
    '2026-12-25',  # Christmas
]

# -------------------- FILE PATHS ----------------------------
# Templates — the ticker symbol is injected at runtime via f-strings
LSTM_MODEL_PATH_TEMPLATE = 'models/lstm/lstm_model_{ticker}.keras'
RNN_MODEL_PATH_TEMPLATE = 'models/deep_rnn/deep_rnn_model_{ticker}.keras'
HIST_PATH_TEMPLATE  = 'data/historical/historical_data_{ticker}.csv'
LOSS_PLOT_TEMPLATE  = 'plots/losses/loss_plot_{ticker}.png'
SCALER_PATH_TEMPLATE = 'models/scalers/scaler_{ticker}.gz'
