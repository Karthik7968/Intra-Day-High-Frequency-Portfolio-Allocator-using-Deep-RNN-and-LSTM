from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from config import LSTM_UNITS_1, LSTM_UNITS_2, DROPOUT_RATE, DENSE_UNITS

def build_lstm_model(input_shape):
    """Builds a stacked LSTM neural network for multi-feature % change prediction."""
    model = Sequential()
    
    model.add(LSTM(units=LSTM_UNITS_1, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(DROPOUT_RATE))
    
    model.add(LSTM(units=LSTM_UNITS_2, return_sequences=False))
    model.add(Dropout(DROPOUT_RATE))
    
    model.add(Dense(units=DENSE_UNITS))
    model.add(Dense(units=1))  # Output: predicted % change (scaled)
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def build_deep_rnn_model(input_shape):
    """Builds a stacked Bidirectional LSTM neural network for multi-feature % change prediction."""
    model = Sequential()
    
    model.add(Bidirectional(LSTM(units=LSTM_UNITS_1, return_sequences=True), input_shape=input_shape))
    model.add(Dropout(DROPOUT_RATE))
    
    model.add(Bidirectional(LSTM(units=LSTM_UNITS_2, return_sequences=True)))
    model.add(Dropout(DROPOUT_RATE))
    
    model.add(Bidirectional(LSTM(units=LSTM_UNITS_2 // 2, return_sequences=False)))
    model.add(Dropout(DROPOUT_RATE))
    
    model.add(Dense(units=DENSE_UNITS))
    model.add(Dense(units=1))  # Output: predicted % change (scaled)
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model
