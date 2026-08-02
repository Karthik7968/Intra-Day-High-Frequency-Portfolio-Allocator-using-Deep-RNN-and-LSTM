import tensorflow as tf
from model import build_lstm_model, build_deep_rnn_model
from config import LOOK_BACK

input_shape = (LOOK_BACK, 6) # Assuming 6 features
lstm_model = build_lstm_model(input_shape)
rnn_model = build_deep_rnn_model(input_shape)

tf.keras.utils.plot_model(lstm_model, to_file='plots/lstm_architecture.png', show_shapes=True)
tf.keras.utils.plot_model(rnn_model, to_file='plots/rnn_architecture.png', show_shapes=True)
print("Plots generated successfully!")
