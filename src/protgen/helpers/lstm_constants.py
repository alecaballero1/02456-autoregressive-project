from pathlib import Path

CHECKPOINT_DIR = Path("results/checkpoints/rnn")
SEQUENCE_DIR = Path("results/sequences/lstm")

N_IN = 50
N_HID = 128
NUM_LAYERS = 2
NUM_EPOCHS = 200
BOS = "<BOS>"
PAD = "<PAD>"
EOS = "<EOS>"
BOS_IDX = 1
PAD_IDX = 0
EOS_IDX = 2
CSV_FILENAME = "lstm_samples.csv"
MODEL_NB = 4
MODEL_NAME = "lstm_train_model"
# early stopping parameters
MAX_EPOCHS_WITHOUT_IMPROVEMENT = 10
MIN_IMPROVEMENT = 0.001
