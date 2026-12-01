from pathlib import Path

CHECKPOINT_DIR = Path("results/checkpoints/classifier_guided")
SEQUENCE_DIR = Path("results/sequences/guided_classifier")
GUIDANCE_STRENGTH = 1.0 #lambda

N_IN = 50
N_HID = 128
NUM_LAYERS = 2
NUM_EPOCHS = 200 #e
BATCH_SIZE = 32 #b
LEARNING_RATE = 0.001 #r
DROPOUT = 0.2 #Dr
BOS = "<BOS>"
PAD = "<PAD>"
EOS = "<EOS>"
BOS_IDX = 1
PAD_IDX = 0
EOS_IDX = 2
CSV_FILENAME = "lstm_samples.csv"
MODEL_NB = 4
# early stopping parameters
MAX_EPOCHS_WITHOUT_IMPROVEMENT = 10
MIN_IMPROVEMENT = 0.001
