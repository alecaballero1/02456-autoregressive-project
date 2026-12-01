"""
GRU defaults
Inline letters identify parameters in run names.
"""

from pathlib import Path

CHECKPOINT_DIR = Path("results/checkpoints/rnn")
SEQUENCE_DIR = Path("results/sequences/gru")

SEED = 1

# Model
NUM_GRU_LAYERS = 2 #l
GRU_SIZE = 100 #h
GRU_DROPOUT = 0.2 #Dr

# Training
EPOCHS = 200 #e
BATCH_SIZE = 32 #b
LEARNING_RATE = 0.001 #r
GRADIENT_CLIP_NORM = 1.0 #c
WEIGHT_DECAY = 0.0001 #d

MAX_EPOCHS_WITHOUT_IMPROVEMENT = 10
MIN_IMPROVEMENT = 0.001

# Generation
TEMPERATURE = 1.0 #t
