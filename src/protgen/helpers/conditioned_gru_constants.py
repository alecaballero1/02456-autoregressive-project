"""
Conditioned GRU defaults
Inline letters identify parameters in run names
"""

from pathlib import Path

CHECKPOINT_DIR = Path("results/checkpoints/classifier_free")
SEQUENCE_DIR = Path("results/sequences/classifier_free")

SEED = 1

# Model
NUM_GRU_LAYERS = 1 #l
GRU_SIZE = 50 #h
GRU_DROPOUT = 0.0 #Dr
FAMILY_EMBEDDING_SIZE = 8

# Training
EPOCHS = 200 #e
BATCH_SIZE = 64 #b
LEARNING_RATE = 0.001 #r
GRADIENT_CLIP_NORM = 1.0 #c
WEIGHT_DECAY = 0.0 #d
LABEL_DROPOUT = 0.1
MAX_EPOCHS_WITHOUT_IMPROVEMENT = 10
MIN_IMPROVEMENT = 0.001

# Generation
TEMPERATURE = 0.8 #t
GUIDANCE_STRENGTH = 1.0
