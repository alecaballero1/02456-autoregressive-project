"""
How to run: uv run python -m protgen.generation.lstm_generate
Set MODEL_NAME in protgen/helpers/lstm_constants.py without .pt
"""

import torch
import csv
from pathlib import Path
from ..models.rnn.lstm import LstmRnn
from ..data.split_data import train_data
from ..helpers.lstm_constants import CSV_FILENAME, MODEL_NAME, MODEL_NB, CHECKPOINT_DIR, SEQUENCE_DIR

# Ensure script is run on GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_path = CHECKPOINT_DIR / f"{MODEL_NAME}.pt"
model_state = torch.load(model_path, map_location=device, weights_only=True)
sample_path = SEQUENCE_DIR / CSV_FILENAME
sample_path.parent.mkdir(parents=True, exist_ok=True)

# Recreate model using configuration of the saved state
net = LstmRnn(
    n_in=model_state["vocabulary_size"],
    n_hid=model_state["hidden_size"],
    nb_layers=model_state["num_layers"],
    bias=True,
    vocab_size=model_state["vocabulary_size"]
).to(device)

# Load the saved training weights
net.load_state_dict(model_state["model"])
net.eval()

# Sample
with torch.no_grad():
    samples = net.sample(batch_size=100,num_steps=500,temperature=0.8)

sequences = [train_data.decode(sample.cpu().tolist()) for sample in samples]

# write samples to csv file
with open(sample_path, "w", newline = "") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=["sequence"])
    writer.writeheader()
    writer.writerows({"sequence": seq} for seq in sequences)

print(f"Generated {len(sequences)} sequences")
