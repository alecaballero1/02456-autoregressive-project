"""
Class to sample protein sequences from a saved GRU model

How to run: uv run python -m protgen.generation.gru_generate
When prompted, enter the checkpoint filename from results/checkpoints/rnn without .pt
"""

import csv
from pathlib import Path

import torch

from protgen.helpers.gru_constants import (
    CHECKPOINT_DIR,
    SEQUENCE_DIR,
    TEMPERATURE,
    SEED,
)
from protgen.models.rnn.gru import GruRnn

class GenerateGru:
    def __init__(self, pt_file_name):
        self.pt_file_path = CHECKPOINT_DIR / pt_file_name
        self.output_path = SEQUENCE_DIR / f"{self.pt_file_path.stem}.csv"
    
    def generate(self):
        """Sample sequences until EOS or the length limit and save them to CSV"""
        num_sequences = 256 # number of protiens to generate
        max_length = 127 # max length of proteins (just taken as the max lenght in the given data)

        torch.manual_seed(SEED)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # load the checkpoint to generate from (.pt file)
        checkpoint = torch.load(
            self.pt_file_path,
            map_location=device,
            weights_only=True,
        )

        vocab = checkpoint["vocab"]
        id_to_token = {
            token_id: token
            for token, token_id in vocab.items()
        }

        # instantiate model from checkpoint & set to eval mode
        model = GruRnn(
            vocab_size=len(vocab),
            hidden_size=checkpoint["hidden_size"],
            num_layers=checkpoint["num_layers"],
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        rows = []

        with torch.no_grad():
            # Generate proteins until we have an amount matching num_sequences
            for index in range(num_sequences):
                token = torch.tensor([[vocab["<BOS>"]]], device=device)
                hidden = None
                residues = []
                ended_with_eos = False

                for position in range(max_length + 1):
                    # Carry the hidden state forward to retain sequence context
                    logits, hidden = model(token, hidden)
                    scores = logits[0, -1] / TEMPERATURE

                    # Prevent padding and start tokens from appearing in sequences
                    scores[vocab["<PAD>"]] = -torch.inf
                    scores[vocab["<BOS>"]] = -torch.inf

                    # Probabilistic selection of token
                    probabilities = torch.softmax(scores, dim=-1)
                    token = torch.multinomial(
                        probabilities, num_samples=1
                    ).reshape(1, 1)

                    token_id = token.item()

                    if token_id == vocab["<EOS>"]:
                        ended_with_eos = True
                        break

                    # Allow EOS after the final residue without exceeding the length limit.
                    if position == max_length:
                        break

                    residues.append(id_to_token[token_id])

                rows.append([
                    f"gru_{index}",
                    "".join(residues),
                    ended_with_eos,
                ])

        # save the sampled proteins
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        with self.output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "sequence", "ended_with_eos"])
            writer.writerows(rows)

        print(f"Saved {num_sequences} sequences to {self.output_path}")


if __name__ == "__main__":
    filename = input(f"Provide checkpoint file from {CHECKPOINT_DIR} (without .pt):\n") + ".pt"
    GenerateGru(filename).generate()
