"""
Class to sample protein sequences using classifier free guidance

How to run: uv run python -m protgen.generation.classifier_free_generate --generator <rnn-checkpoint> --target-family AcyP
"""

import argparse
import csv
from pathlib import Path

import torch

from protgen.helpers.conditioned_gru_constants import (
    CHECKPOINT_DIR,
    SEQUENCE_DIR,
    TEMPERATURE,
    SEED,
    GUIDANCE_STRENGTH,
)
from protgen.models.classifier_free.conditioned_gru import ConditionedGru

class GenerateClassifierFree:
    def __init__(self, target_family, generator, guidance_strength=GUIDANCE_STRENGTH):
        self.generator_checkpoint = CHECKPOINT_DIR / f"{generator}.pt"
        self.output_path = SEQUENCE_DIR / f"{self.generator_checkpoint.stem}_{target_family}_lambda{guidance_strength:g}.csv"
        self.target_family = target_family
        self.guidance_strength = guidance_strength
    
    def generate(self):
        """Sample sequences until EOS or the length limit and save them to CSV"""
        num_sequences = 256 # number of protiens to generate
        max_length = 127 # max length of proteins (just taken as the max lenght in the given data)

        torch.manual_seed(SEED)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Generating on {device}", flush=True)

        # load the checkpoint to generate from (.pt file)
        checkpoint = torch.load(
            self.generator_checkpoint,
            map_location=device,
            weights_only=True,
        )

        vocab = checkpoint["vocab"]
        id_to_token = {
            token_id: token
            for token, token_id in vocab.items()
        }

        # instantiate model from checkpoint & set to eval mode
        model = ConditionedGru(
            vocab_size=len(vocab),
            hidden_size=checkpoint["hidden_size"],
            num_layers=checkpoint["num_layers"],
            num_families=len(checkpoint["families"]),
            family_embedding_size=checkpoint["family_embedding_size"],
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        labels = torch.tensor([checkpoint["families"][self.target_family]], device=device)
        unconditional_labels = torch.full_like(labels, model.no_family_index)

        rows = []

        with torch.no_grad():
            # Generate proteins until we have an amount matching num_sequences
            for index in range(num_sequences):
                token = torch.tensor([[vocab["<BOS>"]]], device=device)
                hidden = None
                unconditional_hidden = None
                residues = []
                ended_with_eos = False

                for position in range(max_length + 1):
                    # Carry the hidden state forward to retain sequence context
                    logits, hidden = model(token, labels, hidden)
                    # Keep a separate hidden state for the no family prediction
                    unconditional_logits, unconditional_hidden = model(token, unconditional_labels, unconditional_hidden)
                    logits = unconditional_logits + self.guidance_strength * (logits - unconditional_logits)
                    scores = logits[0, -1] / TEMPERATURE

                    # Prevent padding and start tokens from appearing in sequences
                    scores[vocab["<PAD>"]] = -torch.inf
                    scores[vocab["<BOS>"]] = -torch.inf

                    # Get token (probabilistic choice)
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
                    f"classifier_free_{index}",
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
    parser = argparse.ArgumentParser(description="Generate classifier free guided protein sequences")
    parser.add_argument("--target-family", choices=("AcyP", "HPr", "HU"), default="AcyP")
    parser.add_argument("--generator", type=Path, required=True )
    parser.add_argument("--guidance-strength", type=float, default=GUIDANCE_STRENGTH)
    args = parser.parse_args()
    GenerateClassifierFree(**vars(args)).generate()
