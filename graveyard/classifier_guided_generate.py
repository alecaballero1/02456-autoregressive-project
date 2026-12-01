"""
Class to sample protein sequences from a saved GRU model
"""

import csv

import torch

from protgen.helpers.gru_constants import (
    CHECKPOINT_DIR,
    TEMPERATURE,
    SEED,
)
from protgen.models.rnn.gru import GruRnn
from protgen.models.classifier import LstmClassifier
from protgen.helpers.lstm_classifier_constants import CHECKPOINT_DIR as CLASSIFIER_CHECKPOINT_DIR
from protgen.helpers.lstm_classifier_constants import SEQUENCE_DIR

class GenerateClassifierGuided:
    def __init__(self, target_family):
        self.generator_checkpoint = CHECKPOINT_DIR / "gru_h50_l1_r001_e60_2611131051.pt"
        self.classifier_checkpoint = CLASSIFIER_CHECKPOINT_DIR / "lstm_classifier_h128_l2_r001_e200_Dr0.2.pt"
        self.output_path = SEQUENCE_DIR / f"{self.generator_checkpoint.stem}.csv"
        self.target_family = target_family
    
    def generate(self):
        """Sample sequences until EOS or the length limit and save them to CSV"""
        num_sequences = 256 # number of protiens to generate
        max_length = 127 # max length of proteins (just taken as the max lenght in the given data)

        torch.manual_seed(SEED)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # load the checkpoint to generate from .pt file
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
        model = GruRnn(
            vocab_size=len(vocab),
            hidden_size=checkpoint["hidden_size"],
            num_layers=checkpoint["num_layers"],
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        # Use classifier
        state = torch.load(self.classifier_checkpoint, map_location=device, weights_only=True)
        classifier = LstmClassifier(
            state["vocabulary_size"], state["hidden_size"],
            state["num_layers"], True, len(state["families"]), dropout=state["dropout"],
        ).to(device)
        classifier.load_state_dict(state["model"])
        classifier.eval()
        family_id = state["families"][self.target_family]

        rows = []

        with torch.no_grad():
            # Generate proteins until we have an amount matching num_sequences
            for index in range(num_sequences):
                token = torch.tensor([[vocab["<BOS>"]]], device=device)
                hidden = None
                prefix = token
                residues = []
                ended_with_eos = False

                for position in range(max_length + 1):
                    # Carry the hidden state forward to retain sequence context
                    logits, hidden = model(token, hidden)
                    scores = logits[0, -1] / TEMPERATURE

                    # Prevent padding and start tokens from appearing in sequences
                    scores[vocab["<PAD>"]] = -torch.inf
                    scores[vocab["<BOS>"]] = -torch.inf

                    # Get the higest probability token
                    probabilities = torch.softmax(scores, dim=-1)
                    classifier_probabilities = torch.zeros_like(probabilities)
                    for candidate in range(len(vocab)):
                        if candidate in (vocab["<PAD>"], vocab["<BOS>"]):
                            continue
                        extension = torch.cat([prefix, torch.tensor([[candidate]], device=device)], dim=1)
                        inputs = torch.nn.functional.one_hot(extension, num_classes=len(vocab)).float()
                        family_scores = classifier(inputs)[-1]
                        classifier_probabilities[candidate] = torch.softmax(family_scores, dim=-1)[family_id]
                    probabilities = probabilities + classifier_probabilities
                    probabilities = probabilities / probabilities.sum()

                    token = torch.multinomial(
                        probabilities, num_samples=1
                    ).reshape(1, 1)

                    token_id = token.item()
                    prefix = torch.cat([prefix, token], dim=1)

                    if token_id == vocab["<EOS>"]:
                        ended_with_eos = True
                        break

                    # Allow EOS after the final residue without exceeding the length limit.
                    if position == max_length:
                        break

                    residues.append(id_to_token[token_id])

                rows.append([
                    f"guided_{index}",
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
    target_family = input("Provide target family (AcyP, HPr, HU):\n")
    GenerateClassifierGuided(target_family).generate()
