"""Evaluate classifier loss and prefix accuracy"""

import argparse

import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.helpers.classifier_constants import BATCH_SIZE
from protgen.models.classifier.classifier import Classifier


class EvaluateClassifier:
    def __init__(self, model, loss_function, device):
        self.model = model
        self.loss_function = loss_function
        self.device = device

    def evaluate(self, loader, percentages=None):
        # Disable dropout and reset evaluation totals.
        self.model.eval()
        total_loss = 0.0
        total_sequences = 0
        correct = dict.fromkeys(percentages or (), 0)

        with torch.no_grad():
            for tokens, _, labels, lengths in loader:
                # Move the batch to the device and one-hot encode the tokens.
                tokens = tokens.to(self.device)
                labels = labels.to(self.device)
                lengths = lengths.to(self.device)
                inputs = torch.nn.functional.one_hot(tokens, loader.dataset.vocab_size).float()

                # Assign the family label to each prefix, including EOS but excluding BOS and padding.
                targets = torch.full_like(tokens, IGNORE_INDEX)
                positions = torch.arange(tokens.shape[1], device=self.device)
                valid = (positions > 0) & (positions < lengths.unsqueeze(1) + 2)
                targets[valid] = labels.unsqueeze(1).expand_as(targets)[valid]

                # Average prefix losses within each sequence, then sum across the batch.
                logits = self.model(inputs)
                losses = self.loss_function(logits, targets.reshape(-1)).reshape_as(targets)
                total_loss += (losses.sum(dim=1) / valid.sum(dim=1)).sum().item()
                total_sequences += tokens.shape[0]

                if percentages is not None:
                    # Check predictions after the requested fraction of residues, rounded up.
                    predictions = logits.reshape(*tokens.shape, -1).argmax(dim=-1)
                    rows = torch.arange(tokens.shape[0], device=self.device)
                    for percentage in correct:
                        prefix_positions = (lengths * percentage + 99) // 100
                        correct[percentage] += (predictions[rows, prefix_positions] == labels).sum().item()

        # Return mean sequence loss, plus prefix accuracies when requested.
        loss = total_loss / total_sequences
        if percentages is not None:
            accuracies = {percentage: count / total_sequences for percentage, count in correct.items()}
            return loss, accuracies
        return loss


if __name__ == "__main__":
    # Call evaluator on test set - used for the percentage evaluation that's required. 
    parser = argparse.ArgumentParser()
    parser.add_argument("--classifier", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.classifier, map_location=device, weights_only=True)
    model = Classifier(
        n_in=state["vocabulary_size"],
        n_hid=state["hidden_size"],
        nb_layers=state["num_layers"],
        bias=True,
        families=len(state["families"]),
        dropout=state["dropout"],
        rnn_type=state["rnn_type"],
    ).to(device)
    model.load_state_dict(state["model"])

    test_data = ProteinDataset("data/test.csv")
    loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
    loss_function = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction="none")
    evaluator = EvaluateClassifier(model, loss_function, device)
    percentages = range(10, 101, 5)
    loss, accuracies = evaluator.evaluate(loader, percentages)

    # Plot performance
    plt.figure()
    plt.plot(accuracies.keys(), accuracies.values(), 'r')
    plt.legend()
    plt.xlabel('Pct')
    plt.ylabel('Accuracy (pct classified correctly)')
    plt.savefig("classifier_accuracy_on_partial_proteins.png")
    plt.show()

    print(f"Test loss: {loss:.4f}")
    for percentage, accuracy in accuracies.items():
        print(f"{percentage}% residues: accuracy = {accuracy:.4f}")
