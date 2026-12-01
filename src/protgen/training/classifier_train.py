"""
How to run: uv run python -m protgen.training.classifier_train --generator <rnn-checkpoint>
Other flags lets you change parameter values
"""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.helpers.one_hot_encoding import one_hot_encode_sequence
from protgen.helpers.classifier_constants import CHECKPOINT_DIR, N_HID, NUM_LAYERS, NUM_EPOCHS, LEARNING_RATE, DROPOUT, BATCH_SIZE
from protgen.helpers.classifier_constants import MAX_EPOCHS_WITHOUT_IMPROVEMENT, MIN_IMPROVEMENT
from protgen.helpers.gru_constants import CHECKPOINT_DIR as GENERATOR_CHECKPOINT_DIR
from protgen.helpers.classifier_evaluate import EvaluateClassifier
from protgen.models.classifier.classifier import Classifier


class TrainClassifier:
    def __init__(self, generator, epochs, learning_rate, dropout, batch_size):
        self.data_dir = Path(__file__).resolve().parents[3] / "data"
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.dropout = dropout
        self.generator_checkpoint = GENERATOR_CHECKPOINT_DIR / f"{generator}.pt"
        self.generator_state = torch.load(self.generator_checkpoint, map_location="cpu", weights_only=True)
        rate_label = f"{self.learning_rate:.10f}".removeprefix("0.").rstrip("0")
        self.run_name = (
            f"lstm_classifier_{self.generator_state['rnn_type']}_"
            f"r{rate_label}_e{self.epochs}_Dr{self.dropout}_b{self.batch_size}"
        )
        self.checkpoint_path = CHECKPOINT_DIR / f"{self.run_name}.pt"

    def train_epoch(self, classifier, train_loader, loss_function, optimizer):
        epoch_training_loss = 0
        classifier.train()
        classifier.rnn.eval()
        device = next(classifier.parameters()).device

        for inputs, targets, labels, lengths in train_loader:

            # One-hot encode input
            # inputs_one_hot = one_hot_encode_sequence(inputs, train_loader.dataset.vocab_size)
            inputs_one_hot = nn.functional.one_hot(inputs.to(device), train_loader.dataset.vocab_size).float()

            # Convert input to tensor
            # inputs_one_hot = torch.as_tensor(inputs_one_hot, dtype=torch.float32, device=device).permute(2,0,1)

            # Convert target to tensor
            # Label residue prefixes and EOS ignore BOS and padding
            targets_ = torch.full_like(inputs, IGNORE_INDEX, device=device)
            # targets_[1:lengths + 2] = labels.to(device)
            positions = torch.arange(inputs.shape[1], device=device)
            valid = (positions > 0) & (positions < lengths.to(device).unsqueeze(1) + 2)
            targets_[valid] = labels.to(device).unsqueeze(1).expand_as(targets_)[valid]

            # Forward pass
            outputs = classifier(inputs_one_hot)

            # Compute loss
            # loss = loss_function(outputs, targets_)
            losses = loss_function(outputs, targets_.reshape(-1)).reshape_as(targets_)
            loss = (losses.sum(dim=1) / valid.sum(dim=1)).mean()

            # Clean up gradients from the model
            optimizer.zero_grad()

            # Compute gradients based on the loss
            loss.backward()

            # Update weights
            optimizer.step()

            # Update loss
            epoch_training_loss += loss.item() * inputs.shape[0]

        return epoch_training_loss / len(train_loader.dataset)

    def train(self):
        train_data = ProteinDataset(self.data_dir / "train.csv")
        train_loader = DataLoader(train_data, batch_size=self.batch_size)
        val_data = ProteinDataset(self.data_dir / "val.csv")
        test_data = ProteinDataset(self.data_dir / "test.csv")

        # This code was taken from Notebook ‘5.1 Recurrent Neural Networks’, which was provided as part of the course materials for Week 5. 
        # Modifications have been made to complete the implementation. The file also contains code from Notebook '4.1 CNN Introduction'.ipynb,
        # which was provided as part of the course materials for Week 4.

        # Ensure script is run on GPU if available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Training on {device}", flush=True)

        # Initialize a new network
        # model = Classifier(n_in= train_data.vocab_size, n_hid=N_HID, nb_layers=NUM_LAYERS, bias=True, families=3, dropout=DROPOUT).to(device)
        generator_state = self.generator_state
        rnn_type = generator_state["rnn_type"]
        if rnn_type == "gru":
            weights = generator_state["model_state"]
            prefix = "rnn_layer."
        else:
            weights = generator_state["model"]
            prefix = "lstm."

        classifier = Classifier(
            train_data.vocab_size, generator_state["hidden_size"],
            generator_state["num_layers"], True, 3, dropout=self.dropout, rnn_type=rnn_type,
        ).to(device)
        classifier.rnn.load_state_dict({
            name.removeprefix(prefix): weight
            for name, weight in weights.items() if name.startswith(prefix)
        })
        # Freeze the recurrent weights and keep the family output trainable
        for parameter in classifier.rnn.parameters():
            parameter.requires_grad = False

        # Define a loss function and optimizer for this problem
        # loss_function = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX) # using `ignore_index` to make the padding free of loss as recommended in the introduction.ipynb notebook
        loss_function = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction="none")
        optimizer = optim.Adam(classifier.parameters(), lr=self.learning_rate)

        evaluator = EvaluateClassifier(classifier, loss_function)
        training_loss, validation_loss = [], []
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        best_val_loss = float("inf")
        epochs_without_improvement = 0

        for i in range(self.epochs):
            epoch_start = time.time()

            training_loss.append(self.train_epoch(classifier, train_loader, loss_function, optimizer))
            val_loss = evaluator.evaluate(val_data)
            validation_loss.append(val_loss)

            if val_loss < best_val_loss - MIN_IMPROVEMENT:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                # torch.save({"model": model.state_dict(), "criterion": loss_function.state_dict(), "optimizer": optimizer.state_dict(), "train_loss": training_loss, "val_loss": validation_loss, "vocabulary": train_data.vocab, "vocabulary_size": train_data.vocab_size, "hidden_size": N_HID, "num_layers": model.lstm.num_layers, "families": train_data.fam_to_idx, "learning_rate": LEARNING_RATE, "num_epochs": NUM_EPOCHS, "dropout": DROPOUT, "best_epoch": i + 1}, self.checkpoint_path)
                torch.save({"model": classifier.state_dict(), "criterion": loss_function.state_dict(), "optimizer": optimizer.state_dict(), "train_loss": training_loss, "val_loss": validation_loss, "vocabulary": train_data.vocab, "vocabulary_size": train_data.vocab_size, "hidden_size": classifier.rnn.hidden_size, "num_layers": classifier.rnn.num_layers, "families": train_data.fam_to_idx, "learning_rate": self.learning_rate, "num_epochs": self.epochs, "dropout": self.dropout, "best_epoch": i + 1, "rnn_type": rnn_type, "generator_checkpoint": self.generator_checkpoint.name}, self.checkpoint_path)

            else:
                epochs_without_improvement += 1

            if i % 10 == 0:
                epoch_duration = time.time() - epoch_start
                print(f'Epoch {i}, training loss: {training_loss[-1]}, validation loss: {validation_loss[-1]}, duration: {epoch_duration:.2f}s', flush=True)

            if epochs_without_improvement >= MAX_EPOCHS_WITHOUT_IMPROVEMENT:
                print(f"Early stopping at epoch {i + 1}. Best validation loss: {best_val_loss:.4f}", flush=True)
                break

        checkpoint = torch.load(self.checkpoint_path, map_location=device, weights_only=True)
        classifier.load_state_dict(checkpoint["model"])
        evaluator.evaluate_example(test_data)
        self.plot_losses(training_loss, validation_loss)
        return classifier

    def plot_losses(self, training_loss, validation_loss):
        import matplotlib.pyplot as plt

        # Plot training and validation loss
        epoch = np.arange(len(training_loss))
        plt.figure()
        plt.plot(epoch, training_loss, 'r', label='Training loss',)
        plt.plot(epoch, validation_loss, 'b', label='Validation loss')
        plt.legend()
        plt.xlabel('Epoch'), plt.ylabel('NLL')
        plt.savefig(self.checkpoint_path.with_name(f"{self.checkpoint_path.stem}_loss.png"))
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a protein family classifier")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--generator", "-g", type=Path, required=True)
    args = parser.parse_args()
    model = TrainClassifier(**vars(args)).train()
