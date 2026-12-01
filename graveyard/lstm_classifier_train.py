from pathlib import Path
import time

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.helpers.one_hot_encoding import one_hot_encode_sequence
from protgen.helpers.lstm_classifier_constants import CHECKPOINT_DIR, N_HID, NUM_LAYERS, NUM_EPOCHS, LEARNING_RATE, DROPOUT
from protgen.helpers.lstm_classifier_evaluate import EvaluateLstmClassifier
from protgen.models.classifier.lstm_classifier import LstmClassifier


class TrainLstmClassifier:
    def __init__(self, data_dir=None):
        """Choose the data directory without changing the working directory"""
        self.data_dir = (
            Path(data_dir) if data_dir is not None
            else Path(__file__).resolve().parents[3] / "data"
        )
        rate_label = f"{LEARNING_RATE:.10f}".removeprefix("0.").rstrip("0")
        self.run_name = (
            f"lstm_classifier_h{N_HID}_l{NUM_LAYERS}_"
            f"r{rate_label}_e{NUM_EPOCHS}_Dr{DROPOUT}"
        )
        self.checkpoint_path = CHECKPOINT_DIR / f"{self.run_name}.pt"

    def train_epoch(self, model, train_loader, loss_function, optimizer):
        epoch_training_loss = 0
        model.train()
        device = next(model.parameters()).device
        # For each sentence in training set
        for inputs, targets, labels, lengths in train_loader:

            # One-hot encode input and target sequence
            inputs_one_hot = one_hot_encode_sequence(inputs, train_loader.dataset.vocab_size)

            # Convert input to tensor
            inputs_one_hot = torch.as_tensor(inputs_one_hot, dtype=torch.float32, device=device).permute(2,0,1)

            # Convert target to tensor
            # Label residue prefixes and EOS ignore BOS and padding
            targets_ = torch.full_like(inputs, IGNORE_INDEX, device=device)
            targets_[1:lengths + 2] = labels.to(device)

            # Forward pass
            outputs = model(inputs_one_hot)

            # Compute loss
            loss = loss_function(outputs, targets_)

            # Clean up gradients from the model
            optimizer.zero_grad()

            # Compute gradients based on the loss from the current batch (backpropagation).
            loss.backward()

            # Take one optimizer step using the gradients computed in the previous step.
            optimizer.step()

            # Update loss
            epoch_training_loss += loss.item()

        return epoch_training_loss / len(train_loader)

    def train(self):
        train_data = ProteinDataset(self.data_dir / "train.csv")
        train_loader = DataLoader(train_data, batch_size=None)
        val_data = ProteinDataset(self.data_dir / "val.csv")
        test_data = ProteinDataset(self.data_dir / "test.csv")

        # This code was taken from Notebook ‘5.1 Recurrent Neural Networks’, which was provided as part of the course materials for Week 5. 
        # Modifications have been made to complete the implementation. The file also contains code from Notebook '4.1 CNN Introduction'.ipynb,
        # which was provided as part of the course materials for Week 4.

        # Ensure script is run on GPU rather than CPU
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Initialize a new network
        model = LstmClassifier(n_in= train_data.vocab_size, n_hid=N_HID, nb_layers=NUM_LAYERS, bias=True, families=3, dropout=DROPOUT).to(device)

        # Define a loss function and optimizer for this problem
        loss_function = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX) # using `ignore_index` to make the padding free of loss as recommended in the introduction.ipynb notebook
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

        evaluator = EvaluateLstmClassifier(model, loss_function)
        training_loss, validation_loss = [], []
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        best_val_loss = float("inf")

        for i in range(NUM_EPOCHS):
            epoch_start = time.time()

            training_loss.append(self.train_epoch(model, train_loader, loss_function, optimizer))
            val_loss = evaluator.evaluate(val_data)
            validation_loss.append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({"model": model.state_dict(), "criterion": loss_function.state_dict(), "optimizer": optimizer.state_dict(), "train_loss": training_loss, "val_loss": validation_loss, "vocabulary": train_data.vocab, "vocabulary_size": train_data.vocab_size, "hidden_size": N_HID, "num_layers": model.lstm.num_layers, "families": train_data.fam_to_idx, "learning_rate": LEARNING_RATE, "num_epochs": NUM_EPOCHS, "dropout": DROPOUT, "best_epoch": i + 1}, self.checkpoint_path)

            if i % 10 == 0:
                epoch_duration = time.time() - epoch_start
                print(f'Epoch {i}, training loss: {training_loss[-1]}, validation loss: {validation_loss[-1]}, duration: {epoch_duration:.2f}s', flush=True)

        checkpoint = torch.load(self.checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        evaluator.evaluate_example(test_data)
        self.plot_losses(training_loss, validation_loss)
        return model

    @staticmethod
    def plot_losses(training_loss, validation_loss):
        import matplotlib.pyplot as plt

        # Plot training and validation loss
        epoch = np.arange(len(training_loss))
        plt.figure()
        plt.plot(epoch, training_loss, 'r', label='Training loss',)
        plt.plot(epoch, validation_loss, 'b', label='Validation loss')
        plt.legend()
        plt.xlabel('Epoch'), plt.ylabel('NLL')
        plt.show()


if __name__ == "__main__":
    TrainLstmClassifier().train()
