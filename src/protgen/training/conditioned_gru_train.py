"""
Train the conditioned GRU and save the checkpoint with the lowest validation loss
"""

import argparse
import csv

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from protgen.helpers.conditioned_gru_constants import (
    CHECKPOINT_DIR,
    EPOCHS,
    BATCH_SIZE,
    GRU_SIZE,
    GRU_DROPOUT,
    LEARNING_RATE,
    NUM_GRU_LAYERS,
    GRADIENT_CLIP_NORM,
    WEIGHT_DECAY,
    SEED,
    LABEL_DROPOUT,
    FAMILY_EMBEDDING_SIZE,
    MAX_EPOCHS_WITHOUT_IMPROVEMENT,
    MIN_IMPROVEMENT,
)
from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.models.classifier_free.conditioned_gru import ConditionedGru
from protgen.helpers.conditioned_gru_evaluate import EvaluateConditionedGru


class TrainConditionedGru:
    def __init__(self, epochs, num_gru_layers, gru_size, learning_rate, batch_size, weight_decay, label_dropout, gru_dropout):
        """Apply training overrides and derive the run's output paths."""
        self.seed = SEED
        self.epochs = epochs
        self.num_gru_layers = num_gru_layers
        self.gru_size = gru_size
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.label_dropout = label_dropout
        self.gru_dropout = gru_dropout

        rate_label = f"{self.learning_rate:.10f}".removeprefix("0.").rstrip("0")
        self.run_name = (
            f"conditioned_gru_h{self.gru_size}_l{self.num_gru_layers}_"
            f"r{rate_label}_e{self.epochs}_"
            f"b{self.batch_size}_d{self.weight_decay}_ld{self.label_dropout}_fe{FAMILY_EMBEDDING_SIZE}_Dr{self.gru_dropout}"
        )
        self.checkpoint_path = CHECKPOINT_DIR / f"{self.run_name}.pt"
        self.history_path = CHECKPOINT_DIR / f"{self.run_name}_history.csv"

    def train_epoch(self, model, loader, loss_function, optimizer, device):
        """Train for one epoch and return the mean token loss"""
        # put model in training mode 
        model.train()
        total_loss = 0.0
        total_tokens = 0

        for tokens, targets, labels, _ in loader:
            tokens = tokens.to(device)
            targets = targets.to(device)
            labels = labels.to(device)
            # Drop the family label for some training sequences
            labels[torch.rand(labels.shape, device=device) < self.label_dropout] = model.no_family_index

            optimizer.zero_grad()

            logits, _ = model(tokens, labels)

            # Flatten batch and sequence dimensions
            loss_sum = loss_function(
                logits.reshape(-1, model.vocab_size),
                targets.reshape(-1),
            )

            # Exclude padding when normalizing the loss
            token_count = (targets != IGNORE_INDEX).sum()
            loss = loss_sum / token_count

            # backpropagation
            loss.backward()

            # Limit exploding gradients during recurrent training
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRADIENT_CLIP_NORM)

            # update weights 
            optimizer.step()

            total_loss += loss_sum.item()
            total_tokens += token_count.item()

        return total_loss / total_tokens

    def train(self):
        """Train and validate the GRU, then return the best saved model."""

        torch.manual_seed(self.seed)

        # Use GPU if available
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load data
        train_data = ProteinDataset("data/train.csv")
        val_data = ProteinDataset("data/val.csv")

        train_loader = DataLoader(
            train_data,
            batch_size=self.batch_size,
            shuffle=True,
        )

        val_loader = DataLoader(
            val_data,
            batch_size=self.batch_size,
            shuffle=False,
        )

        # Instantiate model
        model = ConditionedGru(
            vocab_size=train_data.vocab_size,
            hidden_size=self.gru_size,
            num_layers=self.num_gru_layers,
            num_families=len(train_data.fam_to_idx),
            family_embedding_size=FAMILY_EMBEDDING_SIZE,
            dropout=self.gru_dropout,
        ).to(device)

        # A quick scan of a few research paper abstracts suggested RSMprop performed well as GRU optmizer
        optimizer = optim.RMSprop(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        # We use crossentropyloss as loss function
        loss_function = nn.CrossEntropyLoss(
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        )
        
        # instantiate evaluator class used to evaluate gru
        evaluator = EvaluateConditionedGru(model, loss_function, device)

        # create and open files to save training output
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

        best_val_loss = float("inf")
        epochs_without_improvement = 0
        training_loss, validation_loss = [], []

        print(f"Training on {device}", flush=True)

        with self.history_path.open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["epoch", "train_loss", "val_loss"])

            # Iterate over epchs
            for epoch in range(1, self.epochs + 1):
                # train epoch on training data
                train_loss = self.train_epoch(
                    model,
                    train_loader,
                    loss_function,
                    optimizer,
                    device,
                )

                # calculate loss on validation data 
                val_loss = evaluator.evaluate(val_loader)
                training_loss.append(train_loss)
                validation_loss.append(val_loss)

                # write row in history
                writer.writerow([epoch, train_loss, val_loss])
                handle.flush()

                print(
                    f"Epoch {epoch}: "
                    f"train={train_loss:.4f}, val={val_loss:.4f}",
                    flush=True,
                )

                # save model if this epoch has performed better than the previous best, based on validation loss
                if val_loss < best_val_loss - MIN_IMPROVEMENT:
                    best_val_loss = val_loss
                    epochs_without_improvement = 0

                    torch.save({
                        "model_state": model.state_dict(),
                        "vocab": train_data.vocab,
                        "hidden_size": model.rnn_layer.hidden_size,
                        "num_layers": model.rnn_layer.num_layers,
                        "dropout": model.rnn_layer.dropout,
                        "gradient_clip_norm": GRADIENT_CLIP_NORM,
                        "best_epoch": epoch,
                        "total_epochs": self.epochs,
                        "val_loss": val_loss,
                        "learning_rate": self.learning_rate,
                        "weight_decay": self.weight_decay,
                        "batch_size": self.batch_size,
                        "optimizer": "RMSprop",
                        "seed": self.seed,
                        "families": train_data.fam_to_idx,
                        "family_embedding_size": model.family_embedding.embedding_dim,
                        "label_dropout": self.label_dropout,
                    }, self.checkpoint_path)
                else:
                    epochs_without_improvement += 1

                if epochs_without_improvement >= MAX_EPOCHS_WITHOUT_IMPROVEMENT:
                    print(f"Early stopping at epoch {epoch}. Best validation loss: {best_val_loss:.4f}", flush=True)
                    break

        # load best checkpoint and print training results
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=device,
            weights_only=True,
        )

        model.load_state_dict(checkpoint["model_state"])

        print(
            f"Trained model: {self.run_name}\n"
            f"Best epoch: {checkpoint['best_epoch']} "
            f"with validation loss: {checkpoint['val_loss']:.4f}"
        )

        self.plot_losses(training_loss, validation_loss)
        return model

    def plot_losses(self, training_loss, validation_loss):
        import matplotlib.pyplot as plt

        # Plot training and validation loss
        epoch = range(1, len(training_loss) + 1)
        plt.figure()
        plt.plot(epoch, training_loss, 'r', label='Training loss')
        plt.plot(epoch, validation_loss, 'b', label='Validation loss')
        plt.legend()
        plt.xlabel('Epoch'), plt.ylabel('NLL')
        plt.savefig(self.checkpoint_path.with_name(f"{self.checkpoint_path.stem}_loss.png"))
        plt.show()


if __name__ == "__main__":
    # add arguments for easier override of parameter contants (made it easier to train different models to compare)
    parser = argparse.ArgumentParser(description="Train a conditioned GRU protein sequence model")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--num-gru-layers", type=int, default=NUM_GRU_LAYERS)
    parser.add_argument("--gru-size", type=int, default=GRU_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--label-dropout", type=float, default=LABEL_DROPOUT)
    parser.add_argument("--gru-dropout", type=float, default=GRU_DROPOUT)
    args = parser.parse_args()

    model = TrainConditionedGru(**vars(args)).train()
