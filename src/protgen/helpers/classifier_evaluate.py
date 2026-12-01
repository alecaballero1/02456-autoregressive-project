"""Evaluate the LSTM classifier"""

import numpy as np
import torch

from protgen.data import IGNORE_INDEX
from protgen.helpers.one_hot_encoding import one_hot_encode_sequence


class EvaluateClassifier:
    def __init__(self, model, loss_function):
        """Store the model and loss used for validation"""
        self.model = model
        self.loss_function = loss_function

    def evaluate(self, val_data):
        epoch_validation_loss = 0
        self.model.eval()
        device = next(self.model.parameters()).device

        # For each sentence in validation set
        with torch.no_grad():
            for inputs, targets, labels, lengths in val_data:

                # One-hot encode input and target sequence
                inputs_one_hot = one_hot_encode_sequence(inputs, val_data.vocab_size)

                # Convert input & target to tensor
                inputs_one_hot = torch.as_tensor(inputs_one_hot, dtype=torch.float32, device=device).permute(2,0,1)
                targets_ = torch.full_like(inputs, IGNORE_INDEX, device=device)
                targets_[1:lengths + 2] = labels.to(device)
                # print(f'Expected: {targets_.item()}')

                # Forward pass
                outputs = self.model(inputs_one_hot)
                # print(f'Predicted: {(np.argmax(outputs))}')

                # Compute & update loss
                loss = self.loss_function(outputs, targets_).sum() / (targets_ != IGNORE_INDEX).sum()
                epoch_validation_loss += loss.item()

        return epoch_validation_loss / len(val_data)

    def evaluate_example(self, test_data):
        device = next(self.model.parameters()).device
        families = test_data.fam_to_idx
        idx_to_family = {idx: token for token, idx in families.items()}

        # Get first sentence in test set
        inputs, targets, labels, lengths = test_data[0]

        # One-hot encode input and target sequence
        inputs_one_hot = one_hot_encode_sequence(inputs, test_data.vocab_size)

        # Convert input to tensor
        inputs_one_hot = torch.as_tensor(inputs_one_hot, dtype=torch.float32, device=device).permute(2,0,1)

        # Convert target to tensor (not used currently, uncomment if used in the future)
        # targets_ = torch.tensor(targets, dtype=tensor.long, device=device)

        # Forward pass
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(inputs_one_hot).cpu().numpy()

        print('\nInput sequence:')
        print(inputs)

        print('\nTarget class:')
        print(idx_to_family[labels.item()])

        print('\nPredicted class:') 
        print([idx_to_family[np.argmax(output)] for output in outputs])
