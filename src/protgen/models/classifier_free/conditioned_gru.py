"""
Conditioned GRU next token model

Takes inspiration from course notebook exercises
Other sources:
- https://docs.pytorch.org/docs/2.15/generated/torch.nn.GRU.html
"""

import torch
from torch import nn
import torch.nn.functional as nn_func

from protgen.helpers.conditioned_gru_constants import NUM_GRU_LAYERS, GRU_SIZE, GRU_DROPOUT

class ConditionedGru(nn.Module):
    def __init__(self, vocab_size, hidden_size=GRU_SIZE, num_layers=NUM_GRU_LAYERS,
                 dropout=GRU_DROPOUT):
        """Build the recurrent layer and vocabulary output projection."""
        super().__init__()

        self.num_families = 3
        self.vocab_size = vocab_size

        # create hidden layers
        self.rnn_layer = nn.GRU(
            input_size=vocab_size + self.num_families + 1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
            bidirectional=False
        )

        # create output layer
        self.output_layer = nn.Linear(in_features=hidden_size, out_features=vocab_size)

    def forward(self, tokens, labels, hidden=None):
        """Return next-token logits and the updated hidden state."""
        # Encode token IDs as one-hot vectors
        inputs = nn_func.one_hot(tokens, num_classes=self.vocab_size).float()
        
        # Add family information to each token
        family_inputs = nn_func.one_hot(labels, num_classes=self.num_families + 1).float().unsqueeze(1)
        family_inputs = family_inputs.expand(-1, tokens.shape[1], -1)
        inputs = torch.cat([inputs, family_inputs], dim=-1)

        # run through the hidden layers    
        states, final_hidden = self.rnn_layer(inputs, hidden)

        # run through the output layers and return logits
        logits = self.output_layer(states)

        return logits, final_hidden
