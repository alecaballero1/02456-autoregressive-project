%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn import metrics
from protgen.data import ProteinDataset
from torch.utils.data import DataLoader
from protgen.data.make_data import IGNORE_INDEX
import pandas as pd
from pathlib import Path

###Baseline was inspired from https://docs.pytorch.org/tutorials/beginner/nlp/word_embeddings_tutorial.html
###But using a Sequential version of the model implied
class MLP(nn.Module):
    def __init__(self, vocab_size, hidden_layers, embedding_dim, context_window):
        """Baseline model, with minimal implementations"""
        super(MLP, self).__init__()
        # Custom
        input_dim = self.context_window * embedding_dim
        self.context_window = context_window
        # Slightly expanded hidden layers to give the model more learning capacity
        self.net = nn.Sequential(
            # Embed the whole available voc
            nn.Embedding(vocab_size, embedding_dim, padding_idx=IGNORE_INDEX), 
            nn.Flatten(),
            # Introduce context window
            nn.Linear(input_dim, hidden_layers),
            nn.ReLU,
            # Prediction
            nn.Linear(hidden_layers, vocab_size)
        )

    def forward(self, x):
        x = self.net(x)
        return x