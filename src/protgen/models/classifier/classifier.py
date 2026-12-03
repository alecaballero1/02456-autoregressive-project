"""
Classifier class based on either GRU or LSTM (use rnn_type to set).  For project we ended up using GRU
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class Classifier(nn.Module):
    def __init__(self, n_in, n_hid, nb_layers, bias, families, dropout=0.2, rnn_type="lstm"):
        super().__init__()

        # Dropout rate
        self.dropout = nn.Dropout(p=dropout)

        # Recurrent layer
        rnn_class = nn.GRU if rnn_type == "gru" else nn.LSTM
        self.rnn = rnn_class(input_size=n_in, hidden_size=n_hid, num_layers=nb_layers, bias=bias, batch_first=True)
        
        # Output layer
        self.l_out = nn.Linear(in_features=n_hid, out_features=families, bias=False)
        
    def forward(self, x):

        # RNN returns output and last hidden state
        x, _ = self.rnn(x)
        
        # Flatten output for feed-forward layer
        x = x.reshape(-1, self.rnn.hidden_size)
        x = self.dropout(x)
        
        # Output layer
        x = self.l_out(x)
        
        return x
