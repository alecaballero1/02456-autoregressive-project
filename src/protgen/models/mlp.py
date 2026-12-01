#####################################
""" 0. Import libraries and data"""
#####################################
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
import os
import torch
import sys
from pathlib import Path

# find the main project root folder automatically
current_dir = Path().resolve()
project_root = current_dir
while project_root != project_root.parent:
    if (project_root / "src").exists():
        break
    project_root = project_root.parent

# add src to sys.path so your imports still work
src_path = str(project_root / "src")
if src_path not in sys.path:
    sys.path.append(src_path)

# set the working directory to the 'src' folder
os.chdir(project_root / "src")

# Data 
train_data = ProteinDataset(path_to_data="../data/train.csv")
val_data = ProteinDataset(path_to_data="../data/val.csv")
test_data = ProteinDataset(path_to_data="../data/test.csv")

#####################################
""" 1. Initialization """
#####################################
###Baseline was inspired from https://docs.pytorch.org/tutorials/beginner/nlp/word_embeddings_tutorial.html
###But using a Sequential version of the model implied
class MLP(nn.Module):
    def __init__(self, vocab_size, hidden_layers, embedding_dim, context_window):
        """Baseline model, with minimal implementations"""
        super(MLP, self).__init__()
        # Custom
        self.context_window = context_window
        input_dim = self.context_window * embedding_dim
        # Slightly expanded hidden layers to give the model more learning capacity
        self.net = nn.Sequential(
            # Embed the whole available voc
            nn.Embedding(vocab_size, embedding_dim, padding_idx=IGNORE_INDEX), 
            nn.Flatten(),
            # Introduce context window
            nn.Linear(input_dim, hidden_layers),
            nn.ReLU(),
            # Prediction
            nn.Linear(hidden_layers, vocab_size)
        )

    def forward(self, x):
            x = self.net(x)
            return x

model = MLP(vocab_size=train_data.vocab_size, hidden_layers=64, embedding_dim=64, context_window=3)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Verify no NaNs exist
has_nan = False
for name, param in model.named_parameters():
    if torch.isnan(param).any():
        print(f"Warning: {name} contains NaN")
        has_nan = True

if not has_nan:
    print("Model weights initialized cleanly. Ready to train.")
else:
    print("Initialization failed due to NaNs.")

#####################################
""" 2. Start training """
#####################################
# Start variables
model.train()
train_accuracies = []
validation_accuracies = []
train_losses = []

# Hyperparameters
num_epochs = 5
batch_size = 32 
context_window = 3

loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

validation_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, drop_last=False)
print(f"Starting training for {num_epochs} epochs...")

step = 0

# Start training loop
for epoch in range(num_epochs):
    print(f"\n--- Starting Epoch {epoch+1} of {num_epochs} ---")
    
    # loader for every epoch
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    
    epoch_train_losses = []
    epoch_train_preds = []
    epoch_train_targets = []
    
    model.train()
    for x, _, _, _ in train_loader:
        optimizer.zero_grad()
        batch_loss = 0.0
        batch_preds = []
        batch_targets = []
        valid_steps = 0
        
        seq_len = x.shape[1]
        
        # slide across the sequence length
        for t in range(seq_len - context_window):
            inputs = x[:, t : t + context_window]               
            targets = x[:, t + context_window]                  
            
            if (targets != IGNORE_INDEX).sum() == 0:
                continue
                
            output = model(inputs)                              
            loss = loss_fn(output, targets)
            
            # check for NaN or Inf
            if not torch.isnan(loss) and not torch.isinf(loss):
                batch_loss = batch_loss + loss
                valid_steps += 1
            
            predictions = output.max(1)[1]
            batch_preds.append(predictions.detach())
            batch_targets.append(targets.detach())
        
        if valid_steps > 0:
            batch_loss = batch_loss / valid_steps
            
            # check batch loss validity
            if not torch.isnan(batch_loss) and not torch.isinf(batch_loss):
                batch_loss.backward()
                
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                step += 1
                epoch_train_losses.append(batch_loss.item())
            else:
                optimizer.zero_grad()
                continue
        else:
            continue
        
        if batch_preds:
            epoch_train_preds.append(torch.cat(batch_preds))
            epoch_train_targets.append(torch.cat(batch_targets))
    
    # metrics
    train_loss_avg = np.mean(epoch_train_losses) if epoch_train_losses else 0.0
    train_losses.append(train_loss_avg)
    
    if epoch_train_preds:
        all_train_preds = torch.cat(epoch_train_preds)
        all_train_targets = torch.cat(epoch_train_targets)
        fl = all_train_targets != IGNORE_INDEX
        train_acc = metrics.accuracy_score(all_train_targets[fl].cpu(), all_train_preds[fl].cpu()) if fl.sum() > 0 else 0.0
    else:
        train_acc = 0.0
    train_accuracies.append(train_acc)
    
    # compute validation accuracy
    right_pred, total_pred = 0, 0
    with torch.no_grad():
        model.eval()
        for x_val, _, _, _ in validation_loader:
            seq_len_val = x_val.shape[1]
            for t in range(seq_len_val - context_window):
                inputs_val = x_val[:, t : t + context_window]
                targets_val = x_val[:, t + context_window]
                
                if (targets_val != IGNORE_INDEX).sum() == 0:
                    continue
                    
                output_val = model(inputs_val)
                predictions_val = output_val.max(1)[1]
                
                fl_val = targets_val != IGNORE_INDEX
                right_pred += (predictions_val[fl_val] == targets_val[fl_val]).sum().item()
                total_pred += fl_val.sum().item()
        model.train()
        
    val_acc = (right_pred / total_pred) if total_pred > 0 else 0.0
    validation_accuracies.append(val_acc)
    
    print(f"Finished Epoch {epoch+1} | Total Steps: {step}")
    print(f"   Training Loss:       {train_loss_avg:.4f}")
    print(f"   Training Accuracy:   {train_acc:.4f}")
    print(f"   Validation Accuracy: {val_acc:.4f}\n")

print("Finished training across all epochs successfully.")

#####################################
""" 3. Data generation """
#####################################
def generate_sequences(model, dataset, num_samples=256, context_window=3, max_len=129, temperature=0.8):
    #autoregressively generates protein sequences using the 3-token context MLP with safe sampling
    model.eval()
    device = next(model.parameters()).device
    
    bos_idx = dataset.vocab['<BOS>']  
    eos_idx = dataset.vocab['<EOS>']  
    pad_idx = dataset.vocab['<PAD>']  
    met_idx = dataset.vocab['M']      
    
    generated_sequences = []
    
    with torch.no_grad():
        for _ in range(num_samples):
            # Seed with BOS, M, and a random third amino acid
            third_token = torch.randint(3, dataset.vocab_size, (1,)).item()
            tokens = [bos_idx, met_idx, third_token]
            
            for _ in range(max_len - len(tokens)):
                window = torch.tensor([tokens[-context_window:]], dtype=torch.long, device=device)
                logits = model(window)  # Shape: [1, vocab_size]
                
                # clean up any potential NaNs or Infs from model outputs
                logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)
                
                # mask out <PAD> (0) and <BOS> (1) so they cannot be generated mid-sequence
                logits[0, pad_idx] = -float('inf')
                logits[0, bos_idx] = -float('inf')
                
                # compute probabilities 
                probs = F.softmax(logits / temperature, dim=-1)
                
                # fallback safeguard if probabilities are NaN or zero
                if torch.isnan(probs).any() or probs.sum() == 0:
                    probs = torch.ones_like(logits)
                    probs[0, pad_idx] = 0.0
                    probs[0, bos_idx] = 0.0
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                
                next_token = torch.multinomial(probs, num_samples=1).item()
                tokens.append(next_token)
                
                if next_token == eos_idx:
                    break
            
            # automatically strip special tokens like <BOS>, <EOS>, and <PAD>
            seq_str = dataset.decode(torch.tensor(tokens))
            generated_sequences.append(seq_str)
            
    return generated_sequences

# Generate 256 samples
sequences = generate_sequences(
    model=model,
    dataset=test_data,
    num_samples=256,
    context_window=3,
    max_len=test_data.max_length,
    temperature=0.8
)

# Save to CSV for eval.py
output_path = Path("../results/sequences/mlp_result.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame({"sequence": sequences})
df.to_csv(output_path, index=False)

print(f"Successfully generated and saved {len(df)} sequences to {output_path}")
print(df.head())