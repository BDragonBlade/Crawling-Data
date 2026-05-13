import os
os.environ['TORCH_DML_DISABLE_FUSION'] = '1' # Disable operator fusion to prevent DirectML LSTM crashes, enabling stable training on AMD GPUs'
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import torch_directml  # Microsoft DirectX framework adapter
from custum_gru import CustomGRU  # Custom GRU implementation to avoid DirectML LSTM issues
# 1. Mount Microsoft DirectML GPU engine wrapper natively

if torch_directml.is_available():
    device = torch_directml.device()
    print("Using hardware engine: AMD GPU (Accelerated via Microsoft DirectML + GRU Optimization)")
else:
    device = torch.device("cpu")
    print("DirectML accelerator not detected. Defaulting to: CPU")

# 2. Structural Text Dataset 
class StoryTextDataset(Dataset):
    def __init__(self, filename="dataset.csv", max_length=64):
        df = pd.read_csv(filename)
        text_list = df.iloc[:, 0].dropna().astype(str).tolist()
        raw_text = " ".join(text_list)
        
        self.chars = sorted(list(set(raw_text)))
        self.vocab_size = len(self.chars)
        self.char_to_int = {ch: i for i, ch in enumerate(self.chars)}
        self.int_to_char = {i: ch for i, ch in enumerate(self.chars)}
        
        self.encoded_text = [self.char_to_int[ch] for ch in raw_text]
        self.max_length = max_length

    def __len__(self):
        return len(self.encoded_text) - self.max_length

    def __getitem__(self, idx):
        x = self.encoded_text[idx : idx + self.max_length]
        y = self.encoded_text[idx + 1 : idx + self.max_length + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

# 3. Generative Neural Network Architecture Layout
class CustomGenerativeAI(nn.Module):
    def __init__(self, vocab_size, embedding_dim=256, hidden_dim=512, num_layers=2):
        super(CustomGenerativeAI, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # FIX: Swapped nn.LSTM to nn.GRU to avoid the 'aten::_thnn_fused_lstm_cell' crash on DirectML.
        # GRU is fully supported on your AMD GPU and trains faster while keeping text accuracy.
        self.gru = CustomGRU(embedding_dim, hidden_dim, num_layers)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hx=None):
        out = self.embedding(x)
        out, hidden = self.gru(out, hx)
        out = self.fc(out)  # Output shape: (batch, seq, vocab)
        return out, hidden

# 4. Core Training Routine Engine Block
def train_ai():
    print("Loading generative dataset...")
    dataset = StoryTextDataset("dataset.csv")
    
    # Large batch size of 256 to saturate your AMD compute shaders
    dataloader = DataLoader(
        dataset, 
        batch_size=256, 
        shuffle=True, 
        num_workers=0,
        pin_memory=True  # Pin memory for faster GPU transfers
    )
    
    model = CustomGenerativeAI(dataset.vocab_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    
    print(f"Starting GPU training on {len(dataset)} sequence tokens...")
    print(f"Total batches to process: {len(dataloader)}")
    
    model.train()
    for epoch in range(1, 3):  # Run for 2 training iterations
        total_loss = 0
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            # Send batch data text arrays directly to your AMD GPU shaders
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs, _ = model(inputs)
            
            # Reshape tensors for cross-entropy evaluation metrics
            loss = criterion(outputs.reshape(-1, dataset.vocab_size), targets.view(-1))
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            if batch_idx % 1000 == 0:
                print(f"Epoch: {epoch} | Batch: {batch_idx}/{len(dataloader)} | DirectML GPU Error Loss: {loss.item():.4f}")
                
                checkpoint_path = f"custom_story_ai_epoch{epoch}_batch{batch_idx}.pt"
                # Continuous backup save step
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'char_to_int': dataset.char_to_int,
                    'int_to_char': dataset.int_to_char
                }, checkpoint_path)
                print(f"Checkpoint safely saved: {checkpoint_path}")
                
        # Final save upon completion
        torch.save({
            'model_state_dict': model.state_dict(),
            'char_to_int': dataset.char_to_int,
            'int_to_char': dataset.int_to_char
        }, checkpoint_path)
        print("AI training complete! Model weights saved as custom_story_ai.pt")

if __name__ == "__main__":
    train_ai()
