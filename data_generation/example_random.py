import torch
from torch.utils.data import Dataset, DataLoader

class ProceduralDataset(Dataset):
    def __init__(self, size=1000, features=10):
        self.size = size
        self.features = features

    def __len__(self):
        # The 'Boundary Condition' (Total samples to simulate)
        return self.size

    def __getitem__(self, idx):
        # Logic to generate data on demand
        # Setting a seed based on idx ensures reproducibility
        generator = torch.Generator().manual_seed(idx)
        
        # Example: Generate random features
        # 1D, this example is 2D: torch.randn(channels, height, width)
        x = torch.randn(self.features, generator=generator)
        
        # Example: Procedural label (e.g., y = 1 if sum > 0 else 0)
        y = (x.sum() > 0).long()
        
        return x, y