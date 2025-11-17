import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np

from utils import set_seed

# Simple CNN for MNIST
class LeNetEmbedder(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 5, padding=2)   # keep 28x28
        self.conv2 = nn.Conv2d(32, 64, 5, padding=2)  # keep 28x28
        self.fc1   = nn.Linear(64*7*7, 128)          # features we will reuse
        self.fc2   = nn.Linear(128, num_classes)     # classifier head

    # return features if return_feat=True, else logits (for training)
    def forward(self, x, return_feat=False):
        x = F.relu(self.conv1(x)); x = F.max_pool2d(x, 2)  # 28 -> 14
        x = F.relu(self.conv2(x)); x = F.max_pool2d(x, 2)  # 14 -> 7
        x = x.view(x.size(0), -1)
        feat = F.relu(self.fc1(x))                         # (N, 128)
        if return_feat:
            return feat
        return self.fc2(feat)
    
def load_embedder(path="checkpoints/embedder.pt", device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = LeNetEmbedder().to(device)
    net.load_state_dict(torch.load(path, map_location=device))
    net.eval()
    return net, device

def save_embedder(net, path="checkpoints/embedder.pt"):
    torch.save(net.state_dict(), path)
    print(f"Saved embedder to {path}")
    

def train(epochs=5, lr=1e-3, batch_size=128, path="checkpoints/embedder.pt"):
    """Train LeNet embedder on MNIST and save to <path>."""
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # MNIST as [0,1] floats
    tfm = transforms.ToTensor()
    train_ds = datasets.MNIST("data", train=True, download=True, transform=tfm)
    test_ds  = datasets.MNIST("data", train=False, download=True, transform=tfm)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_dl  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    net = LeNetEmbedder().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        net.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(net(x), y)
            loss.backward()
            opt.step()

        # quick validation
        net.eval(); correct = 0; total = 0
        with torch.no_grad():
            for x, y in test_dl:
                x, y = x.to(device), y.to(device)
                pred = net(x).argmax(1)
                correct += (pred == y).sum().item()
                total += y.numel()
        print(f"Epoch {epoch}: val acc = {correct/total:.4f}")

    save_embedder(net, path)

@torch.no_grad()
def embed_fn_lenet(imgs, device, batch_size=512, embed_path="checkpoints/embedder.pt"):
    """
    imgs in [0,1], shape [N,1,28,28]; returns L2-normalized 128-d features (NumPy).
    """
    net, device = load_embedder(embed_path, device=device)
    feats = []
    for i in range(0, imgs.size(0), batch_size):
        b = imgs[i:i+batch_size].to(device)
        f = net(b, return_feat=True)
        f = f / (f.norm(dim=1, keepdim=True) + 1e-8)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)

if __name__ == "__main__":
    train()
