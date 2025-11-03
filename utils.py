import torch
import os
import numpy as np

from model import Generator


def set_seed(seed=42):
    """Set the seed for reproducibility"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True 
    torch.backends.cudnn.benchmark = False


def save_discriminator(D, folder, filename: str = "D.pth"):
    """Save discriminator to checkpoints."""
    os.makedirs(folder, exist_ok=True)
    torch.save(D.state_dict(), os.path.join(folder, filename))


def save_generator(G, folder, filename: str = "G.pth"):
    """Save generator to checkpoints."""
    os.makedirs(folder, exist_ok=True)
    torch.save(G.state_dict(), os.path.join(folder, filename))


def load_generator(folder: str, device, filename: str = "G.pth"):
    """Load fixed generator from checkpoints and freeze its params."""
    ckpt_path = os.path.join(folder, filename)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Generator checkpoint not found: {ckpt_path}")

    mnist_dim = 784
    G = Generator(g_output_dim=mnist_dim).to(device)

    state = torch.load(ckpt_path, map_location=device)
    # accept either plain state_dict or wrapped dict
    state_dict = state.get("state_dict", state)
    # strip 'module.' if saved under DataParallel
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    G.load_state_dict(state_dict, strict=True)

    for p in G.parameters():
        p.requires_grad_(False)
    G.eval()
    return G
