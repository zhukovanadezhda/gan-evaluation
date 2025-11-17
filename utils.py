import torch
import os
import numpy as np
import glob
from torchvision import transforms
from PIL import Image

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


def load_generator_from_cpt(folder: str, device, filename: str = "G.pth", freeze: bool = False):
    """Load generator from checkpoints and optionally freeze its params."""
    ckpt_path = os.path.join(folder, filename)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Generator checkpoint not found: {ckpt_path}")

    mnist_dim = 784
    G = Generator(g_output_dim=mnist_dim).to(device)

    state = torch.load(ckpt_path, map_location=device)
    state_dict = state.get("state_dict", state)
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    G.load_state_dict(state_dict, strict=True)

    for p in G.parameters():
        p.requires_grad_(not freeze)
    if freeze:
        G.eval()
    else:
        G.train()
    return G

def load_images_from_dir(folder, limit=None):
    """
    Loads PNGs from a folder and converts them to
    grayscale tensors in [0,1], shape [N,1,28,28].
    """
    paths = sorted(glob.glob(os.path.join(folder, "*.png")))
    if limit is not None:
        paths = paths[:limit]

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),  # ensures 1 channel
        transforms.ToTensor(),                        # converts to [0,1]
    ])

    imgs = [transform(Image.open(p)) for p in paths]
    return torch.stack(imgs, dim=0) 
