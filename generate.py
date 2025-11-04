"""
Sample images from a fixed MNIST Generator.

- Loads G from checkpoints/G.pth (override with --ckpt).
- Generates --num_samples images (default: 10_000).
- Saves grayscale PNGs in --out_dir (default: samples).
"""

from __future__ import annotations
import os
import argparse
import logging
from typing import Optional

import torch
import torchvision

from model import Generator
from utils import set_seed, load_generator_from_cpt


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="[{asctime}] {message}",
    style="{",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        logger.info("Using device: CUDA.")
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        logger.info("Using device: MPS (Apple Metal).")
        return torch.device("mps")
    logger.info("Using device: CPU.")
    return torch.device("cpu")


@torch.no_grad()
def sample_and_save(
    G: torch.nn.Module,
    out_dir: str,
    num_samples: int,
    batch_size: int,
    z_dim: int,
    start_index: int = 0
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    total = num_samples
    logger.info(f"Generating {total} samples → ./{out_dir}.")

    # Determine device
    device = next(G.parameters()).device

    while saved < total:
        bs = min(batch_size, total - saved)
        z = torch.randn(bs, z_dim, device=device)
        x = G(z)                           # shape [B, 784] with tanh in [-1,1]
        x = x.view(bs, 1, 28, 28)          # grayscale
        x = (x + 1.0) / 2.0                # [-1,1] → [0,1]

        for k in range(bs):
            idx = start_index + saved + k
            fn = os.path.join(out_dir, f"{idx}.png")
            torchvision.utils.save_image(x[k:k+1], fn)

        saved += bs

    logger.info(f"Wrote {saved} PNGs.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate samples from a fixed MNIST Generator."
        )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="checkpoints",
        help="Path to generator checkpoint."
        )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="samples",
        help="Directory to save PNGs."
        )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=10_000,
        help="Total number of images to generate."
        )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Sampling batch size."
        )
    parser.add_argument(
        "--z_dim",
        type=int,
        default=100,
        help="Latent dimension."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed."
    )
    parser.add_argument(
        "--start_index",
        type=int,
        default=0,
        help="Start filename index (for resume/append)."
    )
    parser.add_argument(
        "--generator_name",
        type=str,
        default="G.pth",
        help="Generator checkpoint filename."
    )
    return parser.parse_args()


def main() -> None:
    """Main sampling function."""
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    logger.info("Loading Generator.")
    G = load_generator_from_cpt(args.ckpt, device, args.generator_name, freeze=True)
    logger.info("Generator loaded.")

    sample_and_save(
        G=G,
        out_dir=args.out_dir,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        z_dim=args.z_dim,
        start_index=args.start_index,
    )

if __name__ == "__main__":
    main()
