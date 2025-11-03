"""
Train λ-PR discriminator on MNIST with a *fixed* generator.
- Discriminator outputs raw logits (no sigmoid).
- Generator is frozen and loaded from checkpoints/G.pth.
- Uses λ-PR discriminator loss (+ optional gradient penalty).
"""

from __future__ import annotations
import os
import sys
import argparse
import logging
from typing import Tuple, Optional

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from tqdm import tqdm

from model import Discriminator
from utils import set_seed, load_generator, save_discriminator
from losses import load_loss, gradient_penalty


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="[{asctime}] {message}",
    style="{",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def setup_tensorboard(tb_dir: str | None) -> SummaryWriter | None:
    """Set up TensorBoard writer if tb_dir is given."""
    if tb_dir is None:
        return None
    try:
        os.makedirs(tb_dir, exist_ok=True)
        return SummaryWriter(log_dir=tb_dir)
    except Exception:
        return None


def get_dataloaders(
    data_root: str,
    batch_size: int,
    num_workers: int = 4
    ) -> DataLoader:
    """
    MNIST train loader, normalized to [-1, 1].

    Args:
      data_root:   root folder for MNIST
      batch_size:  mini-batch size
      num_workers: number of workers for data loading

    Returns:
      train_loader: DataLoader for MNIST train set
    """
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_ds = datasets.MNIST(
        root=data_root,
        train=True,
        transform=tfm,
        download=True
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader


def build_models(
    device: torch.device,
    mnist_dim: int = 784,
    g_ckpt_dir: str = "checkpoints",
    dp_replicate: bool = False
    ) -> Tuple[torch.nn.Module, torch.nn.Module]:
    """
    Build and return (G_frozen, D_trainable).
    Args:
      device      : torch device
      mnist_dim   : dimension of MNIST (784)
      g_ckpt_dir  : folder with generator checkpoint G.pth
      dp_replicate: if True, wrap models in DataParallel if multiple GPUs

    Returns: 
      (G_frozen, D_trainable)
    """
    G = load_generator(g_ckpt_dir, device)              # loads and freezes G
    D = Discriminator(mnist_dim).to(device)
    if dp_replicate and torch.cuda.device_count() > 1:
        G = torch.nn.DataParallel(G)
        D = torch.nn.DataParallel(D)

    return G, D


def discriminator_step(
    D: torch.nn.Module,
    G: torch.nn.Module,
    batch_real: torch.Tensor,
    z_dim: int,
    device: torch.device,
    dis_loss_fn,
    optimizer: optim.Optimizer,
    gp_weight: float = 10.0,
    gp_center: float = 1.0,
    gp_mode: str = "interpolate"
    ) -> float:
    """
    One optimization step for the discriminator using λ-PR discriminator loss.
    """
    # Prepare real samples
    mnist_dim = batch_real.numel() // batch_real.size(0)
    x_real = batch_real.view(-1, mnist_dim).to(device)

    # Generate fake samples
    with torch.no_grad():
        z = torch.randn(x_real.size(0), z_dim, device=device)
        x_fake = G(z)

    # Discriminator outputs
    T_real = D(x_real)
    T_fake = D(x_fake)

    # Compute λ-PR discriminator loss
    L_real, L_fake = dis_loss_fn(T_fake, T_real)
    loss_D = L_real + L_fake

    # Add optional gradient penalty
    if gp_weight and gp_weight > 0.0:
        # Compute gradient penalty (multiplied by gp_weight inside function)
        gp = gradient_penalty(
            D, x_real, x_fake,
            gamma=gp_weight,      # weight of GP term
            center=gp_center,     # target norm (1.0 typical)
            mode=gp_mode          # "interpolate" | "real" | "fake"
        )
        loss_D = loss_D + gp

    # Optimize discriminator
    optimizer.zero_grad(set_to_none=True)
    loss_D.backward()
    optimizer.step()

    return float(loss_D.item())


def train_one_epoch(
    epoch: int,
    D: torch.nn.Module,
    G: torch.nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    z_dim: int,
    dis_loss_fn,
    optimizer: optim.Optimizer,
    logger: logging.Logger,
    tb_writer=None,
    gp_weight: float = 10.0,
    gp_center: float = 1.0,
    gp_mode: str = "interpolate"
    ) -> float:
    # Train discriminator for one epoch
    D.train()
    # Reset running loss
    running = 0.0
    # Define progress bar
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)

    for it, (x, _) in enumerate(pbar, start=1):
        # One discriminator step
        loss = discriminator_step(
            D=D, G=G, batch_real=x, z_dim=z_dim, device=device,
            dis_loss_fn=dis_loss_fn, optimizer=optimizer,
            gp_weight=gp_weight, gp_center=gp_center, gp_mode=gp_mode
        )
        # Update running loss
        running += loss
        pbar.set_postfix(loss=f"{loss:.4f}")

        # Log to TensorBoard
        if tb_writer is not None:
            global_step = (epoch - 1) * len(train_loader) + it
            tb_writer.add_scalar("train/discriminator_loss", loss, global_step)

    # Compute average loss over epoch
    avg = running / len(train_loader)
    logger.info(f"[Epoch {epoch:03d}] discriminator_loss={avg:.4f}")

    return avg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train λ-PR critic on MNIST with frozen Generator."
        )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--z_dim", type=int, default=100)
    parser.add_argument("--lambda_pr", type=float, default=1.0)
    parser.add_argument("--gpus", type=int, default=-1)
    parser.add_argument("--data_root", type=str, default=os.getenv("DATA", "data"))
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--tb_dir", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--gp_weight", type=float, default=10.0)
    parser.add_argument("--gp_center", type=float, default=1.0)
    parser.add_argument(
        "--gp_mode",
        type=str,
        default="interpolate",
        choices=["interpolate", "real", "fake"]
        )
    return parser.parse_args()


def main():
    """Main training loop."""
    set_seed()
    args = parse_args()
    tb = setup_tensorboard(args.tb_dir)

    # Set device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if args.gpus == -1:
            args.gpus = torch.cuda.device_count()
        logger.info(f"Using CUDA ({args.gpus} GPU(s))")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using MPS (Apple Metal)")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")

    # Load data
    train_loader = get_dataloaders(args.data_root, args.batch_size)
    logger.info(
        f"Train samples: {len(train_loader.dataset)} | "
        f"Batches/epoch: {len(train_loader)}")

    # Build models
    G, D = build_models(device, dp_replicate=(args.gpus > 1))

    logger.info("Loaded fixed G from checkpoints and initialized D.")

    # Define losses and optimizers
    gen_loss_fn, dis_loss_fn = load_loss({"lambda": args.lambda_pr})
    optD = optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    # Training loop
    logger.info(f"Start training discriminator with λ-PR loss. "
                f"λ = {args.lambda_pr}")
    try:
        for epoch in range(1, args.epochs + 1):
            avg = train_one_epoch(
                epoch=epoch,
                D=D,
                G=G,
                train_loader=train_loader,
                device=device,
                z_dim=args.z_dim,
                dis_loss_fn=dis_loss_fn,
                optimizer=optD,
                logger=logger,
                tb_writer=tb,
                gp_weight=args.gp_weight,
                gp_center=args.gp_center,
                gp_mode=args.gp_mode
            )

            if epoch % args.save_every == 0 or epoch == args.epochs:
                save_discriminator(D, args.out_dir)
                logger.info(f"Saved discriminator checkpoint at epoch {epoch}.")

    except KeyboardInterrupt:
        logger.warning("Interrupted by user. Saving discriminator...")
        save_discriminator(D, args.out_dir)

    if tb is not None:
        tb.close()
    logger.info("Training complete.")


if __name__ == "__main__":
    main()