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
from typing import Tuple

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from tqdm import tqdm

from model import Discriminator, Generator
from utils import set_seed, save_discriminator, save_generator, load_generator_from_cpt
from losses import load_loss, gradient_penalty
from instance_selection import instance_selection, instance_selection_simple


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


def get_dataloaders_IS(
    data_root: str,
    batch_size: int,
    num_workers: int = 4, 
    alpha = 0.3,
    device = None,
    by_label = True
    ) -> DataLoader:
    """
    MNIST train loader, normalized to [-1, 1], applying Instance Selection.

    Args:
      data_root:   root folder for MNIST
      batch_size:  mini-batch size
      num_workers: number of workers for data loading
      alpha: proportion of observations removed from the data through instance selection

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

    #Performs instance selection
    if by_label:
        acc_ds, rej_ds = instance_selection(train_ds, device=device, alpha=alpha)
    else:
        acc_ds, rej_ds = instance_selection_simple(train_ds, device=device, alpha=alpha)

    train_loader = DataLoader(
        acc_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader



def build_models(
    device: torch.device,
    load_generator: bool = False,
    checkpoint_dir: str | None = None,
    generator_name: str | None = None,
    mnist_dim: int = 784,
    dp_replicate: bool = False
    ) -> Tuple[torch.nn.Module, torch.nn.Module]:
    """
    Build and return (G_trainable, D_trainable).
    Args:
      device      : torch device
      mnist_dim   : dimension of MNIST (784)
      load_generator: if True, load generator from checkpoints
      checkpoint_dir: directory for loading generator checkpoint
      generator_name: filename of generator checkpoint
      dp_replicate: if True, wrap models in DataParallel if multiple GPUs

    Returns: 
      (G_frozen, D_trainable)
    """
    if load_generator:
        if generator_name is None or checkpoint_dir is None:
            raise ValueError("generator_name and checkpoint_dir must be provided when load_generator is True.")
        G = load_generator_from_cpt(checkpoint_dir, device, generator_name, freeze=False)
    else:
        G = Generator(g_output_dim=mnist_dim).to(device)
    D = Discriminator(d_input_dim=mnist_dim).to(device)
    if dp_replicate and torch.cuda.device_count() > 1:
        G = torch.nn.DataParallel(G)
        D = torch.nn.DataParallel(D)

    return G, D

def _toggle_grad(module: torch.nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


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
    Perform one discriminator optimization step using the λ-PR discriminator loss.

    Args:
        D: Discriminator network (outputs raw logits).
        G: Generator network (used to create fake samples, not updated during this step).
        batch_real: Batch of real samples flattened (B, N) or not (B, C, H, W).
        z_dim: Dimensionality of latent noise vector.
        device: Device on which to perform computation.
        dis_loss_fn: Discriminator loss function (λ-PR version).
        optimizer: Optimizer for the discriminator.
        gp_weight: Weight for gradient penalty term (default=10.0).
        gp_center: Target gradient norm (default=1.0).
        gp_mode: Mode for gradient penalty ("interpolate", "real", "fake").

    Returns:
        Scalar float loss value for the discriminator.
    """
    # Enable D grads
    _toggle_grad(D, True)
    D.train()
    G.eval()

    # Prepare real and fake samples (flatten if needed)
    x_real = batch_real.flatten(start_dim=1).to(device) # B x 784

    # Generate fake samples
    with torch.no_grad():
        z = torch.randn(x_real.size(0), z_dim, device=device)
        x_fake = G(z)

    # Discriminator forward pass
    T_real = D(x_real)
    T_fake = D(x_fake)

    # Compute λ-PR discriminator loss
    L_real, L_fake = dis_loss_fn(T_fake, T_real)
    loss_D = L_real + L_fake

    # Add gradient penalty (optional)
    if gp_weight and gp_weight > 0.0:
        # Compute gradient penalty (multiplied by gp_weight inside function)
        gp = gradient_penalty(
            D, x_real, x_fake,
            gamma=gp_weight,    # weight of GP term
            center=gp_center,   # target norm (1.0 typical)
            mode=gp_mode        # "interpolate" | "real" | "fake"
        )
        loss_D = loss_D + gp

    # Backpropagation & optimizer step
    optimizer.zero_grad(set_to_none=True)
    loss_D.backward()
    optimizer.step()

    return float(loss_D.item())


def generator_step(
    D: torch.nn.Module,
    G: torch.nn.Module,
    batch_size: int,
    z_dim: int,
    device: torch.device,
    gen_loss_fn,
    optimizer: optim.Optimizer
) -> float:
    """
    Perform one generator optimization step using the λ-PR generator loss.

    Args:
        D: Discriminator network (kept frozen during this step).
        G: Generator network to be updated.
        batch_size: Number of samples to generate.
        z_dim: Dimensionality of latent noise vector.
        device: Device on which to perform computation.
        gen_loss_fn: Generator loss function (λ-PR version).
        optimizer: Optimizer for the generator.

    Returns:
        Scalar float loss value for the generator.
    """
    # Freeze D params
    _toggle_grad(D, False)
    D.eval() 

    G.train()

    # Generate fake samples
    z = torch.randn(batch_size, z_dim, device=device)
    x_fake = G(z)

    # Discriminator forward pass (frozen D)
    T_fake = D(x_fake)

    # Compute λ-PR generator loss
    loss_G = gen_loss_fn(T_fake)

    # Backpropagation & optimizer step
    optimizer.zero_grad(set_to_none=True)
    loss_G.backward()
    optimizer.step()

    # Unfreeze D params
    _toggle_grad(D, True)
    D.train()

    return float(loss_G.item())

def train_one_epoch(
    epoch: int,
    D: torch.nn.Module,
    G: torch.nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    z_dim: int,
    dis_loss_fn,
    gen_loss_fn,
    optD: optim.Optimizer,
    optG: optim.Optimizer,
    logger: logging.Logger,
    tb_writer=None,
    gp_weight: float = 10.0,
    gp_center: float = 1.0,
    gp_mode: str = "interpolate",
    d_steps: int = 1,
    g_steps: int = 1,
) -> Tuple[float, float]:
    """
    Train discriminator and generator for one epoch.
    """
    D.train(); G.train()
    running_D = 0.0
    running_G = 0.0

    # Define progress bar
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)

    for it, (x, _) in enumerate(pbar, start=1):
        # Discriminator updates
        last_D = 0.0
        for _ in range(d_steps):
            last_D = discriminator_step(
                D=D, G=G, batch_real=x, z_dim=z_dim, device=device,
                dis_loss_fn=dis_loss_fn, optimizer=optD,
                gp_weight=gp_weight, gp_center=gp_center, gp_mode=gp_mode
            )
            running_D += last_D

        # Generator updates
        bs = x.size(0)
        last_G = 0.0
        for _ in range(g_steps):
            last_G = generator_step(
                D=D, G=G, batch_size=bs, z_dim=z_dim, device=device,
                gen_loss_fn=gen_loss_fn, optimizer=optG
            )
            running_G += last_G

        pbar.set_postfix(D=f"{last_D:.4f}", G=f"{last_G:.4f}")

        if tb_writer is not None:
            global_step = (epoch - 1) * len(train_loader) + it
            tb_writer.add_scalar("train/D_loss", last_D, global_step)
            tb_writer.add_scalar("train/G_loss", last_G, global_step)

    # Averages per dataloader iteration (not per update)
    avg_D = running_D / len(train_loader)
    avg_G = running_G / len(train_loader)
    logger.info(f"[Epoch {epoch:03d}] D={avg_D:.4f} | G={avg_G:.4f}")
    return avg_D, avg_G


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train λ-PR GAN on MNIST (λ-PR losses + optional GP)."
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
    parser.add_argument("--d_steps", type=int, default=1, help="D updates per batch")
    parser.add_argument("--g_steps", type=int, default=1, help="G updates per batch")
    parser.add_argument(
        "--load_generator", 
        action="store_true", 
        default=False, 
        help="Load generator from checkpoints"
    )
    parser.add_argument("--generator_name", type=str, default="G.pth", help="Path to generator checkpoint file")
    parser.add_argument("--alpha", type=float, default=0, help="Proportion of images removed through instance selection")
    parser.add_argument("--by_label", type=bool, default=True, 
                        help="Performs instance selection label by label (True) or on the whole dataset (False)")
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
    if args.alpha == 0:
        #Loading data without instance selection
        train_loader = get_dataloaders(args.data_root, args.batch_size)
    else:
        #Loading data with instance selection
        train_loader = get_dataloaders_IS(args.data_root, args.batch_size,
                                        alpha = args.alpha, device = device, by_label = args.by_label)
          
    logger.info(
        f"Train samples: {len(train_loader.dataset)} | "
        f"Batches/epoch: {len(train_loader)}")

    # Build models
    G, D = build_models(
        device=device,
        load_generator=args.load_generator,
        generator_name=args.generator_name,
        checkpoint_dir=args.out_dir,
        mnist_dim=784,
        dp_replicate=(args.gpus > 1)
    )

    logger.info("Initialized G and D.")

    # λ-PR losses
    gen_loss_fn, dis_loss_fn = load_loss({"lambda": args.lambda_pr})

    # Optimizers
    optD = optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optG = optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))

    # Training loop
    logger.info(f"Start training λ-PR GAN (λ={args.lambda_pr}, d_steps={args.d_steps}, g_steps={args.g_steps})")

    try:
        for epoch in range(1, args.epochs + 1):
            avgD, avgG = train_one_epoch(
                epoch=epoch,
                D=D, G=G,
                train_loader=train_loader,
                device=device,
                z_dim=args.z_dim,
                dis_loss_fn=dis_loss_fn,
                gen_loss_fn=gen_loss_fn,
                optD=optD,
                optG=optG,
                logger=logger,
                tb_writer=tb,
                gp_weight=args.gp_weight,
                gp_center=args.gp_center,
                gp_mode=args.gp_mode,
                d_steps=args.d_steps,
                g_steps=args.g_steps,
            )

            if epoch % args.save_every == 0 or epoch == args.epochs:
                save_discriminator(D, args.out_dir, filename="D.pth")
                save_generator(G, args.out_dir, filename="G.pth")
                logger.info(f"Saved checkpoints at epoch {epoch}.")

    except KeyboardInterrupt:
        logger.warning("Interrupted by user. Saving checkpoints...")
        save_discriminator(D, args.out_dir, filename="D.pth")
        save_generator(G, args.out_dir, filename="G.pth")

    if tb is not None:
        tb.close()
    logger.info("Training complete.")


if __name__ == "__main__":
    main()