"""
Implements GAN λ-Precision-Recall divergence losses.

Implementation based on Alex Vérine et al., "λ-PR Divergence GANs"
(https://github.com/AlexVerine/RejectBigGan).

Provides:
  - load_loss(config) -> (gen_loss_fn, dis_loss_fn)
  - pr_dis_loss(dis_fake, dis_real, lam)
  - pr_gen_loss(dis_fake, lam)
  - gradient_penalty(D, x_real, x_fake, ...)

Notes
- The discriminator must output RAW LOGITS (no Sigmoid).
- Real images fed to the discriminator should be scaled to
  the same range as G(x) (e.g., [-1,1] if G uses tanh).
"""

from __future__ import annotations
from typing import Callable, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

Tensor = torch.Tensor
EPS = 1e-8


def pr_dis_loss(
    dis_fake: Tensor,
    dis_real: Tensor,
    lam: float
    ) -> Tuple[Tensor, Tensor]:
    """
    Discriminator loss (dual form):
      dis_fake <- clamp(dis_fake, min=0)
      L_real   = - E[T(x_real)]
      L_fake   =   E[T(x_fake) / λ]
      Minimize (L_real + L_fake)

    Args:
      dis_fake: logits T(x_fake)
      dis_real: logits T(x_real)
      lam     : λ > 0

    Returns:
      (L_real, L_fake): Tuple of losses
    """
    # Clamp fake scores at 0 from below
    dis_fake = torch.clamp(dis_fake, min=0.0)

    L_real = (-dis_real).mean()
    L_fake = (dis_fake / max(lam, EPS)).mean()

    return L_real, L_fake


def pr_gen_loss(dis_fake: Tensor, lam: float) -> Tensor:
    """
    Generator loss:
      dis_fake <- clamp(dis_fake, max=λ)
      L_G      = - E[T(x_fake) / λ]

    Args:
      dis_fake: logits T(x_fake)
      lam     : λ > 0

    Returns:
      Generator loss
    """
    dis_fake = torch.clamp(dis_fake, max=lam)

    return (-(dis_fake / max(lam, EPS))).mean()


def gradient_penalty(
    D: nn.Module,
    x_real: Tensor,
    x_fake: Tensor,
    gamma: float = 10.0,
    center: float = 1.0,
    mode: str = "interpolate",
) -> Tensor:
    """
    Zero-centered gradient penalty on ||∇_x D(x̂)||:
        GP = gamma * E[(||∇||_2 - center)^2]

    Args:
      D:      discriminator (returns logits)
      x_real: real samples
      x_fake: fake samples
      gamma:  weight
      center: target norm (1.0 typical)
      mode:   "interpolate" | "real" | "fake"

    Returns:
      gradient penalty scalar
    """
    assert mode in {"interpolate", "real", "fake"}
    if mode == "interpolate":
        eps = torch.rand(x_real.size(0), 1, device=x_real.device)
        while eps.dim() < x_real.dim():
            eps = eps.unsqueeze(-1)
        x_hat = eps * x_real + (1.0 - eps) * x_fake
    elif mode == "real":
        x_hat = x_real
    else:
        x_hat = x_fake

    x_hat = x_hat.detach().requires_grad_(True)
    d_hat = D(x_hat)
    ones = torch.ones_like(d_hat, device=x_hat.device)

    grads = torch.autograd.grad(
        outputs=d_hat,
        inputs=x_hat,
        grad_outputs=ones,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    grad_norm = grads.flatten(1).norm(2, dim=1)
    gp = gamma * ((grad_norm - center) ** 2).mean()

    return gp


def load_loss(
    config: Dict
    ) -> Tuple[Callable[[Tensor], Tensor],
               Callable[[Tensor, Tensor], Tuple[Tensor, Tensor]]]:
    """
    Returns λ-PR losses.

    config:
      - "lambda": float > 0

    Usage (discriminator step, G frozen):
      gen_loss_fn, dis_loss_fn = load_loss({"lambda": 1.0})
      L_real, L_fake = dis_loss_fn(T_fake, T_real)
      loss_D = L_real + L_fake + gp_weight * gradient_penalty(...)
    """
    lam = float(config.get("lambda", 1.0))

    def _gen_loss(dis_fake: Tensor) -> Tensor:
        return pr_gen_loss(dis_fake, lam)

    def _dis_loss(dis_fake: Tensor, dis_real: Tensor) -> Tuple[Tensor, Tensor]:
        return pr_dis_loss(dis_fake, dis_real, lam)

    return _gen_loss, _dis_loss
