import argparse
import csv
import glob
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from torchvision import datasets, transforms
from torchvision.io import read_image

from metrics.train_mnist_embedder import LeNetEmbedder, load_embedder
from utils import set_seed

# Based on Sajjadi et al., "Assessing Generative Models via Precision and Recall" (NeurIPS 2018)
# Implementation inspired by Alex Vérine et al., "λ-PR Divergence GANs" — https://github.com/AlexVerine/RejectBigGan


def get_features(model, images, device):
    """
    Compute embeddings from a pretrained classifier.
    The model should output the feature vector before the final classification layer.
    """
    model.eval()
    with torch.no_grad():
        images = images.to(device)
        feats = model(images)
        feats = feats / (feats.norm(dim=1, keepdim=True) + 1e-8)
    return feats


def histogram(X, centers):
    """
    Assign embeddings to nearest cluster center and return normalized histogram (NumPy).
    X, centers: NumPy arrays of shape [N, D] and [K, D].
    """
    dist = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
    labels = dist.argmin(axis=1)
    hist, _ = np.histogram(labels, bins=np.arange(len(centers) + 1))
    hist = hist.astype(np.float64)
    hist /= (hist.sum() + 1e-12)
    return hist



def prd_from_hist(p, q, num_angles=100, epsilon=1e-10):
    """
    Compute PRD curve using angle-based sweep (as in Sajjadi & Vérine).
    """
    angles = np.linspace(epsilon, np.pi / 2 - epsilon, num=num_angles)
    slopes = np.tan(angles)
    precisions, recalls = [], []
    for s in slopes:
        prec = np.minimum(s * p, q).sum()
        rec = np.minimum(p, q / (s + 1e-12)).sum()
        precisions.append(prec)
        recalls.append(rec)
    return np.array(precisions), np.array(recalls)


def compute_prd_from_embeddings(real_feats, gen_feats, k=30, n_init=10, seed=42):
    """
    Compute PRD curve directly from precomputed embeddings.
    real_feats, gen_feats: NumPy arrays of shape [N, D].
      1. Cluster union of real + gen features with k-means.
      2. Build histograms for both sets.
      3. Compute PRD curve.
    Returns: (precision, recall) as NumPy arrays.
    """
    X = np.concatenate([real_feats, gen_feats], axis=0)
    kmeans = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)
    centers = kmeans.cluster_centers_

    p = histogram(real_feats, centers)
    q = histogram(gen_feats, centers)

    return prd_from_hist(p, q)


def compute_prd(real_imgs, gen_imgs, embed_fn, device, k=30, n_init=10, seed=42):
    """
    Compute PRD curve from image tensors using an embedding function.
    real_imgs, gen_imgs: torch.Tensors of shape [N, 1, 28, 28] in [0,1] (gray scale).
      1. Extract embeddings for real and generated images.
      2. Call compute_prd_from_embeddings() on those features.
    Returns: (precision, recall) as NumPy arrays.
    """
    real_feats = embed_fn(real_imgs, device)
    gen_feats  = embed_fn(gen_imgs,  device)

    # convert to NumPy if needed
    if isinstance(real_feats, torch.Tensor):
        real_feats = real_feats.cpu().numpy()
    if isinstance(gen_feats, torch.Tensor):
        gen_feats = gen_feats.cpu().numpy()

    return compute_prd_from_embeddings(real_feats, gen_feats, k=k, n_init=n_init, seed=seed)


def plot_prd(prec, rec, output_dir, label=None):
    """
    Plot PRD curve.
    """
    plt.plot(rec, prec, label=label)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, linestyle='--', alpha=0.4)
    if label:
        plt.legend()
    plt.savefig(output_dir, bbox_inches="tight", dpi=150)
    plt.close()


@torch.no_grad()
def embed_fn_lenet(imgs, device, batch_size=512):
    """
    imgs in [0,1], shape [N,1,28,28]; returns L2-normalized 128-d features (NumPy).
    """
    net, device = load_embedder("checkpoints/embedder.pt", device=device)
    feats = []
    for i in range(0, imgs.size(0), batch_size):
        b = imgs[i:i+batch_size].to(device)
        f = net(b, return_feat=True)
        f = f / (f.norm(dim=1, keepdim=True) + 1e-8)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute PRD curves using a trained embedder."
        )
    parser.add_argument(
        "--real_mnist",
        action="store_true",
        help="Use MNIST test set as real images."
    )
    parser.add_argument(
        "--real_dir",
        type=str,
        help="Path to directory with real images."
    )
    parser.add_argument(
        "--gen_dir",
        type=str,
        required=True,
        help="Directory with generated images."
    )
    parser.add_argument(
        "--embedder",
        type=str,
        default="checkpoints/embedder.pt",
        help="Path to embedder model."
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output path for PRD plot (e.g. outputs/prd_curve.png)."
    )
    parser.add_argument(
        "--kmeans",
        type=int,
        default=30
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of images from each set."
        )
    return parser.parse_args()


if __name__ == "__main__":
    set_seed()

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load real images
    if args.real_mnist:
        tfm = transforms.Compose([transforms.ToTensor()])
        ds = datasets.MNIST(
            root="data", train=False, transform=tfm, download=True
        )
        real_imgs = torch.stack(
            [ds[i][0] for i in range(len(ds) if args.limit is None else min(args.limit, len(ds)))],
            dim=0 
        )
    else:
        paths = sorted(glob.glob(os.path.join(args.real_dir, "*.png")))
        if args.limit:
            paths = paths[:args.limit]
        
        # Read and convert images to grayscale
        real_imgs = torch.stack([
            read_image(p).float() / 255.0 for p in paths
        ], dim=0)

        # Ensure the images are grayscale [N, 1, 28, 28]
        if real_imgs.shape[1] == 3:
            real_imgs = real_imgs.sum(dim=1, keepdim=True)

    # Load generated images
    gen_paths = sorted(glob.glob(os.path.join(args.gen_dir, "*.png")))
    if args.limit:
        gen_paths = gen_paths[:args.limit]
    gen_imgs = torch.stack([read_image(p).float() / 255.0 for p in gen_paths], dim=0)

    # Ensure generated images are grayscale [N,1,28,28]
    if gen_imgs.shape[1] == 3:
        gen_imgs = gen_imgs.sum(dim=1, keepdim=True)

    # Compute PRD
    prec, rec = compute_prd(
        real_imgs, gen_imgs, embed_fn_lenet, device, k=args.kmeans
        )

    # Save outputs
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plot_prd(prec, rec, args.out)

