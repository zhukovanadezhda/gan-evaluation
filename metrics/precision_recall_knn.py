import argparse
import json
import os

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torchvision import datasets, transforms

from metrics.train_mnist_embedder import embed_fn_lenet
from utils import set_seed, load_images_from_dir

# Based on Kynkäänniemi et al., "Improved Precision and Recall Metric for Assessing Generative Models" (ICCV 2019)

def _knn_kth_radius(X, k=3):
    """
    Compute the distance from each point in X to its k-th nearest neighbor in X.
    
    Parameters
    ----------
    X : array-like, shape (N, D)
        Data points in feature space.
    k : int
        Number of neighbors (k >= 1 and k < N).
    
    Returns
    -------
    radii : np.ndarray, shape (N,)
        Distance to the k-th nearest neighbor for each point.
    """
    X = np.asarray(X, dtype=np.float32)
    N = X.shape[0]
    if k >= N:
        raise ValueError(f"k = {k} must be smaller than number of samples N = {N}")
    if k < 1:
        raise ValueError("k must be >= 1")

    # k+1 because the nearest neighbor of a point is itself (distance 0)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=-1)
    nn.fit(X)
    dists, _ = nn.kneighbors(X, return_distance=True)

    # dists[:, 0] is distance to self (0), so the k-th neighbor is at index k
    kth_radii = dists[:, k]
    return kth_radii


def precision_recall_f1_knn(real_feats, gen_feats, k=3):
    """
    Improved Precision and Recall for Distributions (Kynkäänniemi et al., ICCV 2019).

    This implementation assumes real_feats and gen_feats are already in a
    meaningful embedding space (e.g. features from a classifier).

    Steps:
      1. Compute R_real: average distance to k-th NN within real set.
      2. Compute R_gen : average distance to k-th NN within generated set.
      3. Recall:
         A real sample is 'covered' if its k-th nearest generated neighbor
         is within radius R_gen.
      4. Precision:
         A generated sample is 'covered' if its k-th nearest real neighbor
         is within radius R_real.

    Parameters
    ----------
    real_feats : array-like, shape (N_r, D)
        Feature vectors for real samples.
    gen_feats : array-like, shape (N_g, D)
        Feature vectors for generated samples.
    k : int
        Number of neighbors for kNN (typically small, e.g. 3 or 5).

    Returns
    -------
    precision : float
    recall : float
    f1 : float
    """
    real_feats = np.asarray(real_feats, dtype=np.float32)
    gen_feats = np.asarray(gen_feats, dtype=np.float32)

    if real_feats.ndim != 2 or gen_feats.ndim != 2:
        raise ValueError("real_feats and gen_feats must be rank-2 (N, D) arrays.")
    if real_feats.shape[1] != gen_feats.shape[1]:
        raise ValueError(
            f"Feature dimensionality mismatch: "
            f"real_feats has D={real_feats.shape[1]}, "
            f"gen_feats has D={gen_feats.shape[1]}"
        )

    # 1) Self kNN radii => global radii R_real, R_gen
    radii_real = _knn_kth_radius(real_feats, k=k)
    radii_gen  = _knn_kth_radius(gen_feats,  k=k)

    R_real = float(radii_real.mean())
    R_gen  = float(radii_gen.mean())

    # 2) Recall: how many real samples are covered by generated ones?
    # Fit kNN on generated features, query for real features.
    nn_gen = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
    nn_gen.fit(gen_feats)
    dists_real_to_gen, _ = nn_gen.kneighbors(real_feats, return_distance=True)

    # Use k-th neighbor distance as in the paper's variant
    kth_real_to_gen = dists_real_to_gen[:, -1]
    covered_real = (kth_real_to_gen <= R_gen)
    recall = float(covered_real.mean())

    # 3) Precision: how many generated samples are covered by real ones?
    nn_real = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
    nn_real.fit(real_feats)
    dists_gen_to_real, _ = nn_real.kneighbors(gen_feats, return_distance=True)

    kth_gen_to_real = dists_gen_to_real[:, -1]
    covered_gen = (kth_gen_to_real <= R_real)
    precision = float(covered_gen.mean())

    # 4) F1 score (with epsilon to avoid division by zero)
    eps = 1e-8
    f1 = 2 * precision * recall / (precision + recall + eps)

    return precision, recall, f1

def compute_pr_knn(real_imgs, gen_imgs, device, k=3, embed_path="checkpoints/embedder.pt"):
    """
    Wrapper to compute kNN-based Precision and Recall from images.

    Parameters
    ----------
    real_imgs: torch.Tensor, shape (N_r, 1, 28, 28)
        Real images in [0, 1].
    gen_imgs: torch.Tensor, shape (N_g, 1, 28, 28)
        Generated images in [0, 1].
    device: torch.device
        Device to run embedding on.
    k: int
        Number of neighbors for kNN.
    embed_path: str
        Path to the embedder model checkpoint.

    Returns
    -------
    precision: float
    recall: float
    f1: float
    """
    # Extract features
    real_feats = embed_fn_lenet(real_imgs, device, embed_path=embed_path)
    gen_feats = embed_fn_lenet(gen_imgs, device, embed_path=embed_path)

    return precision_recall_f1_knn(real_feats, gen_feats, k=k)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute kNN-based Precision/Recall/F1 using a trained embedder "
                    "(Improved Precision and Recall for Distributions, 2019)."
    )
    parser.add_argument(
        "--real_mnist",
        action="store_true",
        help="Use MNIST test set as real images."
    )
    parser.add_argument(
        "--real_dir",
        type=str,
        help="Path to directory with real images (if not using --real_mnist)."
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
        "--k",
        type=int,
        default=3,
        help="Number of neighbors for kNN-based PR metric (default: 3)."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of images from each set."
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output JSON path for metrics (e.g. outputs/pr_knn.json)."
    )
    return parser.parse_args()


if __name__ == "__main__":
    set_seed()
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load real images
    if args.real_mnist:
        ds = datasets.MNIST(
            root="data",
            train=False,
            transform=transforms.ToTensor(),
            download=True
        )
        n = len(ds) if args.limit is None else min(args.limit, len(ds))
        real_imgs = torch.stack([ds[i][0] for i in range(n)], dim=0)
    else:
        if args.real_dir is None:
            raise ValueError("Either --real_mnist or --real_dir must be specified.")
        real_imgs = load_images_from_dir(args.real_dir, args.limit)

    # Load generated images
    gen_imgs = load_images_from_dir(args.gen_dir, args.limit)

    # Match counts
    n = min(real_imgs.size(0), gen_imgs.size(0))
    real_imgs = real_imgs[:n]
    gen_imgs = gen_imgs[:n]

    # Compute kNN-based PRF
    precision, recall, f1 = compute_pr_knn(
        real_imgs, gen_imgs, device, k=args.k, embed_path=args.embedder
    )

    # Save JSON
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    meta = {
        "k": args.k,
        "limit": args.limit,
        "n_used": int(n),
        "real_mnist": bool(args.real_mnist),
        "real_dir": None if args.real_mnist else os.path.abspath(args.real_dir),
        "gen_dir": os.path.abspath(args.gen_dir),
        "embedder": os.path.abspath(args.embedder),
        "device": str(device),
    }
    data = {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "meta": meta,
    }
    with open(args.out, "w") as f:
        json.dump(data, f, indent=2)

    print(f"kNN PR metrics written to: {args.out}")