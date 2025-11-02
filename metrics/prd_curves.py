import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from metrics.train_mnist_embedder import LeNetEmbedder, load_embedder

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

def plot_prd(prec, rec, label=None):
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
    plt.show()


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


# Example usage
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    N = 5000
    real_imgs = torch.rand(N, 1, 28, 28)           # replace with real MNIST batch
    gen_imgs  = torch.rand(N, 1, 28, 28)           # replace with GAN samples

    prec, rec = compute_prd(real_imgs, gen_imgs, embed_fn_lenet, device, k=20)
    plot_prd(prec, rec, label="Example λ=1")
