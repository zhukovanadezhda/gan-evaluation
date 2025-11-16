from __future__ import annotations
import os
import sys
import argparse
import logging
from typing import Tuple
import numpy as np
import random

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.neighbors import NearestNeighbors

from model import Discriminator, Generator
from utils import set_seed, save_discriminator, save_generator, load_generator_from_cpt
from losses import load_loss, gradient_penalty
from metrics.train_mnist_embedder import load_embedder, save_embedder, LeNetEmbedder
from metrics.prd_curves import embed_fn_lenet
import metrics.train_mnist_embedder



# %reload_ext autoreload
# %autoreload 2

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="[{asctime}] {message}",
    style="{",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Instance Selection on MNIST to use for GANs."
        )
    parser.add_argument("--alpha", type=float, default=0.3, help="Percentage of data removed by instance selection")
    parser.add_argument("--data_root", type=str, default=os.getenv("DATA", "data"))
    
    return parser.parse_args()


def plot_rdn_img(data, n_rows=4, n_cols=4, seed=42, is_image=False):
    #Plots n_rows x n_cols randomly selected images from a dataset
    #is_image is a boolean indicating if the entered data are images (tensor of shape [N, 1, 28, 28]) or a Dataset
    torch.manual_seed(seed)
    fig, ax = plt.subplots(figsize=(9, 9))
    if not is_image:
        for i in range(1, n_rows * n_cols + 1):
            random_idx = torch.randint(0, len(data), size=[1]).item()
            img, label = data[random_idx]
            fig.add_subplot(n_rows, n_cols, i)
            plt.imshow(img.squeeze(), cmap="gray")
            plt.title(data.classes[label])
            ax.axis(False)
    else:
        for i in range(1, n_rows * n_cols + 1):
            random_idx = torch.randint(0, data.shape[0], size=[1]).item()
            img = data[random_idx, :, :, :]
            fig.add_subplot(n_rows, n_cols, i)
            plt.imshow(img.squeeze(), cmap="gray")
            ax.axis(False)
    plt.show()


def instance_selection_simple(data, device, alpha=0.3, return_sorted=False):
    #Performs instance selection (with KNN score), removing the alpha % of images with the lowest score
    #Returns two datasets, splitting the rejected and accepted images
    #Does NOT condition the selection on the label of images (tends to keep more 1s, for example)
    real_img = torch.stack([data[i][0] for i in range(len(data))], dim=0) #Tensor of size [N, 1, 28, 28]

    z = embed_fn_lenet(real_img, device, embed_path="checkpoints/embedder.pt") #Ndarray of embeddings, size [N, 128]
    nbrs = NearestNeighbors(n_neighbors=6, metric='euclidean').fit(z)
    distances, indices = nbrs.kneighbors(z)
    scores = np.multiply(distances[:, 5], -1)
    
    sorting_order = np.argsort(scores) 
    data_sorted = Subset(data, sorting_order)
    rejected_data = Subset(data_sorted, [i for i in range(int(alpha*z.shape[0]))])
    accepted_data = Subset(data_sorted, [i for i in range(int(alpha*z.shape[0]), z.shape[0])])

    if return_sorted:
        return data_sorted
    else:
        return accepted_data, rejected_data


def instance_selection(data, device, alpha=0.3, return_sorted=False):
    #Performs instance selection (with KNN score) on each label separately (to keep the same proportion of each class)
    #Returns two datasets, splitting the rejected and accepted images

    for target_label in range(10):
        indices = [i for i, (_, label) in enumerate(data) if label == target_label]
        filtered_data = Subset(data, indices)
        if not return_sorted:
            acc_data, rej_data = instance_selection_simple(filtered_data, device, alpha=alpha)
            
            if target_label == 0:
                tot_acc_data = acc_data
                tot_rej_data = rej_data
            else:
                tot_acc_data = ConcatDataset([tot_acc_data, acc_data])
                tot_rej_data = ConcatDataset([tot_rej_data, rej_data])

        else:
            data_sorted = instance_selection_simple(filtered_data, device, alpha=alpha, return_sorted=True)
            if target_label == 0:
                tot_data = data_sorted
            else:
                tot_data = ConcatDataset([tot_data, data_sorted])

    if return_sorted:
        return tot_data
    else:
        #Shuffling to mix labels again
        indices_acc = list(range(len(tot_acc_data)))
        random.shuffle(indices_acc)
        indices_rej = list(range(len(tot_rej_data)))
        random.shuffle(indices_rej)
        
        tot_acc_data = Subset(tot_acc_data, indices_acc)
        tot_rej_data = Subset(tot_rej_data, indices_rej)

        return tot_acc_data, tot_rej_data



def plot_best_worst_IS(data, device, top_threshold=0.9, bottom_threshold=0.1, seed=42, by_label=False):
    #Plots the images with lowest and highest score side by side for comparison
    torch.manual_seed(seed)

    if not by_label:
        data_sorted = instance_selection_simple(data, device, alpha=bottom_threshold, return_sorted=True)
        fig, ax = plt.subplots(figsize=(9, 9))
        n_rows, n_cols = 4, 4
        indices = []
        for i in range(1, n_rows * n_cols + 1):
            if i <= (n_rows * n_cols + 1)/2:
                indices.append(torch.randint(0, int(bottom_threshold*len(data_sorted)), size=[1]).item()) #Adding a bad image
            else: 
                indices.append(torch.randint(int(top_threshold*len(data)), len(data_sorted), size=[1]).item()) #Adding a bad image

        for i in range(1, n_rows * n_cols + 1):
            img, label = data_sorted[indices[i-1]]
            fig.add_subplot(n_rows, n_cols, i)
            plt.imshow(img.squeeze(), cmap="gray")
            ax.axis(False)

    if by_label: #Plots 10 rows with 2 x 3 columns, each row being a different label, the first 3 columns being the "worst" images and top 3 being the "best"
        data_sorted = instance_selection(data, device, alpha=bottom_threshold, return_sorted=True)
        labels = np.array([label for _, label in data_sorted])
        n_rows, n_cols = 10, 3

        indices = []
        for i in range(n_rows * n_cols * 2):
            target_label = int(np.floor(i/ (n_cols * 2) ))
            target_indices = np.where(labels==target_label)[0]
            if i % (n_cols * 2) < n_cols:
                indices.append( random.randint(int(target_indices[0]), 
                                                    int(target_indices[int(bottom_threshold*target_indices.shape[0])])) )
            else:
                indices.append( random.randint(int(target_indices[int(top_threshold*target_indices.shape[0])]), 
                                                    int(target_indices[target_indices.shape[0]-1])) ) 


        fig = plt.figure(figsize=(8, 5))  

        gs = fig.add_gridspec(1, 2, left=0.05, right=0.95, top=0.95, bottom=0.05, 
                      wspace=0.2)  

        gs_left = gs[0].subgridspec(n_rows, n_cols, wspace=0, hspace=0.0)
        gs_right = gs[1].subgridspec(n_rows, n_cols, wspace=0, hspace=0.0)

        axs_left = []
        axs_right = []
        for i in range(n_rows):
            for j in range(n_cols):
                axs_left.append(fig.add_subplot(gs_left[i, j]))
                axs_right.append(fig.add_subplot(gs_right[i, j]))

        for ax in axs_left + axs_right:
            ax.axis("off")

        for i in range(len(indices)):
            img, label = data_sorted[indices[i]]
            col = i % (n_cols * 2)
            row = i // (n_cols * 2)
            if col < n_cols:
                ax = axs_left[row * n_cols + col]
            else:
                ax = axs_right[row * n_cols + (col - n_cols)]
            
            ax.imshow(img.squeeze(), cmap="gray")

    plt.show()



def test():
    set_seed()
    args = parse_args()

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

    #Load MNIST data
    tfm = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
    ])
    train_ds = datasets.MNIST(
        root=args.data_root,
        train=True,
        transform=tfm,
        download=True
    )

    ds = datasets.MNIST(
    root="data",
    train=False,
    transform=transforms.ToTensor(),
    download=True
    )

    plot_best_worst_IS(train_ds, device, top_threshold=0.7, bottom_threshold=0.1, seed=42, by_label=True)
