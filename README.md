# Learning and Evaluating Generative Adversarial Networks

An experimental study of the fidelity–diversity trade-off in generative modelling on MNIST.

**Team project:** Morgan Colin-Mourre, Adrien Guittard and Nadezhda Zhukova.

[Project report (PDF)](report.pdf) · [Presentation (PDF)](slides.pdf)

## Research questions

- How does varying the precision-recall divergence parameter (λ) affect sample fidelity, diversity and mode collapse?
- How does density-based instance selection in the training dataset affect generated samples?
- Do different quantitative precision-recall evaluations capture the same aspects of sample quality?

## Methodology

- MLP-based generator and discriminator trained on MNIST using a λ-PR loss and gradient penalty.
- Density-based instance selection using nearest-neighbour distances in a learned embedding space, either globally or per digit class.
- Evaluation with clustering-based precision–recall distribution (PRD) curves and a kNN-based precision/recall variant using a CNN embedder.

## Selected results

The original coursework report observed the following scores for models trained with different λ values (no instance selection):

| λ | Precision | Recall |
|---:|---:|---:|
| 0.05 | 0.922 | 0.001 |
| 0.20 | 0.606 | 0.090 |
| 0.50 | 0.416 | 0.660 |
| 0.80 | 0.417 | 0.654 |
| 1.00 | 0.056 | 0.680 |

In these experiments, smaller λ values were associated with high precision but poor coverage, including mode collapse. Instance selection also tended to trade recall for precision. Sample images, PRD curves and the full experimental discussion are available in the [report](report.pdf).

## Repository structure

| Path | Purpose |
|---|---|
| `model.py` | Generator and discriminator architectures |
| `losses.py` | λ-PR losses and gradient penalty |
| `train.py` | GAN training |
| `generate.py` | Sample generation |
| `instance_selection.py` | Density-based selection of training examples |
| `metrics/` | CNN embedding, PRD curves and kNN-based evaluation |
| `scripts/` | Original SLURM job templates, with cluster-specific settings removed |
| `checkpoints/*/config.yaml` | Original experiment configurations (weights excluded) |

## Getting started

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Train the feature embedder, then a GAN with one of the original λ settings:

```bash
python -m metrics.train_mnist_embedder
python train.py --epochs 100 --lambda_pr 0.8 --d_steps 5 --g_steps 1 --gp_weight 5.0 --out_dir checkpoints
```

Generate samples and evaluate them:

```bash
python generate.py --ckpt checkpoints --num_samples 10000
python -m metrics.prd_curves --real_mnist --gen_dir samples --out outputs/prd_curve.png
python -m metrics.precision_recall_knn --real_mnist --gen_dir samples --out outputs/pr_knn.json
```

For an instance-selection experiment, train the embedder first, then add `--alpha 0.3` to the GAN training command. The original GPU-cluster scripts are provided as references and require adaptation to your own account and environment.


## References

- Goodfellow et al., *Generative Adversarial Nets* (NeurIPS 2014).
- Vérine et al., *Precision-Recall Divergence Optimization* (NeurIPS 2023).
- Sajjadi et al., *Assessing Generative Models via Precision and Recall* (NeurIPS 2018).
- Kynkäänniemi et al., *Improved Precision and Recall Metric for Assessing Generative Models* (ICCV 2019).
- DeVries et al., *Instance Selection for GANs* (NeurIPS 2020).
