name="generate_images"
outdir="outputs"
    echo "Launching test for $name"
    
    sbatch <<EOT
#!/bin/bash
#SBATCH -p mesonet 
#SBATCH -N 1
#SBATCH -c 28
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --mem=256G
#SBATCH --account=m25146              # Your project account
#SBATCH --job-name=generation         # Job name
#SBATCH --output=${outdir}/%x_%j.out  # Standard output and error log
#SBATCH --error=${outdir}/%x_%j.err   # Error log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source venv/bin/activate
export PYTHONPATH="$SLURM_SUBMIT_DIR:$PYTHONPATH"
export MPLBACKEND=Agg

log() { echo -e "[\$(date '+%Y-%m-%d %H:%M:%S')] \$*"; }

# Train embedder if not exists
if [ ! -f checkpoints/embedder.pt ]; then
  log "Training MNIST embedder."
  python -m metrics.train_mnist_embedder \
    --epochs 5 \
    --batch_size 128 \
    --lr 1e-3 \
    --save_path checkpoints/embedder.pt
else
  log "Embedder already exists in checkpoints/embedder.pt."
fi

# Generate samples
log "Generating samples."
python generate.py

# Evaluate with PRD curves
log "Computing PRD curves."
python -m metrics.prd_curves \
  --real_mnist \
  --gen_dir samples \
  --out outputs/prd_curves.png 2>> ${outdir}/generation_${SLURM_JOB_ID}.out


log "Generation and evaluation done."
EOT