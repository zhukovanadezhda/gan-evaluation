name="train_gan"
outdir="outputs"
n_gpu=1
export DATA="/projects/m25146/data/"

    echo "Launching test for $name"
    
    sbatch <<EOT
#!/bin/bash
#SBATCH -p mesonet 
#SBATCH -N 1
#SBATCH -c 28
#SBATCH --gres=gpu:${n_gpu}
#SBATCH --time=00:05:00
#SBATCH --mem=256G
#SBATCH --account=m25146              # Your project account 
#SBATCH --job-name=gan_train          # Job name
#SBATCH --output=${outdir}/%x_%j.out  # Standard output and error log
#SBATCH --error=${outdir}/%x_%j.err   # Error log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source venv/bin/activate
export PYTHONPATH="$SLURM_SUBMIT_DIR:$PYTHONPATH"
export MPLBACKEND=Agg

log() { echo -e "[\$(date '+%Y-%m-%d %H:%M:%S')] \$*"; }
log "Python: \$(which python)"
log "CUDA_VISIBLE_DEVICES=\$CUDA_VISIBLE_DEVICES"

# Train GAN model
log "Training model"
python train.py \
  --epochs 50 \
  --batch_size 128 \
  --lambda_pr 1.0 \
  --gp_weight 5.0 \
  --tb_dir runs/pr_lambda1 \
  --gpus ${n_gpu} &> ${outdir}/training_${SLURM_JOB_ID}.out

log "Training done."
EOT

