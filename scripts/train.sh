name="train_lpr_gan"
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
#SBATCH --job-name=${name}            # Job name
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

# ----- Train GAN model -----
# Hyperparameters
EPOCHS=100
BATCH_SIZE=128
Z_DIM=100
LAMBDA_PR=1.0
D_STEPS=5
G_STEPS=1
GP_WEIGHT=5.0
GP_CENTER=1.0
GP_MODE="interpolate"

# Job-scoped outputs
TB_DIR="runs/\${SLURM_JOB_NAME}_\${SLURM_JOB_ID}"
OUT_DIR="checkpoints/\${SLURM_JOB_ID}"

# Start training
log "Starting training…"
python train.py \
  --epochs "\$EPOCHS" \
  --batch_size "\$BATCH_SIZE" \
  --z_dim "\$Z_DIM" \
  --lambda_pr "\$LAMBDA_PR" \
  --d_steps "\$D_STEPS" \
  --g_steps "\$G_STEPS" \
  --gp_weight "\$GP_WEIGHT" \
  --gp_center "\$GP_CENTER" \
  --gp_mode "\$GP_MODE" \
  --tb_dir "\$TB_DIR" \
  --out_dir "\$OUT_DIR" \
  --gpus 1 \

log "Training done."
EOT

