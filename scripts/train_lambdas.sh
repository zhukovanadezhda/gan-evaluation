#!/usr/bin/env bash
set -euo pipefail

name="train_gan"
outdir="outputs"
export DATA="/projects/m25146/data/"

# Lambdas for testing
LAMBDAS=(0.01 0.05 0.2 0.3 0.5 0.8 0.9 1.0 1.05)

NUM_RUNS=${#LAMBDAS[@]}
CONCURRENCY=10

sbatch --array=0-$((NUM_RUNS-1))%${CONCURRENCY} <<'EOT'
#!/bin/bash
#SBATCH -p mesonet
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --mem=2G
#SBATCH --account=m25146
#SBATCH --job-name=train_lpr_gan
#SBATCH --output=outputs/%x_%A_%a.out
#SBATCH --error=outputs/%x_%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source venv/bin/activate
export PYTHONPATH="$SLURM_SUBMIT_DIR:${PYTHONPATH:-}"
export MPLBACKEND=Agg
export DATA="/projects/m25146/data/"

log(){ echo -e "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

LAMBDAS=(0.01 0.05 0.2 0.3 0.5 0.8 0.9 1.0 1.05)
LAMBDA_PR="${LAMBDAS[$SLURM_ARRAY_TASK_ID]}"

# Constant Hyperparams
EPOCHS=100
BATCH_SIZE=128
Z_DIM=100
D_STEPS=5
G_STEPS=1
GP_WEIGHT=5.0
GP_CENTER=1.0
GP_MODE="interpolate"

# Folders per job + lambda
TB_DIR="runs/${SLURM_JOB_ID}_lambda=${LAMBDA_PR}"
OUT_DIR="checkpoints/${SLURM_JOB_ID}_lambda=${LAMBDA_PR}"
mkdir -p "$TB_DIR" "$OUT_DIR" "outputs"

# Snapshot of model config
cat > "${OUT_DIR}/config.yaml" <<YAML
job:
  slurm_job_id: ${SLURM_JOB_ID}
  slurm_array_id: ${SLURM_ARRAY_TASK_ID}
train:
  epochs: ${EPOCHS}
  batch_size: ${BATCH_SIZE}
  z_dim: ${Z_DIM}
  lambda_pr: ${LAMBDA_PR}
  d_steps: ${D_STEPS}
  g_steps: ${G_STEPS}
  gp_weight: ${GP_WEIGHT}
  gp_center: ${GP_CENTER}
  gp_mode: ${GP_MODE}
outputs:
  checkpoints_dir: ${OUT_DIR}
  tensorboard_dir: ${TB_DIR}
YAML

log "Python: $(which python)"
log "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
log "LambdaPR=${LAMBDA_PR} | OUT_DIR=${OUT_DIR}"

python train.py \
  --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --z_dim "${Z_DIM}" \
  --lambda_pr "${LAMBDA_PR}" \
  --d_steps "${D_STEPS}" \
  --g_steps "${G_STEPS}" \
  --gp_weight "${GP_WEIGHT}" \
  --gp_center "${GP_CENTER}" \
  --gp_mode "${GP_MODE}" \
  --tb_dir "${TB_DIR}" \
  --out_dir "${OUT_DIR}" \
  --gpus 1

log "Done. Checkpoints -> ${OUT_DIR}"
EOT
