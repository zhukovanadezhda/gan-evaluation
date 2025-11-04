name="generate_images"
outdir="outputs"
    echo "Launching test for $name"
    
    sbatch <<EOT
#!/bin/bash
#SBATCH -p mesonet 
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --mem=25G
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

# Generate samples
log "Generating samples."
python generate.py

log "Generation done."
EOT