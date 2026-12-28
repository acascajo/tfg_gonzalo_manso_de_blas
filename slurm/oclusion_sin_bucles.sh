#!/bin/bash
# Oclusión de casos del ataque contra el modelo sin bucles (3 capas). Necesita antes ataque_defensa_sin_bucles.sh:
#   sbatch slurm/oclusion_sin_bucles.sh
#SBATCH --job-name=oclusion_sin_bucles
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_geforce_rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -e
date
hostname
nvidia-smi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
source ~/venvs/tfg/bin/activate
cd ~/tfg
echo "commit: $(git rev-parse --short HEAD)"
git status --short

/usr/bin/time -v python -u -m scripts.ocluir --config configs/oclusion_sin_bucles.yaml
date
