#!/bin/bash
# Cuánto depende el modelo final (candidata B) de los bucles. 
#SBATCH --job-name=sin_bucles_t10
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_geforce_rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
date
hostname
nvidia-smi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
source ~/venvs/tfg/bin/activate
cd ~/tfg
echo "commit: $(git rev-parse --short HEAD)"
git status --short
/usr/bin/time -v python -m scripts.gnn_sin_bucles --config configs/gnn_full_t10.yaml --salida results/gnn/full_t10_sin_bucles
date
