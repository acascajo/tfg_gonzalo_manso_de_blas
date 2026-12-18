#!/bin/bash
# GNN t10 reentrenada sin bucles, una semilla por tarea.
#   sbatch slurm/gnn_t10_sin_bucles.sh
#SBATCH --job-name=gnn_t10_sin_bucles
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_geforce_rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-4%2
#SBATCH --output=logs/%x_%A_%a.out
date
hostname
nvidia-smi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
source ~/venvs/tfg/bin/activate
cd ~/tfg
echo "commit: $(git rev-parse --short HEAD)"
git status --short
/usr/bin/time -v python -m scripts.entrenar_gnn --config configs/gnn_full_t10_sin_bucles.yaml --semilla $SLURM_ARRAY_TASK_ID
date
