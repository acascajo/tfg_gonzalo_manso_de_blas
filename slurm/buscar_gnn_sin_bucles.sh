#!/bin/bash
# Búsqueda con Optuna de la GNN sin bucles en el grafo de mensajes. 
#SBATCH --job-name=buscar_gnn_sin_bucles
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_geforce_rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
date
hostname
nvidia-smi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
source ~/venvs/tfg/bin/activate
cd ~/tfg
echo "commit: $(git rev-parse --short HEAD)"
git status --short

# Carpeta nueva: si optuna.db ya existe, el estudio se retoma
/usr/bin/time -v python -m scripts.buscar_gnn --config configs/gnn_full_t10_sin_bucles.yaml \
    --salida results/gnn/optuna_sin_bucles --pruebas 12 --horas 21
date
