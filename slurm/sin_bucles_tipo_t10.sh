#!/bin/bash
# Qué tipo de bucle pesa más en el modelo final: reinversiones, conversiones u otros, cada uno con su azar.
#SBATCH --job-name=sin_bucles_tipo_t10
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_geforce_rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
date
hostname
nvidia-smi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
source ~/venvs/tfg/bin/activate
cd ~/tfg
echo "commit: $(git rev-parse --short HEAD)"
git status --short
sha256sum data/raw/HI-Small_Trans.csv

# 1) Etiquetas de los bucles por edge_id 
/usr/bin/time -v python -m scripts.etiquetar_bucles --grafo data/processed/amlworld_full.pt \
    --salida data/processed/bucles_tipo.pt --json results/bucles_tipo.json

# 2) normal + sin_bucles + 3 tipos × (sin el tipo + 3 azar), 5 semillas
/usr/bin/time -v python -m scripts.gnn_sin_bucles --config configs/gnn_full_t10.yaml \
    --salida results/gnn/full_t10_bucles_tipo --por_tipo data/processed/bucles_tipo.pt
date
