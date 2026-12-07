#!/bin/bash
#SBATCH --job-name=buscar_gnn
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_geforce_rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

# Qué máquina y qué GPU han tocado, y a qué hora empieza (para el capítulo de rendimiento)
date
hostname
nvidia-smi

# PyTorch: tantos hilos como núcleos reservados, ni uno más
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

source ~/venvs/tfg/bin/activate
cd ~/tfg

# --horas 21: Optuna no empieza pruebas nuevas pasadas 21 h; deja 3 h para la última antes del límite de Slurm
/usr/bin/time -v python -m scripts.buscar_gnn --config configs/gnn_full_sinpeso.yaml \
    --salida results/gnn/optuna --pruebas 12 --horas 21

date   # hora de fin