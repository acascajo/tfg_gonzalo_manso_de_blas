#!/bin/bash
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
/usr/bin/time -v python -m scripts.entrenar_gnn --config $1 --semilla $SLURM_ARRAY_TASK_ID
date