#!/bin/bash
# Ataque y defensa con el modelo final sin bucles (3 capas), como ataque_defensa_t10.sh
#SBATCH --job-name=ataque_defensa_sin_bucles
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_geforce_rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -e   # si un paso falla, para: no sigue con datos a medias
date
hostname
nvidia-smi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
source ~/venvs/tfg/bin/activate
cd ~/tfg
echo "commit: $(git rev-parse --short HEAD)"
git status --short

# 1) Ataque sin defensa y su verificación (5 semillas)
/usr/bin/time -v python -u -m scripts.atacar_gnn --config configs/ataque_full_sin_bucles.yaml
/usr/bin/time -v python -u -m scripts.verificar_ataque --config configs/ataque_full_sin_bucles.yaml --repeticiones 5

# 2) Defensa sin ataque: lo que cuesta con c = 0, 0,1, 0,5 y 1 (guarda las puntuaciones que usa el paso 3)
/usr/bin/time -v python -u -m scripts.defensa_filtro --config configs/defensa_filtro_sin_bucles.yaml

# 3) Ataque contra el modelo defendido y su verificación, para cada c
for c in 0.1 0.5 1; do
  /usr/bin/time -v python -u -m scripts.atacar_gnn --config configs/ataque_filtro_sin_bucles_c$c.yaml
  /usr/bin/time -v python -u -m scripts.verificar_ataque --config configs/ataque_filtro_sin_bucles_c$c.yaml --repeticiones 5
done
date
