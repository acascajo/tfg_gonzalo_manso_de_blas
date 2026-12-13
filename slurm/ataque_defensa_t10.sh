#!/bin/bash
# Ataque y defensa con el modelo final (candidata B). Se lanza desde ~/tfg:
#   sbatch slurm/ataque_defensa_t10.sh
#SBATCH --job-name=ataque_defensa_t10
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

/usr/bin/time -v python -m scripts.atacar_gnn --config configs/ataque_full_t10.yaml
/usr/bin/time -v python -m scripts.verificar_ataque --config configs/ataque_full_t10.yaml --repeticiones 5

/usr/bin/time -v python -m scripts.defensa_filtro --config configs/defensa_filtro_t10.yaml

for c in 0.1 0.5 1; do
  /usr/bin/time -v python -m scripts.atacar_gnn --config configs/ataque_filtro_t10_c$c.yaml
  /usr/bin/time -v python -m scripts.verificar_ataque --config configs/ataque_filtro_t10_c$c.yaml --repeticiones 5
done
date
