# TFG: detección de blanqueo de capitales con GNN y robustez frente a ataques

Trabajo de Fin de Grado del Grado en Ingeniería Informática, Universidad Carlos III de Madrid, curso 2026/27.

Autor: Gonzalo Manso de Blas  
Tutor: Alberto Cascajo García

## Idea

Se entrena un detector de blanqueo sobre un grafo de transacciones (cuentas como nodos, transacciones como aristas) y se compara con XGBoost. Después se mide cuánto aguanta frente a un atacante con presupuesto económico: abrir cuentas mula, mover dinero y añadir transacciones le cuesta dinero. Por último se prueba una defensa, se explican las decisiones de los modelos y se mide el rendimiento en un portátil y en un clúster.

## Dataset

AMLworld HI-Small (IBM Research), descargable de Kaggle:
https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml

No está en el repositorio por tamaño (cerca de medio giga). Hay que dejar el CSV en `data/raw/`. Licencia CDLA-Sharing-1.0.

Tiene 5.078.345 transacciones y 5.177 de blanqueo (una de cada 981), así que la exactitud no sirve como métrica: se usa la AUC-PR.

## Estructura

```
configs/    parámetros de los experimentos
data/       datos (no versionados)
notebooks/  análisis exploratorio
src/        código (grafo, modelos, métricas, ataque, defensa, explicabilidad)
scripts/    entrenamiento y experimentos
slurm/      scripts para el clúster
results/    resultados y tablas
test/       pruebas
```

## Montaje

```
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

PyTorch está fijado a la 2.6.0 con CUDA 12.4: con versiones más nuevas daba `OSError: [WinError 1114]` en Windows. Si se instala torchvision aparte, vuelve a subir la versión de torch.

## Uso

```
python -m scripts.build_graph --config configs/data_full.yaml
python -m pytest test/ -q
```

Los experimentos están en `scripts/` y se configuran con los YAML de `configs/`. En el clúster se lanzan con Slurm (`slurm/`).

## Reproducibilidad

Las semillas se fijan en `src/utils/seeds.py`. La GNN no es determinista en GPU, así que los resultados se dan con 5 semillas (media ± desviación).
