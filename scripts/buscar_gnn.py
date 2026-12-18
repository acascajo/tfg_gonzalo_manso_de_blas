"""Búsqueda de hiperparámetros de la GNN con Optuna (solo train y validación).

Uso:
    python -m scripts.buscar_gnn --config configs/gnn_full_sinpeso.yaml --pruebas 12
"""
import copy
import time
from functools import partial

import optuna
import torch

from src.data.amlworld import vistas
from src.models.gnn import cargadores, construir, entrenar
from src.optimizer import comun
from src.utils.seeds import get_device, set_seed

# Un salto de vecinos por capa: con 3 capas, el cargador tiene que muestrear 3 saltos
VECINOS = {2: [100, 100], 3: [100, 100, 10]}


def espacio(trial):
    lr = trial.suggest_float("lr", 1e-3, 1e-2, log=True)
    modelo = {
        "oculto": trial.suggest_categorical("oculto", [32, 64, 128]),
        "capas": trial.suggest_int("capas", 2, 3),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
    }
    return modelo, lr


def informar(trial, epoca, auc_pr, mejor):
    trial.report(mejor, epoca)
    if trial.should_prune():
        raise optuna.TrialPruned()


def objetivo(trial, cfg, data, vs, device, semilla):
    modelo_cfg, lr = espacio(trial)
    vecinos = VECINOS[modelo_cfg["capas"]]
    print(f"\nprueba {trial.number} | lr {lr:.4f} | {modelo_cfg} | vecinos {vecinos}")

    set_seed(semilla)
    loaders = cargadores(vs, {**cfg["cargador"], "num_vecinos": vecinos})
    modelo = construir(data, vs["train"], {**cfg["modelo"], **modelo_cfg}, device)
    inicio = time.perf_counter()
    r = entrenar(modelo, loaders, vs, data, cfg["inversas"],
                 {**cfg["entrenamiento"], "lr": lr}, device, partial(informar, trial))

    trial.set_user_attr("mejor_epoca", r["mejor_epoca"])
    trial.set_user_attr("minutos", round((time.perf_counter() - inicio) / 60, 1))
    return r["auc_pr_val_mejor"]


def yaml_final(cfg, params):
    final = copy.deepcopy(cfg)
    final["salida"] = "results/gnn/full_optuna_sin_bucles"
    final["entrenamiento"]["lr"] = params.pop("lr")
    final["modelo"].update(params)
    final["cargador"]["num_vecinos"] = VECINOS[params["capas"]]
    return final


def main():
    ap = comun.argumentos("Búsqueda de hiperparámetros de la GNN", "results/gnn/optuna", pruebas=12)
    ap.add_argument("--sin-poda", action="store_true")
    args = ap.parse_args()

    cfg = comun.leer_yaml(args.config)
    if cfg["entrenamiento"]["pos_weight"] != 1:
        ap.error("la búsqueda es sin peso: usa un YAML con pos_weight = 1")
    salida = comun.ROOT / args.salida

    device = get_device()
    data = torch.load(comun.ROOT / cfg["grafo"], weights_only=False)["data"]
    vs = vistas(data, inversas=cfg["inversas"], sin_bucles=cfg.get("sin_bucles", False))

    # Las curvas van en zigzag, así que la poda compara la mejor AUC-PR hasta cada época
    poda = None if args.sin_poda else optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=5)
    est = comun.estudio(salida, "gnn", args.semilla, n_azar=5, poda=poda)

    # Empezamos por la configuración actual
    actual = {"lr": cfg["entrenamiento"]["lr"], "oculto": cfg["modelo"]["oculto"],
              "capas": cfg["modelo"]["capas"], "dropout": cfg["modelo"]["dropout"]}
    comun.iniciales(est, [actual])

    comun.lanzar(est, partial(objetivo, cfg=cfg, data=data, vs=vs, device=device, semilla=args.semilla),
                 args.pruebas, args.horas)

    mejor = comun.guardar(est, salida, extra={"semilla": args.semilla})
    if mejor is None:
        return
    comun.escribir_yaml(salida / "gnn_full_optuna.yaml", yaml_final(cfg, dict(mejor.params)))
    if mejor.user_attrs["mejor_epoca"] == cfg["entrenamiento"]["epocas"]:
        print("Ojo: la mejor prueba llegó a la última época; sube 'epocas' antes de lanzar las 5 semillas.")


if __name__ == "__main__":
    main()
