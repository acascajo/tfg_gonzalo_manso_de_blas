"""Búsqueda de hiperparámetros de la GNN con Optuna (solo train y validación).

Uso:
    python -m scripts.buscar_gnn --config configs/gnn_full_sinpeso.yaml --pruebas 12

En --salida deja optuna.db (para reanudar), pruebas.csv, mejor.json, las figuras
y gnn_full_optuna.yaml, listo para lanzar las 5 semillas con entrenar_gnn.

Se busca: lr, tamaño oculto, capas y dropout. Lo demás (pos_weight = 1, vecinos
[100, 100], cabeza, final_dropout, Adam, lotes, épocas y paciencia) sale del YAML
tal cual, para que las pruebas sean comparables con el modelo y el ataque actuales.
"""
import copy
import time

import optuna
import torch

from src.data.amlworld import vistas
from src.models.gnn import cargadores, construir, entrenar
from src.optimizer import comun
from src.utils.seeds import get_device, set_seed


def espacio(trial):
    """Qué se busca y en qué rango (devuelve las secciones `modelo` y `entrenamiento` que cambian)."""
    # Escala logarítmica: importa el orden de magnitud (0,001→0,002 es duplicar, igual que 0,005→0,01)
    lr = trial.suggest_float("lr", 1e-3, 1e-2, log=True)
    modelo = {
        "oculto":  trial.suggest_categorical("oculto", [32, 64, 128]),   # potencias de 2: 60 vs 64 no cambia nada
        "capas":   trial.suggest_int("capas", 2, 3),                     # 1 no es GNN de verdad; 4+ sobre-suaviza
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
    }
    return modelo, {"lr": lr}


def main():
    ap = comun.argumentos("Búsqueda de hiperparámetros de la GNN", "results/gnn/optuna", pruebas=12)
    ap.add_argument("--sin-poda", action="store_true",
                    help="no cortar pruebas que van claramente peor que la mediana")
    args = ap.parse_args()

    cfg = comun.leer_yaml(args.config)
    salida = comun.ROOT / args.salida
    t_fijo = cfg["entrenamiento"]
    if float(t_fijo["pos_weight"]) != 1.0:
        ap.error(f"pos_weight = {t_fijo['pos_weight']}: la búsqueda es sin peso (usa configs/gnn_full_sinpeso.yaml)")
    if cfg["cargador"]["num_vecinos"] != [100, 100]:
        print(f"Aviso: num_vecinos = {cfg['cargador']['num_vecinos']}; el ataque usa [100, 100] y no serán comparables.")

    device = get_device()
    data = torch.load(comun.ROOT / cfg["grafo"], weights_only=False)["data"]
    vs = vistas(data, inversas=cfg["inversas"])
    loaders = cargadores(vs, cfg["cargador"])                    # no dependen de lo que se busca: una vez
    print(f"train {vs['train']['edge_label'].numel()} ({int(vs['train']['edge_label'].sum())} ilícitas) "
          f"| val {vs['val']['edge_label'].numel()} | test no se usa | {device}")

    # Poda: tras 4 pruebas completas, a partir de la época 5, se corta la prueba cuya mejor AUC-PR
    # hasta esa época queda por debajo de la mediana de las anteriores. Se compara la mejor hasta
    # entonces (no la de esa época) porque las curvas de validación van en zigzag.
    poda = None if args.sin_poda else optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=5)
    est = comun.estudio(salida, "gnn", args.semilla, n_azar=5, poda=poda)   # con ~12 pruebas, TPE antes

    # La primera prueba es la configuración actual: la búsqueda no puede acabar peor que ella.
    comun.iniciales(est, [{"lr": t_fijo["lr"], "oculto": cfg["modelo"]["oculto"],
                           "capas": cfg["modelo"]["capas"], "dropout": cfg["modelo"]["dropout"]}])

    def objetivo(trial):
        m, t = espacio(trial)
        print(f"\n--- prueba {trial.number} | lr {t['lr']:.4f} | oculto {m['oculto']} "
              f"| capas {m['capas']} | dropout {m['dropout']:.3f} ---", flush=True)

        def informar(epoca, auc_pr, mejor):
            trial.report(mejor, epoca)
            if trial.should_prune():
                print(f"  podada en la época {epoca}: va por debajo de la mediana")
                raise optuna.TrialPruned()

        set_seed(args.semilla)                                   # mismo inicio en todas: solo cambian los hiperparámetros
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        modelo = construir(data, vs["train"], {**cfg["modelo"], **m}, device)
        t0 = time.perf_counter()
        try:
            r = entrenar(modelo, loaders, vs, data, cfg["inversas"], {**t_fijo, **t}, device, informar)
        finally:
            trial.set_user_attr("minutos", round((time.perf_counter() - t0) / 60, 1))
            del modelo
            if device.type == "cuda":
                torch.cuda.empty_cache()

        trial.set_user_attr("mejor_epoca", r["mejor_epoca"])
        trial.set_user_attr("epocas", len(r["historial"]))
        if device.type == "cuda":
            trial.set_user_attr("vram_max_mb", round(torch.cuda.max_memory_allocated() / 2**20))
        print(f"prueba {trial.number:3d} | AUC-PR val {r['auc_pr_val_mejor']:.4f} "
              f"| mejor época {r['mejor_epoca']} de {len(r['historial'])}")
        return r["auc_pr_val_mejor"]

    comun.lanzar(est, objetivo, args.pruebas, args.horas)

    # YAML listo para entrenar_gnn: la mejor configuración, con las 5 semillas, en test (una sola vez).
    def a_yaml(params):
        final = copy.deepcopy(cfg)
        final["salida"] = "results/gnn/full_optuna"
        final["entrenamiento"]["lr"] = params.pop("lr")
        final["modelo"].update(params)
        return final

    mejor = comun.guardar(est, salida, a_yaml, "gnn_full_optuna.yaml",
                          extra={"semilla": args.semilla, "config": args.config})
    if mejor is None:
        return
    if mejor.user_attrs.get("mejor_epoca") == t_fijo["epocas"]:
        print(f"Aviso: la mejor prueba llegó a la última época ({t_fijo['epocas']}): le faltaba tiempo. "
              f"Sube `epocas` en el YAML final antes de lanzar las 5 semillas.")
    print(f"Copia {args.salida}/gnn_full_optuna.yaml a configs/ y lánzalo con entrenar_gnn.")


if __name__ == "__main__":
    main()
