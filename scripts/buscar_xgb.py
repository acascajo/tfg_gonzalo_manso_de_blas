import argparse
import json
from pathlib import Path
 
import optuna
import torch
import yaml
from sklearn.metrics import average_precision_score
 
from src.models.baseline import col_to_index, entrenar_xgboost, peso_clase, puntuacion
from src.models.tabular import cargar_features
 
ROOT = Path(__file__).resolve().parents[1]
 
 
def espacio(trial, peso_max):
    """Qué se busca y en qué rango. Lo demás (árboles, parada temprana, hist, hilos) sale del YAML."""
    params = {
        "max_depth":        trial.suggest_int("max_depth", 3, 10),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 100, log=True),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda":       trial.suggest_float("reg_lambda", 0.1, 10, log=True),
    }
    # Peso de la clase ilícita: de 1 (sin peso) al de equilibrar las clases (≈1.325 en el completo).
    # En escala logarítmica para que 1–10 se explore tanto como 100–1.000.
    peso = trial.suggest_float("peso", 1.0, peso_max, log=True)
    return params, peso
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML del baseline (grafo, xgb, experimentos)")
    ap.add_argument("--experimento", default="e2_importe_cuentas")
    ap.add_argument("--pruebas", type=int, default=50, help="pruebas en total (si se corta, sigue donde iba)")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--salida", default="results/baseline/optuna")
    args = ap.parse_args()
 
    with open(ROOT / args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    salida = ROOT / args.salida
    salida.mkdir(parents=True, exist_ok=True)
 
    grafo = torch.load(ROOT / cfg["grafo"], weights_only=False)
    X, y, split, nombres = cargar_features(grafo["data"], grafo["meta"]["features_arista"])
    columnas = cfg["experimentos"][args.experimento]
    X = X[:, col_to_index(nombres, columnas)]                     # [aristas, columnas del experimento]
    tr, va = split == 0, split == 1
    peso_max = peso_clase(y[tr])
    print(f"{args.experimento}: {len(columnas)} columnas | train {int(tr.sum())} | val {int(va.sum())} "
          f"| peso entre 1 y {peso_max:.1f} | test no se usa")
 
    # El estudio se guarda en un fichero: si el portátil se apaga, al relanzar sigue donde iba.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    almacen = f"sqlite:///{(salida / 'optuna.db').as_posix()}"
    try:
        previas = len(optuna.load_study(study_name=args.experimento, storage=almacen).trials)
    except KeyError:
        previas = 0
    # Al reanudar, otra semilla para el muestreador: con la misma repetiría las pruebas ya hechas.
    estudio = optuna.create_study(
        study_name=args.experimento, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.semilla + previas),
        storage=almacen, load_if_exists=True)
 
    if len(estudio.trials) == 0:
        # Las dos primeras pruebas son las configuraciones de siempre: sin peso y con el de equilibrar.
        # Así la búsqueda no puede acabar peor que lo que ya había, y las dos quedan en la tabla.
        base = {k: cfg["xgb"][k] for k in ("max_depth", "learning_rate", "subsample", "colsample_bytree", "reg_lambda")}
        base["min_child_weight"] = 1.0                            # el valor por defecto de XGBoost
        estudio.enqueue_trial({**base, "peso": 1.0})
        estudio.enqueue_trial({**base, "peso": peso_max})
 
    def objetivo(trial):
        params, peso = espacio(trial, peso_max)
        modelo, segundos = entrenar_xgboost(X[tr], y[tr], X[va], y[va], {**cfg["xgb"], **params}, peso, args.semilla)
        p_va, _ = puntuacion(modelo, X[va])                       # [aristas de val]
        auc_pr = average_precision_score(y[va], p_va)
        trial.set_user_attr("arboles", int(modelo.best_iteration))
        trial.set_user_attr("segundos", round(segundos, 1))
        print(f"prueba {trial.number:3d} | AUC-PR val {auc_pr:.4f} | prof {params['max_depth']:2d} "
              f"| lr {params['learning_rate']:.3f} | peso {peso:7.1f} | árboles {modelo.best_iteration:4d} "
              f"| {segundos:.0f} s")
        return auc_pr
 
    hechas = sum(t.state == optuna.trial.TrialState.COMPLETE for t in estudio.trials)
    if hechas:
        print(f"Ya había {hechas} pruebas hechas; se sigue desde ahí.")
    estudio.optimize(objetivo, n_trials=max(args.pruebas - hechas, 0))
 
    # --- Resultado ---
    mejor = estudio.best_trial
    estudio.trials_dataframe().to_csv(salida / "pruebas.csv", index=False)   # historial, para la memoria
    with open(salida / "mejor.json", "w", encoding="utf-8") as f:
        json.dump({"experimento": args.experimento, "prueba": mejor.number, "auc_pr_val": mejor.value,
                   "params": mejor.params, **mejor.user_attrs,
                   "pruebas": len(estudio.trials), "semilla": args.semilla}, f, indent=2, ensure_ascii=False)
 
    # YAML listo para baseline_xgb: la mejor configuración, con las 5 semillas, en test (una sola vez).
    params = dict(mejor.params)
    peso = params.pop("peso")
    final = {"grafo": cfg["grafo"], "salida": "results/baseline/full_optuna", "semillas": cfg["semillas"],
             "peso": peso, "experimentos": {args.experimento: columnas}, "xgb": {**cfg["xgb"], **params}}
    with open(salida / "baseline_full_optuna.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(final, f, allow_unicode=True, sort_keys=False)
 
    print("\nLas 5 mejores pruebas (validación):")
    top = sorted((t for t in estudio.trials if t.value is not None), key=lambda t: t.value, reverse=True)[:5]
    for t in top:
        print(f"  prueba {t.number:3d} | AUC-PR val {t.value:.4f} | {t.params}")
    print(f"\nMejor: prueba {mejor.number}, AUC-PR val {mejor.value:.4f}")
    print(f"Copia {args.salida}/baseline_full_optuna.yaml a configs/ y lánzalo con baseline_xgb.")
 
 
if __name__ == "__main__":
    main()