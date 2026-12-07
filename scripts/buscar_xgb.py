"""Búsqueda de hiperparámetros de XGBoost con Optuna (solo train y validación).

Uso:
    python -m scripts.buscar_xgb --config configs/baseline_full.yaml --pruebas 50
"""
from functools import partial

import torch
from sklearn.metrics import average_precision_score

from src.models.baseline import col_to_index, entrenar_xgboost, peso_clase, puntuacion
from src.models.tabular import cargar_features
from src.optimizer import comun


def espacio(trial, peso_max):
    params = {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 100, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10, log=True),
    }
    peso = trial.suggest_float("peso", 1.0, peso_max, log=True)
    return params, peso


def objetivo(trial, X_tr, y_tr, X_va, y_va, cfg, peso_max, semilla):
    params, peso = espacio(trial, peso_max)
    modelo, segundos = entrenar_xgboost(X_tr, y_tr, X_va, y_va, {**cfg["xgb"], **params}, peso, semilla)
    p_va, _ = puntuacion(modelo, X_va)
    auc_pr = float(average_precision_score(y_va, p_va))

    trial.set_user_attr("arboles", int(modelo.best_iteration))
    trial.set_user_attr("segundos", round(segundos, 1))
    print(f"prueba {trial.number} | AUC-PR val {auc_pr:.4f} | peso {peso:.1f} | {segundos:.0f} s")
    return auc_pr


def yaml_final(cfg, params, experimento, columnas):
    peso = params.pop("peso")
    return {"grafo": cfg["grafo"], "salida": "results/baseline/full_optuna", "semillas": cfg["semillas"],
            "peso": peso, "experimentos": {experimento: columnas}, "xgb": {**cfg["xgb"], **params}}


def main():
    ap = comun.argumentos("Búsqueda de hiperparámetros de XGBoost", "results/baseline/optuna", pruebas=50)
    ap.add_argument("--experimento", default="e2_importe_cuentas")
    args = ap.parse_args()

    cfg = comun.leer_yaml(args.config)
    salida = comun.ROOT / args.salida

    grafo = torch.load(comun.ROOT / cfg["grafo"], weights_only=False)
    X, y, split, nombres = cargar_features(grafo["data"], grafo["meta"]["features_arista"])
    columnas = cfg["experimentos"][args.experimento]
    X = X[:, col_to_index(nombres, columnas)]
    tr, va = split == 0, split == 1
    peso_max = peso_clase(y[tr])

    est = comun.estudio(salida, args.experimento, args.semilla)

    # Empezamos por las configuraciones de siempre: sin peso y con el peso que equilibra las clases
    base = {k: cfg["xgb"][k] for k in ("max_depth", "learning_rate", "subsample", "colsample_bytree", "reg_lambda")}
    base["min_child_weight"] = 1.0
    comun.iniciales(est, [{**base, "peso": 1.0}, {**base, "peso": peso_max}])

    comun.lanzar(est, partial(objetivo, X_tr=X[tr], y_tr=y[tr], X_va=X[va], y_va=y[va],
                              cfg=cfg, peso_max=peso_max, semilla=args.semilla),
                 args.pruebas, args.horas)

    mejor = comun.guardar(est, salida, extra={"experimento": args.experimento, "semilla": args.semilla})
    if mejor is not None:
        comun.escribir_yaml(salida / "baseline_full_optuna.yaml",
                            yaml_final(cfg, dict(mejor.params), args.experimento, columnas))


if __name__ == "__main__":
    main()
