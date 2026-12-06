"""Búsqueda de hiperparámetros de XGBoost con Optuna (solo train y validación).

Uso:
    python -m scripts.buscar_xgb --config configs/baseline_full.yaml --pruebas 50

En --salida deja optuna.db (para reanudar), pruebas.csv, mejor.json, las figuras
y baseline_full_optuna.yaml, listo para lanzar las 5 semillas con baseline_xgb.
"""
import torch
from sklearn.metrics import average_precision_score

from src.models.baseline import col_to_index, entrenar_xgboost, peso_clase, puntuacion
from src.models.tabular import cargar_features
from src.optimizer import comun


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
    ap = comun.argumentos("Búsqueda de hiperparámetros de XGBoost", "results/baseline/optuna", pruebas=50)
    ap.add_argument("--experimento", default="e2_importe_cuentas")
    args = ap.parse_args()

    cfg = comun.leer_yaml(args.config)
    salida = comun.ROOT / args.salida

    grafo = torch.load(comun.ROOT / cfg["grafo"], weights_only=False)
    X, y, split, nombres = cargar_features(grafo["data"], grafo["meta"]["features_arista"])
    columnas = cfg["experimentos"][args.experimento]
    X = X[:, col_to_index(nombres, columnas)]                     # [aristas, columnas del experimento]
    tr, va = split == 0, split == 1
    peso_max = peso_clase(y[tr])
    print(f"{args.experimento}: {len(columnas)} columnas | train {int(tr.sum())} | val {int(va.sum())} "
          f"| peso entre 1 y {peso_max:.1f} | test no se usa")

    est = comun.estudio(salida, args.experimento, args.semilla)   # XGBoost no informa por época: sin poda

    # Las dos primeras pruebas son las configuraciones de siempre: sin peso y con el de equilibrar.
    base = {k: cfg["xgb"][k] for k in ("max_depth", "learning_rate", "subsample", "colsample_bytree", "reg_lambda")}
    base["min_child_weight"] = 1.0                                # el valor por defecto de XGBoost
    comun.iniciales(est, [{**base, "peso": 1.0}, {**base, "peso": peso_max}])

    def objetivo(trial):
        params, peso = espacio(trial, peso_max)
        modelo, segundos = entrenar_xgboost(X[tr], y[tr], X[va], y[va], {**cfg["xgb"], **params}, peso, args.semilla)
        p_va, _ = puntuacion(modelo, X[va])                       # [aristas de val]
        auc_pr = float(average_precision_score(y[va], p_va))
        trial.set_user_attr("arboles", int(modelo.best_iteration))
        trial.set_user_attr("segundos", round(segundos, 1))
        print(f"prueba {trial.number:3d} | AUC-PR val {auc_pr:.4f} | prof {params['max_depth']:2d} "
              f"| lr {params['learning_rate']:.3f} | peso {peso:7.1f} | árboles {modelo.best_iteration:4d} "
              f"| {segundos:.0f} s")
        return auc_pr

    comun.lanzar(est, objetivo, args.pruebas, args.horas)

    # YAML listo para baseline_xgb: la mejor configuración, con las 5 semillas, en test (una sola vez).
    def a_yaml(params):
        peso = params.pop("peso")
        return {"grafo": cfg["grafo"], "salida": "results/baseline/full_optuna", "semillas": cfg["semillas"],
                "peso": peso, "experimentos": {args.experimento: columnas}, "xgb": {**cfg["xgb"], **params}}

    if comun.guardar(est, salida, a_yaml, "baseline_full_optuna.yaml",
                     extra={"experimento": args.experimento, "semilla": args.semilla}):
        print(f"Copia {args.salida}/baseline_full_optuna.yaml a configs/ y lánzalo con baseline_xgb.")


if __name__ == "__main__":
    main()
