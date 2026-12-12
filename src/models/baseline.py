import time

import numpy as np
import xgboost as xgb


def peso_clase(y_train):
    """Lícitas entre ilícitas: el peso que equilibra las dos clases."""
    return float(np.sum(y_train == 0) / np.sum(y_train == 1))


def col_to_index(nombres, columnas):
    return [nombres.index(c) for c in columnas]


def entrenar_xgboost(X_tr, y_tr, X_v, y_v, params, peso, semilla):
    modelo = xgb.XGBClassifier(**params, scale_pos_weight=peso, random_state=semilla)
    t0 = time.perf_counter()
    modelo.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], verbose=False)
    return modelo, time.perf_counter() - t0


def puntuacion(modelo, X):
    t0 = time.perf_counter()
    p = modelo.predict_proba(X)[:, 1]
    return p, time.perf_counter() - t0
