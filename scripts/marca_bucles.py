"""Análisis de la "marca": transacciones de test cuyo origen o destino tiene un bucle posterior a train, y cómo las detecta cada modelo."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_curve

from src.eval.metrics import recall_a_fpr, umbral_optimo_f1

ROOT = Path(__file__).resolve().parents[1]
SEMILLAS = [0, 1, 2, 3, 4]
VARIANTES = ["base", "anteriores", "conversiones"]
UMBRALES = ["tau", "fpr1"]

DEFINICIONES = {
    "bucle": "transacción de una cuenta a sí misma (origen == destino en el grafo)",
    "marca_base": "el origen o el destino de la transacción tiene al menos un bucle en validación o test "
                  "(posterior a train), en cualquier momento, también después de la transacción",
    "marca_anteriores": "como la base, pero solo cuentan los bucles anteriores a la transacción (edge_id menor; "
                        "el edge_id sigue el orden temporal y, dentro del mismo minuto, el orden del CSV)",
    "marca_conversiones": "como la base, pero solo cuentan los bucles de conversión (moneda pagada distinta de "
                          "la recibida, tipo 2 en data/processed/bucles_tipo.pt)",
    "mitades": "transacciones de test que no son bucles, separadas en con marca y sin marca; las transacciones "
               "de test que son bucles se excluyen de las dos mitades",
    "umbral_tau": "el umbral que maximiza el F1 en validación, guardado al entrenar (campo 'umbral' del json de "
                  "cada semilla); hay alerta si la puntuación es >= tau",
    "umbral_fpr1": "el umbral con el que da alerta el 1 % de las lícitas de test (todas, también las que son "
                   "bucles), el mismo que usa recall_a_fpr; hay alerta si la puntuación es >= ese umbral",
    "recall": "ilícitas de la mitad con alerta / ilícitas de la mitad",
    "parte_detectado_con_marca": "ilícitas detectadas con marca / (ilícitas detectadas con marca + sin marca), "
                                 "con recuentos y solo entre transacciones que no son bucles",
    "falsas_alarmas": "lícitas de la mitad con alerta (recuento)",
    "media_desviacion": "[media, desviación muestral (n - 1)] entre las semillas",
}


def marcas(data, tipo):
    """Para cada arista: si tiene marca según la definición base, solo con bucles anteriores y solo con conversiones."""
    o = data.edge_index[0].numpy()
    d = data.edge_index[1].numpy()
    s = data.edge_split.numpy()
    E = len(s)
    N = data.num_nodes
    eid = np.arange(E)

    posterior = (tipo > 0) & (s >= 1)
    con_bucle = np.zeros(N, dtype=bool)
    con_bucle[o[posterior]] = True
    base = con_bucle[o] | con_bucle[d]

    primero = np.full(N, E)                      # edge_id del primer bucle posterior a train de cada cuenta
    np.minimum.at(primero, o[posterior], eid[posterior])
    anteriores = (primero[o] < eid) | (primero[d] < eid)

    conversion = (tipo == 2) & (s >= 1)
    con_conversion = np.zeros(N, dtype=bool)
    con_conversion[o[conversion]] = True
    conversiones = con_conversion[o] | con_conversion[d]

    return {"base": base, "anteriores": anteriores, "conversiones": conversiones}


def umbral_fpr1(y, p):
    """Umbral con el que da alerta el 1 % de las lícitas (el punto que usa recall_a_fpr)."""
    fpr, tpr, umbrales = roc_curve(y, p)
    i = np.flatnonzero(fpr <= 0.01)[-1]
    return float(umbrales[i])


def mitades(y, p, marca, umbral):
    """Recall y falsas alarmas en cada mitad, y qué parte de lo detectado tiene marca (con recuentos)."""
    alerta = p >= umbral
    res = {}
    for nombre, m in [("con_marca", marca), ("sin_marca", np.logical_not(marca))]:
        ilicitas = m & (y == 1)
        detectadas = int((alerta & ilicitas).sum())
        res[nombre] = {"ilicitas": int(ilicitas.sum()), "detectadas": detectadas,
                       "recall": detectadas / int(ilicitas.sum()) if ilicitas.sum() > 0 else None,
                       "falsas_alarmas": int((alerta & m & (y == 0)).sum())}
    total = res["con_marca"]["detectadas"] + res["sin_marca"]["detectadas"]
    res["detectadas_total"] = total
    res["parte_detectado_con_marca"] = res["con_marca"]["detectadas"] / total if total > 0 else None
    return res


def puntuaciones_gnn(carpeta, s, data):
    """Puntuaciones de validación y test de una semilla de la GNN, en el orden de las aristas de cada partición."""
    z = np.load(carpeta / f"gnn_s{s}.npz")
    with open(carpeta / f"gnn_s{s}.json", encoding="utf-8") as f:
        j = json.load(f)
    E = data.edge_index.size(1)
    p_val = np.full(E, np.nan)
    p_val[z["ids_val"]] = z["p_val"]
    p_test = np.full(E, np.nan)
    p_test[z["ids_test"]] = z["p_test"]
    split = data.edge_split.numpy()
    return p_val[split == 1], p_test[split == 2], j["umbral"], j["auc_pr"]


def puntuaciones_xgb(carpeta, s):
    """Puntuaciones de XGBoost (e2, sin peso): ya vienen en el orden de las aristas de cada partición."""
    z = np.load(carpeta / f"e2_importe_cuentas_semilla{s}.npz")
    with open(carpeta / f"e2_importe_cuentas_semilla{s}.json", encoding="utf-8") as f:
        j = json.load(f)
    return z["p_val"], z["p_test"], j["umbral"], j["auc_pr"]


def media_desviacion(valores):
    v = np.array(valores, dtype=float)
    if len(v) < 2:
        return [float(v.mean()), None]
    return [float(v.mean()), float(v.std(ddof=1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grafo", default="data/processed/amlworld_full.pt")
    ap.add_argument("--tipos", default="data/processed/bucles_tipo.pt")
    ap.add_argument("--salida", default="results/gnn/full_t10_marca/resumen.json")
    args = ap.parse_args()

    data = torch.load(ROOT / args.grafo, weights_only=False)["data"]
    tipo = torch.load(ROOT / args.tipos, weights_only=False)["tipo"].numpy()
    bucle = (data.edge_index[0] == data.edge_index[1]).numpy()
    if len(tipo) != len(bucle) or not np.array_equal(tipo > 0, bucle):
        raise ValueError("las etiquetas de los bucles no son de este grafo")

    split = data.edge_split.numpy()
    y_all = data.edge_label.numpy()
    y_val = y_all[split == 1]
    y_te = y_all[split == 2]
    no_bucle = np.logical_not(bucle[split == 2])
    m = marcas(data, tipo)
    marca_te = {}
    for v in VARIANTES:
        marca_te[v] = m[v][split == 2]

    res = {"definiciones": DEFINICIONES,
           "excluidas_por_ser_bucles": {"transacciones": int((bucle[split == 2]).sum()),
                                        "ilicitas": int((bucle[split == 2] & (y_te == 1)).sum())},
           "transacciones_test": {}, "modelos": {}}

    # 1) Recuentos de test con y sin marca (sin los bucles)
    for v in VARIANTES:
        fila = {}
        for nombre, mm in [("con_marca", marca_te[v] & no_bucle), ("sin_marca", np.logical_not(marca_te[v]) & no_bucle)]:
            licitas = int((mm & (y_te == 0)).sum())
            ilicitas = int((mm & (y_te == 1)).sum())
            fila[nombre] = {"licitas": licitas, "ilicitas": ilicitas,
                            "pct_de_las_licitas": 100 * licitas / int((no_bucle & (y_te == 0)).sum()),
                            "pct_de_las_ilicitas": 100 * ilicitas / int((no_bucle & (y_te == 1)).sum())}
        res["transacciones_test"][v] = fila

    # 2) y 3) Cada modelo, cada semilla, cada variante y cada umbral
    modelos = [("GNN t10", "gnn", ROOT / "results/gnn/full_t10"),
               ("XGBoost (e2, sin peso)", "xgb", ROOT / "results/baseline/full_sinpeso"),
               ("GNN sin bucles (ajustada)", "gnn", ROOT / "results/gnn/full_optuna_sin_bucles")]
    for nombre_modelo, clase, carpeta in modelos:
        if not carpeta.exists():
            print(f"{nombre_modelo}: no está {carpeta.relative_to(ROOT)}, se omite")
            continue
        por_semilla = {}
        for s in SEMILLAS:
            if clase == "gnn":
                p_val, p, tau, auc_oficial = puntuaciones_gnn(carpeta, s, data)
            else:
                p_val, p, tau, auc_oficial = puntuaciones_xgb(carpeta, s)
            # Comprobaciones: son las puntuaciones
            if abs(average_precision_score(y_te, p) - auc_oficial) > 1e-6:
                raise ValueError(f"{nombre_modelo} s{s}: la AUC-PR no coincide con la oficial")
            if abs(umbral_optimo_f1(y_val, p_val) - tau) > 1e-9:
                raise ValueError(f"{nombre_modelo} s{s}: el umbral no coincide con el de validación")
            t1 = umbral_fpr1(y_te, p)
            if abs(float(((p >= t1) & (y_te == 1)).sum() / (y_te == 1).sum()) - recall_a_fpr(y_te, p)) > 1e-12:
                raise ValueError(f"{nombre_modelo} s{s}: el umbral al 1 % no da el recall de recall_a_fpr")

            fila = {"umbral_tau": tau, "umbral_fpr1": t1}
            for v in VARIANTES:
                fila[v] = {"tau": mitades(y_te[no_bucle], p[no_bucle], marca_te[v][no_bucle], tau),
                           "fpr1": mitades(y_te[no_bucle], p[no_bucle], marca_te[v][no_bucle], t1)}
            por_semilla[f"s{s}"] = fila

        resumen = {}
        for v in VARIANTES:
            resumen[v] = {}
            for u in UMBRALES:
                filas = [por_semilla[f"s{s}"][v][u] for s in SEMILLAS]
                resumen[v][u] = {
                    "recall_con_marca": media_desviacion([f["con_marca"]["recall"] for f in filas]),
                    "recall_sin_marca": media_desviacion([f["sin_marca"]["recall"] for f in filas]),
                    "detectadas_con_marca": media_desviacion([f["con_marca"]["detectadas"] for f in filas]),
                    "detectadas_sin_marca": media_desviacion([f["sin_marca"]["detectadas"] for f in filas]),
                    "falsas_alarmas_con_marca": media_desviacion([f["con_marca"]["falsas_alarmas"] for f in filas]),
                    "falsas_alarmas_sin_marca": media_desviacion([f["sin_marca"]["falsas_alarmas"] for f in filas]),
                    "parte_detectado_con_marca": media_desviacion([f["parte_detectado_con_marca"] for f in filas]),
                }
        res["modelos"][nombre_modelo] = {"carpeta": str(carpeta.relative_to(ROOT)), "resumen": resumen,
                                         "semillas": por_semilla}

    salida = ROOT / args.salida
    salida.parent.mkdir(parents=True, exist_ok=True)
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    # Resumen legible
    print(f"Excluidas por ser bucles: {res['excluidas_por_ser_bucles']}")
    for v in VARIANTES:
        t = res["transacciones_test"][v]
        print(f"\n[{v}] test con marca: {t['con_marca']['ilicitas']} ilícitas ({t['con_marca']['pct_de_las_ilicitas']:.1f} %), "
              f"{t['con_marca']['licitas']} lícitas ({t['con_marca']['pct_de_las_licitas']:.1f} %)")
        for nombre_modelo in res["modelos"]:
            for u in UMBRALES:
                r = res["modelos"][nombre_modelo]["resumen"][v][u]
                print(f"  {nombre_modelo:26s} {u:4s} recall con marca {r['recall_con_marca'][0]:.3f} ± {r['recall_con_marca'][1]:.3f} | "
                      f"sin marca {r['recall_sin_marca'][0]:.3f} ± {r['recall_sin_marca'][1]:.3f} | "
                      f"detectado con marca {100 * r['parte_detectado_con_marca'][0]:.1f} % ± {100 * r['parte_detectado_con_marca'][1]:.1f}")
    print(f"\nGuardado en {args.salida}")


if __name__ == "__main__":
    main()
