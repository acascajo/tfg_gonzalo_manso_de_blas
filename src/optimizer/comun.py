"""Código compartido por las búsquedas de hiperparámetros con Optuna (XGBoost y GNN).

Cada script (scripts/buscar_xgb.py, scripts/buscar_gnn.py) solo define:
    - espacio(trial): qué se busca y en qué rango
    - objetivo(trial): entrena con esos valores y devuelve la AUC-PR de validación
    - a_yaml(params): el YAML final para lanzar las 5 semillas con la mejor configuración
Lo demás (estudio guardado en disco, reanudar, resultados y figuras) está aquí.
"""
import argparse
import json
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                  # el clúster no tiene pantalla; Agg dibuja directamente a fichero
import matplotlib.pyplot as plt
import optuna
import yaml
from optuna.visualization import matplotlib as ov

COMPLETA = optuna.trial.TrialState.COMPLETE
PODADA = optuna.trial.TrialState.PRUNED

ROOT = Path(__file__).resolve().parents[2]                 # raíz del proyecto (src/optimizer/comun.py)


def argumentos(descripcion, salida, pruebas):
    """Argumentos comunes a las dos búsquedas; cada script añade los suyos."""
    ap = argparse.ArgumentParser(description=descripcion)
    ap.add_argument("--config", required=True, help="YAML de partida (el mismo que se usa para entrenar)")
    ap.add_argument("--pruebas", type=int, default=pruebas, help="pruebas en total (si se corta, sigue donde iba)")
    ap.add_argument("--semilla", type=int, default=0, help="semilla del modelo y del muestreador")
    ap.add_argument("--salida", default=salida)
    ap.add_argument("--horas", type=float, default=None,
                    help="tope de tiempo; no corta una prueba a medias, solo no empieza otra")
    return ap


def leer_yaml(ruta):
    with open(ROOT / ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def estudio(salida, nombre, semilla=0, n_azar=10, poda=None):
    """Crea el estudio, o lo recupera si ya existe en salida/optuna.db.

    El estudio se guarda en un fichero: si la máquina se apaga, al relanzar sigue donde iba.
    n_azar: pruebas al azar antes de que TPE empiece a proponer (las encoladas cuentan).
    poda: un pruner de Optuna, o None para no podar nunca.
    """
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    almacen = f"sqlite:///{(salida / 'optuna.db').as_posix()}"
    try:
        previas = len(optuna.load_study(study_name=nombre, storage=almacen).trials)
    except KeyError:
        previas = 0

    # Al reanudar, otra semilla para el muestreador: con la misma repetiría las pruebas ya hechas.
    muestreador = optuna.samplers.TPESampler(seed=semilla + previas, n_startup_trials=n_azar)
    return optuna.create_study(
        study_name=nombre, direction="maximize",
        sampler=muestreador, pruner=poda or optuna.pruners.NopPruner(),
        storage=almacen, load_if_exists=True)


def iniciales(est, configuraciones):
    """Encola las configuraciones de partida (las que ya se usaban), si no están ya en el estudio.

    Así la búsqueda no puede acabar peor que lo que ya había, y quedan en la misma tabla.
    """
    for cfg in configuraciones:
        est.enqueue_trial(cfg, skip_if_exists=True)


def lanzar(est, objetivo, n_pruebas, horas=None):
    """Lanza las pruebas que faltan hasta llegar a n_pruebas (terminadas o podadas)."""
    hechas = sum(t.state in (COMPLETA, PODADA) for t in est.trials)
    if hechas:
        print(f"Ya había {hechas} pruebas hechas; se sigue desde ahí.")
    faltan = max(n_pruebas - hechas, 0)
    if faltan == 0:
        print("La búsqueda ya estaba completa.")
        return
    est.optimize(objetivo, n_trials=faltan,
                 timeout=horas * 3600 if horas else None,     # solo se mira entre pruebas
                 gc_after_trial=True)


def guardar(est, salida, a_yaml, nombre_yaml, extra=None):
    """Deja todo en ficheros: historial, mejor prueba, YAML para el siguiente paso y figuras.

    a_yaml: función propia de cada script; recibe los mejores parámetros y devuelve el YAML final.
    extra: datos que se añaden a mejor.json (experimento, semilla...).
    Devuelve la mejor prueba (o None si ninguna ha terminado).
    """
    salida = Path(salida)
    completas = [t for t in est.trials if t.state == COMPLETA]
    if not completas:
        print("Ninguna prueba ha terminado: no hay nada que guardar.")
        return None
    mejor = est.best_trial

    # Historial completo (una fila por prueba), para la memoria
    est.trials_dataframe().to_csv(salida / "pruebas.csv", index=False)

    resumen = {"prueba": mejor.number, "auc_pr_val": mejor.value, "params": mejor.params,
               **mejor.user_attrs, "pruebas": len(est.trials), "completas": len(completas),
               "podadas": sum(t.state == PODADA for t in est.trials), **(extra or {})}
    with open(salida / "mejor.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    # YAML listo para el siguiente paso (5 semillas con la mejor configuración, test una sola vez)
    with open(salida / nombre_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(a_yaml(dict(mejor.params)), f, allow_unicode=True, sort_keys=False)

    print("\nLas 5 mejores pruebas (validación):")
    for t in sorted(completas, key=lambda t: t.value, reverse=True)[:5]:
        print(f"  prueba {t.number:3d} | AUC-PR val {t.value:.4f} | {t.params}")
    print(f"\nMejor: prueba {mejor.number}, AUC-PR val {mejor.value:.4f}")

    guardar_figuras(est, salida)          # al final: si falla una figura, lo demás ya está guardado
    return mejor


# Textos de Optuna en la leyenda -> en castellano, para la memoria
LEYENDA = {
    "Objective Value": "AUC-PR de la prueba",
    "Best Value": "Mejor hasta entonces",
    "COMPLETE": "Terminada",
    "PRUNED": "Podada",
    "RUNNING": "A medias",
    "FAIL": "Fallida",
    "WAITING": "En espera",
}


def guardar_figuras(est, salida):
    """Figuras de Optuna en PNG, con títulos y ejes en castellano."""
    figuras = {
        "historial": (ov.plot_optimization_history, "Historial de la búsqueda", "Prueba", "AUC-PR de validación"),
        "cortes": (ov.plot_slice, "AUC-PR de validación frente a cada hiperparámetro", None, "AUC-PR de validación"),
        "linea_tiempo": (ov.plot_timeline, "Línea de tiempo de la búsqueda", "Hora", "Prueba"),
    }
    if any(t.intermediate_values for t in est.trials):        # solo la GNN informa por época
        figuras["curvas"] = (ov.plot_intermediate_values, "AUC-PR de validación por época",
                             "Época", "Mejor AUC-PR de validación hasta esa época")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        for nombre, (dibujar, titulo, eje_x, eje_y) in figuras.items():
            try:
                ejes = dibujar(est)
                lista = list(ejes.flat) if hasattr(ejes, "flat") else [ejes]   # plot_slice: un eje por parámetro
                ax, fig = lista[0], lista[0].figure
                if len(lista) > 1:
                    fig.suptitle(titulo)
                else:
                    ax.set_title(titulo)
                if eje_x:
                    ax.set_xlabel(eje_x)
                ax.set_ylabel(eje_y)
                if leyenda := ax.get_legend():
                    for texto in leyenda.get_texts():
                        t = texto.get_text()
                        texto.set_text(LEYENDA.get(t, re.sub(r"^Trial(\d+)$", r"Prueba \1", t)))
                fig.savefig(salida / f"{nombre}.png", dpi=200, bbox_inches="tight")
                plt.close(fig)
            except Exception as e:
                print(f"Figura '{nombre}': no se pudo dibujar ({e})")
