"""Partes comunes de las búsquedas de hiperparámetros con Optuna (XGBoost y GNN)."""
import argparse
import json
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
import yaml
from optuna.visualization import matplotlib as ov

COMPLETA = optuna.trial.TrialState.COMPLETE
PODADA = optuna.trial.TrialState.PRUNED
ROOT = Path(__file__).resolve().parents[2]

LEYENDA = {
    "Objective Value": "AUC-PR de la prueba",
    "Best Value": "Mejor hasta entonces",
    "COMPLETE": "Terminada",
    "PRUNED": "Podada",
    "RUNNING": "A medias",
    "FAIL": "Fallida",
    "WAITING": "En espera",
}


def argumentos(descripcion, salida, pruebas):
    ap = argparse.ArgumentParser(description=descripcion)
    ap.add_argument("--config", required=True)
    ap.add_argument("--pruebas", type=int, default=pruebas, help="pruebas en total; si se corta, sigue donde iba")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--salida", default=salida)
    ap.add_argument("--horas", type=float, default=None, help="pasado este tiempo no empieza más pruebas")
    return ap


def leer_yaml(ruta):
    with open(ROOT / ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def escribir_yaml(ruta, contenido):
    with open(ruta, "w", encoding="utf-8") as f:
        yaml.safe_dump(contenido, f, allow_unicode=True, sort_keys=False)


def estudio(salida, nombre, semilla=0, n_azar=10, poda=None):
    """Crea el estudio en salida/optuna.db, o lo recupera si ya existe."""
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    almacen = f"sqlite:///{(salida / 'optuna.db').as_posix()}"
    try:
        previas = len(optuna.load_study(study_name=nombre, storage=almacen).trials)
    except KeyError:
        previas = 0

    muestreador = optuna.samplers.TPESampler(seed=semilla + previas, n_startup_trials=n_azar)
    return optuna.create_study(study_name=nombre, direction="maximize", sampler=muestreador,
                               pruner=poda or optuna.pruners.NopPruner(),
                               storage=almacen, load_if_exists=True)


def iniciales(est, configuraciones):
    """Encola las configuraciones de partida, si no están ya en el estudio."""
    for cfg in configuraciones:
        est.enqueue_trial(cfg, skip_if_exists=True)


def lanzar(est, objetivo, n_pruebas, horas=None):
    hechas = sum(t.state in (COMPLETA, PODADA) for t in est.trials)
    if hechas:
        print(f"Ya había {hechas} pruebas hechas; se sigue desde ahí.")
    faltan = n_pruebas - hechas
    if faltan <= 0:
        print("La búsqueda ya estaba completa.")
        return
    est.optimize(objetivo, n_trials=faltan, timeout=horas * 3600 if horas else None, gc_after_trial=True)


def guardar(est, salida, extra=None):
    """Guarda pruebas.csv, mejor.json y las figuras. Devuelve la mejor prueba, o None."""
    salida = Path(salida)
    completas = [t for t in est.trials if t.state == COMPLETA]
    if not completas:
        print("Ninguna prueba ha terminado: no hay nada que guardar.")
        return None
    mejor = est.best_trial

    est.trials_dataframe().to_csv(salida / "pruebas.csv", index=False)
    resumen = {"prueba": mejor.number, "auc_pr_val": mejor.value, "params": mejor.params,
               **mejor.user_attrs, "pruebas": len(est.trials), "completas": len(completas),
               "podadas": sum(t.state == PODADA for t in est.trials), **(extra or {})}
    with open(salida / "mejor.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    print("\nLas 5 mejores pruebas (validación):")
    for t in sorted(completas, key=lambda t: t.value, reverse=True)[:5]:
        print(f"  prueba {t.number:3d} | AUC-PR val {t.value:.4f} | {t.params}")
    print(f"\nMejor: prueba {mejor.number}, AUC-PR val {mejor.value:.4f}")

    guardar_figuras(est, salida)
    return mejor


def guardar_figuras(est, salida):
    figuras = {
        "historial": (ov.plot_optimization_history, "Historial de la búsqueda", "Prueba", "AUC-PR de validación"),
        "cortes": (ov.plot_slice, "AUC-PR de validación frente a cada hiperparámetro", None, "AUC-PR de validación"),
        "linea_tiempo": (ov.plot_timeline, "Línea de tiempo de la búsqueda", "Hora", "Prueba"),
    }
    if any(t.intermediate_values for t in est.trials):
        figuras["curvas"] = (ov.plot_intermediate_values, "AUC-PR de validación por época",
                             "Época", "Mejor AUC-PR de validación hasta esa época")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        for nombre, (dibujar, titulo, eje_x, eje_y) in figuras.items():
            try:
                ejes = dibujar(est)
                lista = list(ejes.flat) if hasattr(ejes, "flat") else [ejes]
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
