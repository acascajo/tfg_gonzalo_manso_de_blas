"""Oclusión de casos del ataque: qué partes del vecindario sostienen la sospecha."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.amlworld import vistas
from src.eval.metrics import umbral_optimo_f1
from src.explain.oclusion import ocluir, sig
from src.models.gnn import GINEAristas, attr_semillas

ROOT = Path(__file__).resolve().parents[1]
PERIODOS = ("train", "val", "test")


def elegir(lista, k, rng):
    idx = rng.choice(len(lista), min(k, len(lista)), replace=False)
    return [lista[i] for i in sorted(idx)]


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def peso(t):
    return -abs(t["importancia_media"])


def imprimir(c, res):
    imp = [t for t in res["transacciones"] if not t["ruido"]]
    linea = (f"caso {c['id_tx']} | {'escondido' if c['exito'] else 'no escondido'} | "
             f"logit {np.mean(res['logit_partida']):.2f} | transacciones {len(res['transacciones'])}, "
             f"no ruido {len(imp)} | segundo salto {res['segundo_salto']['media']:+.2f} | ")
    if "tercer_salto" in res:
        linea += f"tercer salto {res['tercer_salto']['media']:+.2f} | "
    print(linea + f"muestras distintas {res['muestras_distintas']}")
    for t in sorted(imp, key=peso)[:3]:
        print(f"    {t['origen']} → {t['destino']}  {t['importe_usd']:>12,.0f} $  {t['periodo']:5s}  "
              f"{t['importancia_media']:+.2f} [{t['importancia_min']:+.2f}, {t['importancia_max']:+.2f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--caso", type=int, nargs="?", const=-1,
                    help="solo un caso: el id_tx dado, o sin valor el primero de los elegidos")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / cfg["gnn"], encoding="utf-8") as f:
        cfg_gnn = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_vecinos = cfg_gnn["cargador"]["num_vecinos"]

    obj = torch.load(ROOT / cfg_gnn["grafo"], weights_only=False)
    data, meta = obj["data"], obj["meta"]
    vs = vistas(data, inversas=True, sin_bucles=cfg_gnn.get("sin_bucles", False))
    G = vs["test"]["data"]
    usd = np.expm1(data.edge_attr[:, 0].numpy().astype(np.float64) * meta["std_e"][0] + meta["mu_e"][0])
    grado = torch.bincount(G.edge_index[1], minlength=data.num_nodes).numpy()   # con las copias al revés

    s = cfg["semilla"]
    modelo = GINEAristas(data.x.size(1), data.edge_attr.size(1) + 1, **cfg_gnn["modelo"]).to(device)
    modelo.load_state_dict(torch.load(ROOT / cfg_gnn["salida"] / f"gnn_s{s}.pt", map_location=device))
    modelo.eval()
    npz = np.load(ROOT / cfg_gnn["salida"] / f"gnn_s{s}.npz")
    umbral = umbral_optimo_f1(vs["val"]["edge_label"].numpy(), npz["p_val"])

    # Casos detectados con origen y destino dentro del límite de vecinos: así el primer salto entra entero
    with open(ROOT / cfg["casos"], encoding="utf-8") as f:
        casos = json.load(f)
    validos = []
    for c in casos:
        if c["detectada_en_subgrafo_fijo"] and grado[c["origen"]] <= num_vecinos[0] \
                and grado[c["destino"]] <= num_vecinos[0]:
            validos.append(c)
    escondidos = [c for c in validos if c["exito"]]
    no_escondidos = [c for c in validos if not c["exito"]]
    rng = np.random.default_rng(cfg["semilla_seleccion"])
    elegidos = elegir(escondidos, cfg["por_tipo"], rng) + elegir(no_escondidos, cfg["por_tipo"], rng)
    if args.caso == -1:
        elegidos = elegidos[:1]
    elif args.caso is not None:
        elegidos = [c for c in validos if c["id_tx"] == args.caso]
        assert elegidos, f"el caso {args.caso} no está entre los válidos"
    print(f"Válidos {sum(c['detectada_en_subgrafo_fijo'] for c in casos)} de {len(casos)} | "
          f"con grado <= {num_vecinos[0]}: {len(escondidos)} escondidos y {len(no_escondidos)} no | "
          f"elegidos {len(elegidos)} | umbral {umbral:.3f}\n")

    config = {"semilla_modelo": s, "semilla_seleccion": cfg["semilla_seleccion"],
              "semilla_muestras": cfg["semilla_muestras"], "muestras": cfg["muestras"],
              "umbral_ruido": cfg["umbral_ruido"], "num_vecinos": num_vecinos, "umbral": umbral,
              "elegibles": {"escondidos": len(escondidos), "no_escondidos": len(no_escondidos)},
              "casos": cfg["casos"], "commit": commit()}
    salida = ROOT / cfg["salida"]
    salida.mkdir(parents=True, exist_ok=True)

    for c in elegidos:
        id_tx = c["id_tx"]
        a = attr_semillas(data, torch.tensor([id_tx]), True)
        res = ocluir(modelo, G, c["origen"], c["destino"], id_tx, a, num_vecinos, cfg["muestras"],
                     cfg["semilla_muestras"], cfg["umbral_ruido"], device)
        for t in res["transacciones"]:
            i = t["tx_id"]
            t.update({"origen": int(data.edge_index[0, i]), "destino": int(data.edge_index[1, i]),
                      "importe_usd": float(usd[i]), "periodo": PERIODOS[int(data.edge_split[i])],
                      "etiqueta": int(data.edge_label[i])})

        p = float(np.mean(sig(np.array(res["logit_partida"]))))
        if abs(p - c["puntuacion_inicial"]) > 0.05:
            print(f"  aviso: caso {id_tx} da p = {p:.3f} y en el ataque {c['puntuacion_inicial']:.3f}")
        if res["muestras_distintas"] == 1:
            print(f"  aviso: caso {id_tx} con las {cfg['muestras']} muestras iguales")

        caso = {"id_tx": id_tx, "origen": c["origen"], "destino": c["destino"], "importe_usd": c["importe_usd"],
                "periodo": PERIODOS[int(data.edge_split[id_tx])], "etiqueta": int(data.edge_label[id_tx]),
                "escondido_por_ataque": c["exito"], "puntuacion_ataque": c["puntuacion_inicial"],
                "pasos_ataque": c["pasos"], "config": config}
        caso.update(res)
        with open(salida / f"caso_{id_tx}.json", "w", encoding="utf-8") as f:
            json.dump(caso, f, indent=2, ensure_ascii=False)
        imprimir(c, res)


if __name__ == "__main__":
    main()
