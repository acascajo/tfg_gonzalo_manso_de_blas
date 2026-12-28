"""Oclusión: cuánto cambia el logit de una transacción al quitar partes de su vecindario."""
import numpy as np
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.loader import LinkNeighborLoader

from src.attack.greedy import niveles, puntuar_varios, subgrafo_de_lote

NOMBRES_SALTO = {2: "segundo_salto", 3: "tercer_salto"}


def que_quita(k, capas):
    saltos = "1 salto" if k == 2 else f"{k - 1} saltos"
    if k == capas:
        return (f"el salto {k}, el último: las aristas que llegan a cuentas a {saltos} de la transacción "
                f"(sin las del primer salto)")
    return (f"todo lo que está a {k} saltos o más (acumulado, hasta el salto {capas}): las aristas que llegan "
            f"a cuentas a {saltos} o más de la transacción (sin las del primer salto)")


def copia(lote, quedan):
    return Data(x=lote.x, edge_index=lote.edge_index[:, quedan], edge_attr=lote.edge_attr[quedan],
                edge_label_index=lote.edge_label_index)


@torch.no_grad()
def logits_varios(modelo, grafos, a_semilla, device, por_lote=32):
    zs = []
    for i in range(0, len(grafos), por_lote):
        b = Batch.from_data_list(grafos[i:i + por_lote]).to(device)
        a = a_semilla.to(device).repeat(b.num_graphs, 1)
        zs.append(modelo(b.x, b.edge_index, b.edge_attr, b.edge_label_index, a).cpu())
    return torch.cat(zs).numpy()


def ocluir_muestra(modelo, lote, a_semilla, id_tx, device, capas=2):
    """Importancia de cada parte = logit con todo - logit sin esa parte.

    Partes: cada transacción del primer salto; el historial de cada vecino (lo que le llega, salvo
    del origen o el destino); y, por cada salto k >= 2, todo lo que está a k saltos o más.
    """
    o, d = lote.edge_label_index[:, 0].tolist()
    src, dst = lote.edge_index
    assert (lote.edge_id == id_tx).any(), f"la transacción {id_tx} no está en el lote"
    toca = (src == o) | (dst == o) | (src == d) | (dst == d)
    no_toca = torch.logical_not(toca)

    txs = lote.edge_id[toca].unique()
    txs = txs[txs != id_tx]
    vecinos = torch.cat([src[toca], dst[toca]]).unique()
    vecinos = vecinos[(vecinos != o) & (vecinos != d)]
    nivel = niveles(lote.edge_index, lote.edge_label_index[:, 0], lote.x.size(0))

    grafos = [copia(lote, torch.ones_like(toca))]
    for t in txs:
        grafos.append(copia(lote, lote.edge_id != t))
    for v in vecinos:
        grafos.append(copia(lote, torch.logical_not((dst == v) & no_toca)))
    for k in range(2, capas + 1):
        grafos.append(copia(lote, torch.logical_not((nivel[dst] >= k - 1) & no_toca)))

    z = logits_varios(modelo, grafos, a_semilla, device)
    z0 = z[0]
    n, nv = len(txs), len(vecinos)
    imp_saltos = {}
    for i, k in enumerate(range(2, capas + 1)):
        imp_saltos[k] = z0 - z[1 + n + nv + i]
    return {"z0": z0,
            "txs": txs.numpy(),
            "vecinos": lote.n_id[vecinos].numpy(),
            "imp_tx": z0 - z[1:1 + n],
            "imp_historial": z0 - z[1 + n:1 + n + nv],
            "imp_saltos": imp_saltos}


def resumir(imp, umbral_ruido):
    """imp: [muestras, partes]. Es ruido si cambia de signo o la media es pequeña."""
    media, lo, hi = imp.mean(0), imp.min(0), imp.max(0)
    ruido = ((lo < 0) & (hi > 0)) | (np.abs(media) < umbral_ruido)
    return media, lo, hi, ruido


def sig(z):
    return 1 / (1 + np.exp(-z))


def ocluir(modelo, G, origen, destino, id_tx, a_semilla, num_vecinos, muestras, semilla_base,
           umbral_ruido, device):
    filas = (G.edge_id == id_tx).nonzero().view(-1)
    assert len(filas) > 0 and G.edge_index[:, filas[0]].tolist() == [origen, destino], \
        f"la transacción {id_tx} no es {origen} → {destino}"

    loader = LinkNeighborLoader(G, num_neighbors=num_vecinos,
                                edge_label_index=torch.tensor([[origen], [destino]]),
                                edge_label=torch.tensor([1]), batch_size=1)
    capas = len(num_vecinos)
    res, conjuntos = [], set()
    for r in range(muestras):
        torch.manual_seed(semilla_base + r)
        lote = next(iter(loader))
        m = ocluir_muestra(modelo, lote, a_semilla, id_tx, device, capas)
        p = puntuar_varios(modelo, [subgrafo_de_lote(lote)], a_semilla, device)[0]
        assert abs(sig(m["z0"]) - p) <= 1e-6, f"logit propio {sig(m['z0'])} y puntuar_varios {p} no cuadran"
        conjuntos.add(tuple(sorted(lote.edge_id.tolist())))
        res.append(m)

    for m in res[1:]:
        assert np.array_equal(m["txs"], res[0]["txs"]) and np.array_equal(m["vecinos"], res[0]["vecinos"]), \
            "el primer salto cambia entre muestras: ¿origen o destino con más vecinos que el límite?"

    z0 = np.array([m["z0"] for m in res])
    imp_tx = np.stack([m["imp_tx"] for m in res])
    cambio_p = (sig(z0)[:, None] - sig(z0[:, None] - imp_tx)).mean(0)

    transacciones = []
    media, lo, hi, ruido = resumir(imp_tx, umbral_ruido)
    for i, t in enumerate(res[0]["txs"]):
        transacciones.append({"tx_id": int(t), "importancia_media": float(media[i]),
                              "importancia_min": float(lo[i]), "importancia_max": float(hi[i]),
                              "cambio_p_medio": float(cambio_p[i]), "ruido": bool(ruido[i])})

    vecinos = []
    media, lo, hi, ruido = resumir(np.stack([m["imp_historial"] for m in res]), umbral_ruido)
    for i, v in enumerate(res[0]["vecinos"]):
        vecinos.append({"cuenta": int(v), "historial_media": float(media[i]),
                        "historial_min": float(lo[i]), "historial_max": float(hi[i]), "ruido": bool(ruido[i])})

    salida = {"logit_partida": z0.tolist(), "muestras_distintas": len(conjuntos)}
    grupos = {}
    for k in range(2, capas + 1):
        nombre = NOMBRES_SALTO.get(k, f"salto_{k}")
        v = np.array([m["imp_saltos"][k] for m in res])
        salida[nombre] = {"media": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
        grupos[nombre] = que_quita(k, capas)
    salida["que_quita_cada_salto"] = grupos
    salida["transacciones"] = transacciones
    salida["vecinos"] = vecinos
    return salida
