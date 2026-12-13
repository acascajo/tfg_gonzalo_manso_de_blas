"""Defensa 1: al puntuar, ignorar las relaciones nuevas y pequeñas.

"""
import numpy as np
import pandas as pd
import torch


class Filtro:
    def __init__(self, data, meta, c):
        ei = data.edge_index.numpy()
        tr = data.edge_split.numpy() == 0
        mu, sd = float(meta["mu_e"][0]), float(meta["std_e"][0])
        self.usd = np.expm1(data.edge_attr[:, 0].numpy().astype(np.float64) * sd + mu)
        self.n, self.c = data.num_nodes, c

        # Cada par (origen, destino) de train como un solo número, ordenados para buscar rápido
        self.pares = np.unique(ei[0, tr].astype(np.int64) * self.n + ei[1, tr])
        self.ref_global = float(np.median(self.usd[tr]))
        med = pd.Series(self.usd[tr]).groupby(ei[0, tr]).median()
        self.ref = np.full(self.n, self.ref_global)
        self.ref[med.index.to_numpy()] = med.to_numpy()

        pequena = self.usd < c * self.ref[ei[0]]
        self.marcas = torch.from_numpy(~tr & self._nueva(ei[0], ei[1]) & pequena)

    def _nueva(self, u, v):
        k = np.asarray(u, np.int64) * self.n + np.asarray(v, np.int64)
        i = np.clip(np.searchsorted(self.pares, k), 0, len(self.pares) - 1)
        return self.pares[i] != k

    def ignora_pago(self, de, a, usd):
        nueva = True if (de < 0 or a < 0) else bool(self._nueva([de], [a])[0])
        ref = self.ref_global if de < 0 else self.ref[de]
        return nueva and usd < self.c * ref

    def filtrar(self, vista):
        g = vista["data"]
        quedan = ~self.marcas[g.edge_id]
        return {**vista, "data": g.edge_subgraph(quedan).contiguous()}

    def resumen(self, data, vista):
        """Cuántas transacciones de val y test de la vista se ignoran, y cuántas son blanqueo."""
        ids = vista["data"].edge_id.unique()
        ids = ids[data.edge_split[ids] >= 1]
        m = self.marcas[ids]
        y = data.edge_label[ids]
        return {"transacciones": int(len(ids)), "ignoradas": int(m.sum()),
                "ignoradas_blanqueo": int((m & (y == 1)).sum()), "blanqueo": int((y == 1).sum())}
