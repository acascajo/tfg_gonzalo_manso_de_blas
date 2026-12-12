"""GNN para clasificar transacciones con GINEConv.

Cada cuenta resume lo que pasa a su alrededor (una capa por salto) y la cabeza decide
sobre cada transacción mirando [origen, destino, transacción].

"""
import time

import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.loader import LinkNeighborLoader
from torch_geometric.nn import GINEConv


class GINEAristas(nn.Module):
    def __init__(self, n_x, n_e, oculto=64, capas=2, dropout=0.01, final_dropout=0.1):
        super().__init__()
        self.dropout = dropout
        self.emb_x = nn.Linear(n_x, oculto)
        self.emb_e = nn.Linear(n_e, oculto)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(capas):
            mlp = nn.Sequential(nn.Linear(oculto, oculto), nn.ReLU(), nn.Linear(oculto, oculto))
            self.convs.append(GINEConv(mlp, edge_dim=oculto))
            self.norms.append(nn.BatchNorm1d(oculto))

        self.cabeza = nn.Sequential(
            nn.Linear(3 * oculto, oculto), nn.ReLU(), nn.Dropout(final_dropout),
            nn.Linear(oculto, oculto // 2), nn.ReLU(), nn.Dropout(final_dropout),
            nn.Linear(oculto // 2, 1),
        )

    def forward(self, x, edge_index, edge_attr, semillas, attr_semillas):
        h = self.emb_x(x)
        e = self.emb_e(edge_attr)

        for conv, norm in zip(self.convs, self.norms):
            nuevo = F.relu(norm(conv(h, edge_index, e)))
            h = (h + nuevo) / 2
            h = F.dropout(h, p=self.dropout, training=self.training)

        z = torch.cat([h[semillas[0]], h[semillas[1]], self.emb_e(attr_semillas)], dim=1)
        return self.cabeza(z).squeeze(-1)


def cargador(vista, num_vecinos, batch_size, shuffle):
    return LinkNeighborLoader(
        vista["data"],
        num_neighbors=num_vecinos,
        edge_label_index=vista["edge_label_index"],
        edge_label=vista["edge_label"],
        batch_size=batch_size,
        shuffle=shuffle,
    )


def cargadores(vs, c):
    """Cargadores de train, val y test con la sección `cargador` del YAML."""
    return {nombre: cargador(vs[nombre], c["num_vecinos"],
                             c["lote_train"] if nombre == "train" else c["lote_eval"],
                             shuffle=(nombre == "train"))
            for nombre in ("train", "val", "test")}


def construir(data, vista, m, device):
    """GINEAristas con la sección `modelo` del YAML."""
    return GINEAristas(data.x.size(1), vista["data"].edge_attr.size(1), **m).to(device)


def attr_semillas(data, ids, inversas):
    """Atributos de las transacciones que se puntúan, sacados del grafo completo por su id.

    Así se puntúan aunque el muestreo no coja su arista. Con inversas se añade sentido = 0.
    """
    a = data.edge_attr[ids]
    if inversas:
        a = torch.cat([a, torch.zeros(a.size(0), 1, dtype=a.dtype)], dim=1)
    return a


def logits_lote(modelo, batch, vista, data, inversas, device):
    ids = vista["edge_label_id"][batch.input_id]
    a = attr_semillas(data, ids, inversas).to(device)
    batch = batch.to(device)
    logits = modelo(batch.x, batch.edge_index, batch.edge_attr, batch.edge_label_index, a)
    return logits, batch.edge_label.float(), ids


def entrenar_epoca(modelo, loader, vista, data, inversas, optimizador, perdida, device):
    """Una pasada por train. Devuelve (pérdida media, segundos)."""
    modelo.train()
    total, n = 0.0, 0
    t0 = time.perf_counter()
    for batch in loader:
        optimizador.zero_grad()
        logits, y, _ = logits_lote(modelo, batch, vista, data, inversas, device)
        loss = perdida(logits, y)
        loss.backward()
        optimizador.step()
        total += loss.item() * y.numel()
        n += y.numel()
    return total / n, time.perf_counter() - t0


@torch.no_grad()
def puntuar(modelo, loader, vista, data, inversas, device):
    """Probabilidad de cada transacción, en el orden de vista['edge_label_id']. Devuelve (p, segundos)."""
    modelo.eval()
    p = torch.full((vista["edge_label_id"].numel(),), float("nan"))
    t0 = time.perf_counter()
    for batch in loader:
        logits, _, _ = logits_lote(modelo, batch, vista, data, inversas, device)
        p[batch.input_id] = torch.sigmoid(logits).cpu()
    assert not torch.isnan(p).any(), "hay transacciones sin puntuar"
    return p.numpy(), time.perf_counter() - t0


def entrenar(modelo, loaders, vs, data, inversas, t, device, tras_epoca=None):
    """Entrena con parada temprana según la AUC-PR de validación.

    t: sección `entrenamiento` del YAML. tras_epoca(epoca, auc_pr, mejor) se llama al final de
    cada época (la usa Optuna para la poda). Devuelve la mejor AUC-PR, su época, sus pesos y el historial.
    """
    perdida = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(t["pos_weight"]), device=device))
    optimizador = torch.optim.Adam(modelo.parameters(), lr=t["lr"])
    y_va = vs["val"]["edge_label"].numpy()

    print(f"  parámetros {sum(p.numel() for p in modelo.parameters()):,} | "
          f"capas {len(modelo.convs)} | vecinos {loaders['train'].link_sampler.num_neighbors}", flush=True)

    historial, mejor, mejor_epoca, mejores_pesos, sin_mejora = [], -1.0, 0, None, 0
    for epoca in range(1, t["epocas"] + 1):
        loss, t_tr = entrenar_epoca(modelo, loaders["train"], vs["train"], data, inversas,
                                    optimizador, perdida, device)
        p_va, t_va = puntuar(modelo, loaders["val"], vs["val"], data, inversas, device)
        auc_pr = float(average_precision_score(y_va, p_va))
        historial.append({"epoca": epoca, "perdida": loss, "auc_pr_val": auc_pr,
                          "t_train": t_tr, "t_val": t_va})

        marca = ""
        if auc_pr > mejor:
            mejor, mejor_epoca, sin_mejora = auc_pr, epoca, 0
            mejores_pesos = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
            marca = "  <- mejor"
        else:
            sin_mejora += 1
        print(f"  época {epoca:2d} | pérdida {loss:.4f} | AUC-PR val {auc_pr:.4f} "
              f"(×{auc_pr / y_va.mean():.1f}) | {t_tr:.0f} s + {t_va:.0f} s{marca}", flush=True)

        if tras_epoca is not None:
            tras_epoca(epoca, auc_pr, mejor)
        if sin_mejora >= t["paciencia"]:
            print(f"  parada temprana: {t['paciencia']} épocas seguidas sin mejorar")
            break

    return {"auc_pr_val_mejor": mejor, "mejor_epoca": mejor_epoca,
            "pesos": mejores_pesos, "historial": historial}
