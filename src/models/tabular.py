import torch

PERFIL = ["n_env", "vol_env", "n_rec", "vol_rec"]


def cargar_features(data, nombre_arista):
    """Tabla para XGBoost: atributos de la transacción y perfiles de origen y destino."""
    origen, destino = data.edge_index
    X = torch.cat([data.edge_attr, data.x[origen], data.x[destino]], dim=1)
    nombres = nombre_arista + ["origen_" + p for p in PERFIL] + ["destino_" + p for p in PERFIL]
    return X.numpy(), data.edge_label.numpy(), data.edge_split.numpy(), nombres
