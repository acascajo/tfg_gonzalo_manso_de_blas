"""Construcción del grafo de transacciones de AMLworld HI-Small.

Nodo = cuenta, arista = transacción. La tarea es clasificar aristas.

Orden: cargar → truncar → ventana → split → agregaciones → escalado.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

FEATURES_DISPONIBLES = ('importe', 'hora', 'formato')
FORMATOS = ('ACH', 'Bitcoin', 'Cash', 'Cheque', 'Credit Card', 'Reinvestment', 'Wire')


def cargar(ruta_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(ruta_csv)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%Y/%m/%d %H:%M')
    df['Cambio_Div'] = df['Payment Currency'] != df['Receiving Currency']
    df = df.sort_values('Timestamp', kind='stable').reset_index(drop=True)
    assert df['Timestamp'].is_monotonic_increasing
    return df


def tabla_tipos_cambio(df: pd.DataFrame) -> dict[str, float]:
    """Precio en dólares de cada divisa, sacado de las transacciones con cambio a dólar."""
    cols = ['Amount Received', 'Amount Paid']
    sumas = df[df['Cambio_Div']].groupby(['Payment Currency', 'Receiving Currency'])[cols].sum()
    tipos = sumas['Amount Received'] / sumas['Amount Paid']

    a_usd = {origen: r for (origen, destino), r in tipos.items() if destino == 'US Dollar'}
    a_usd['US Dollar'] = 1.0

    faltan = set(df['Payment Currency'].unique()) - set(a_usd)
    assert not faltan, f"divisas sin tipo directo a dólar: {faltan}"
    assert all(np.isfinite(r) and r > 0 for r in a_usd.values())
    return a_usd


def normalizar_importes(df: pd.DataFrame, a_usd: dict) -> pd.DataFrame:
    df = df.copy()
    df['amount_usd'] = df['Amount Paid'] * df['Payment Currency'].map(a_usd)
    assert df['amount_usd'].notna().all()
    assert (df['amount_usd'] > 0).all()
    return df


def truncar(df: pd.DataFrame, dia: int = 10) -> pd.DataFrame:
    """Se queda con los primeros `dia` días."""
    corte = df['Timestamp'].min().normalize() + pd.Timedelta(days=dia)
    n_antes = len(df)
    df = df[df['Timestamp'] < corte].reset_index(drop=True)
    print(f"Truncado: {n_antes} → {len(df)} transacciones ({df['Is Laundering'].sum()} ilícitas)")
    assert len(df) > 0
    return df


def ventana_desarrollo(df: pd.DataFrame, inicio: int | None = None, fin: int | None = None) -> pd.DataFrame:
    """Recorta a los días [inicio, fin], ambos incluidos (el primero es el 1). Sin ninguno, no recorta."""
    if inicio is None and fin is None:
        return df
    if inicio is None or fin is None:
        raise ValueError("hay que indicar inicio y fin de la ventana, o ninguno de los dos")
    assert 1 <= inicio <= fin

    dia = (df['Timestamp'].dt.normalize() - df['Timestamp'].min().normalize()).dt.days + 1
    n_antes = len(df)
    df = df[(dia >= inicio) & (dia <= fin)].reset_index(drop=True)
    print(f"Ventana días {inicio}-{fin}: {n_antes} → {len(df)} transacciones "
          f"({df['Is Laundering'].sum()} ilícitas)")
    assert len(df) > 0
    return df


def corte_limpio(ts: pd.Series, pos):
    """Mueve el corte hasta el siguiente cambio de hora, para no partir transacciones simultáneas."""
    t = ts.iloc[pos]
    while pos < len(ts) and ts.iloc[pos] == t:
        pos += 1
    return pos


def split_temporal(df: pd.DataFrame, props: tuple[float, float, float] = (0.6, 0.2, 0.2)) -> np.ndarray:
    """0 = train, 1 = val, 2 = test, por orden temporal."""
    assert abs(sum(props) - 1.0) < 1e-9
    n = len(df)
    c1 = corte_limpio(df['Timestamp'], int(n * props[0]))
    c2 = corte_limpio(df['Timestamp'], int(n * (props[0] + props[1])))
    assert 0 < c1 < c2 < n

    split = np.zeros(n, dtype=int)
    split[c1:c2] = 1
    split[c2:] = 2
    return split


def mapear_cuentas(df: pd.DataFrame) -> dict[str, int]:
    unicas = pd.unique(pd.concat([df['Account'], df['Account.1']], ignore_index=True))
    return {cuenta: i for i, cuenta in enumerate(unicas)}


def construir_edge_index(df: pd.DataFrame, mapeo: dict) -> np.ndarray:
    origen = df['Account'].map(mapeo)
    destino = df['Account.1'].map(mapeo)
    # Antes de pasar a entero: un NaN se convertiría en un número negativo sin avisar
    assert origen.notna().all() and destino.notna().all()
    return np.vstack([origen.to_numpy(), destino.to_numpy()]).astype(np.int64)


def features_arista(df: pd.DataFrame, features: tuple[str, ...] = ('importe',)) -> tuple[np.ndarray, list[str]]:
    assert features and set(features) <= set(FEATURES_DISPONIBLES), f"features no válidas: {features}"
    columnas, nombres = [], []

    if 'importe' in features:
        columnas.append(np.log1p(df['amount_usd'].to_numpy())[:, None])
        nombres.append('log_importe_usd')

    if 'hora' in features:
        ang = 2 * np.pi * df['Timestamp'].dt.hour.to_numpy() / 24      # cíclica: las 23 h quedan junto a las 0 h
        columnas.append(np.column_stack([np.sin(ang), np.cos(ang)]))
        nombres += ['hora_sin', 'hora_cos']

    if 'formato' in features:
        fmt = df['Payment Format']
        assert set(fmt.unique()) <= set(FORMATOS), "formatos de pago no previstos"
        columnas.append(np.column_stack([(fmt == f).to_numpy() for f in FORMATOS]))
        nombres += [f'formato_{f}' for f in FORMATOS]

    edge_attr = np.hstack(columnas).astype(np.float32)
    assert np.isfinite(edge_attr).all()
    return edge_attr, nombres


def features_nodo(df: pd.DataFrame, split: np.ndarray, mapeo: dict) -> np.ndarray:
    """Perfil de cada cuenta (envíos y cobros: número y volumen), calculado SOLO con train."""
    df_train = df[split == 0]
    salidas = df_train.groupby('Account')['amount_usd'].agg(['count', 'sum'])
    entradas = df_train.groupby('Account.1')['amount_usd'].agg(['count', 'sum'])

    x = np.zeros((len(mapeo), 4), dtype=np.float32)
    pos_out = salidas.index.map(mapeo)
    x[pos_out, 0] = salidas['count'].to_numpy()
    x[pos_out, 1] = np.log1p(salidas['sum'].to_numpy())
    pos_in = entradas.index.map(mapeo)
    x[pos_in, 2] = entradas['count'].to_numpy()
    x[pos_in, 3] = np.log1p(entradas['sum'].to_numpy())

    assert x[:, 0].sum() == len(df_train) and x[:, 2].sum() == len(df_train)
    return x


def escalar(x: np.ndarray, edge_attr: np.ndarray, edge_index: np.ndarray, split: np.ndarray):
    """log1p a los conteos y estandarización con medias y desviaciones de train.

    Devuelve también mu y std: hacen falta para escalar las transacciones que añade el atacante.
    """
    x = x.astype(np.float64)
    edge_attr = edge_attr.astype(np.float64)
    x[:, 0] = np.log1p(x[:, 0])
    x[:, 2] = np.log1p(x[:, 2])

    train = split == 0
    mu_e = edge_attr[train].mean(axis=0)
    std_e = edge_attr[train].std(axis=0)
    std_e[std_e == 0] = 1.0
    edge_attr = (edge_attr - mu_e) / std_e

    nodos_train = np.unique(edge_index[:, train])
    mu_x = x[nodos_train].mean(axis=0)
    std_x = x[nodos_train].std(axis=0)
    std_x[std_x == 0] = 1.0
    x = (x - mu_x) / std_x

    return x, edge_attr, mu_x, std_x, mu_e, std_e


def build_graph(ruta_csv: Path, truncar_dia: int = 10, ventana_inicio: int | None = None,
                ventana_fin: int | None = None, props: tuple = (0.6, 0.2, 0.2),
                features: tuple[str, ...] = ('importe',)) -> tuple[Data, dict]:
    """Construye el grafo y sus metadatos (mapeo, tipos de cambio, mu/std y cortes)."""
    df = cargar(ruta_csv)
    df = truncar(df, dia=truncar_dia)
    df = ventana_desarrollo(df, ventana_inicio, ventana_fin).reset_index(drop=True)

    a_usd = tabla_tipos_cambio(df)
    df = normalizar_importes(df, a_usd)
    mapeo = mapear_cuentas(df)
    split = split_temporal(df, props)

    edge_index = construir_edge_index(df, mapeo)
    edge_attr, nombres_e = features_arista(df, features)
    x = features_nodo(df, split, mapeo)
    y = df['Is Laundering'].to_numpy()
    x, edge_attr, mu_x, std_x, mu_e, std_e = escalar(x, edge_attr, edge_index, split)

    data = Data(x=torch.tensor(x, dtype=torch.float),
                edge_index=torch.tensor(edge_index, dtype=torch.long),
                edge_attr=torch.tensor(edge_attr, dtype=torch.float))
    # edge_label y no y: PyG trata `y` como etiqueta de nodo y la recortaría mal en los subgrafos
    data.edge_label = torch.tensor(y, dtype=torch.long)
    data.edge_split = torch.tensor(split, dtype=torch.long)
    # Entre dos cuentas puede haber muchas transacciones: el id dice cuál es cada una
    data.edge_id = torch.arange(data.edge_index.size(1), dtype=torch.long)

    assert data.edge_index.max() < data.x.size(0)
    assert data.edge_index.size(1) == data.edge_label.size(0) == data.edge_attr.size(0)
    assert not torch.isnan(data.x).any() and not torch.isnan(data.edge_attr).any()
    for nombre, v in (('train', 0), ('val', 1), ('test', 2)):
        assert y[split == v].sum() > 0, f"{nombre} no tiene ninguna ilícita"

    meta = {
        'mapeo': mapeo,
        'a_usd': a_usd,
        'features_arista': nombres_e,
        'mu_x': mu_x, 'std_x': std_x,
        'mu_e': mu_e, 'std_e': std_e,
        'corte_val': df['Timestamp'][split == 1].min(),
        'corte_test': df['Timestamp'][split == 2].min(),
        'truncar_dia': truncar_dia,
        'ventana_inicio': ventana_inicio,
        'ventana_fin': ventana_fin,
        'props': props,
    }
    return data, meta


def vistas(data: Data, inversas: bool = False, sin_bucles: bool = False) -> dict:
    """Las tres vistas: qué aristas se ven (para pasar mensajes) y cuáles se predicen.

        train → ve train,             predice train
        val   → ve train + val,       predice val
        test  → ve todo,              predice test

    Con inversas=True, el grafo de mensajes lleva además una copia al revés de cada arista.
    Con sin_bucles=True, el grafo de mensajes no lleva las transacciones de una cuenta a sí misma.
    """
    s = data.edge_split
    ve = {'train': s == 0, 'val': s <= 1, 'test': s <= 2}
    predice = {'train': s == 0, 'val': s == 1, 'test': s == 2}

    out = {}
    for nombre in ('train', 'val', 'test'):
        no_se_ve = torch.logical_not(ve[nombre])
        assert not (predice[nombre] & no_se_ve).any()      # todo lo que se predice se ve

        mensajes = ve[nombre]
        if sin_bucles:
            mensajes = mensajes & (data.edge_index[0] != data.edge_index[1])
        grafo = data.edge_subgraph(mensajes)
        del grafo.edge_label, grafo.edge_split          # las etiquetas no entran en el grafo de mensajes
        if inversas:
            grafo = con_inversas(grafo)

        out[nombre] = {
            'data': grafo.contiguous(),
            'edge_label_index': data.edge_index[:, predice[nombre]].contiguous(),
            'edge_label': data.edge_label[predice[nombre]],
            'edge_label_id': data.edge_id[predice[nombre]],
        }

    assert sum(v['edge_label'].numel() for v in out.values()) == data.edge_label.numel()
    return out


def con_inversas(grafo: Data) -> Data:
    """Añade una copia al revés de cada arista y una columna de sentido (0 original, 1 copia).

    Así cada cuenta recibe también mensajes de las cuentas a las que paga.
    """
    E = grafo.edge_index.size(1)
    sentido = torch.cat([torch.zeros(E, 1), torch.ones(E, 1)]).to(grafo.edge_attr.dtype)

    grafo.edge_index = torch.cat([grafo.edge_index, grafo.edge_index.flip(0)], dim=1)
    grafo.edge_attr = torch.cat([grafo.edge_attr.repeat(2, 1), sentido], dim=1)
    grafo.edge_id = grafo.edge_id.repeat(2)

    for clave, valor in grafo:
        if clave != 'edge_index' and grafo.is_edge_attr(clave):
            assert valor.size(0) == 2 * E, f"{clave} no se ha duplicado"
    return grafo
