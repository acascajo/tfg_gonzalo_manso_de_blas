"""Cuenta los reenvíos de los patrones de AMLworld que cambian de moneda y si la cuenta intermedia hace antes un bucle de conversión."""
import argparse
import json
from pathlib import Path

import pandas as pd

COLUMNAS = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Received", "Receiving Currency",
            "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]


def leer_patrones(ruta):
    """Una fila por transacción del fichero de patrones, con el número de intento al que pertenece."""
    filas = []
    intento = -1
    with open(ruta, encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if linea.startswith("BEGIN"):
                intento += 1
            elif linea != "" and not linea.startswith("END"):
                filas.append(linea.split(",") + [intento])
    pat = pd.DataFrame(filas, columns=COLUMNAS + ["intento"])
    pat["t"] = pd.to_datetime(pat["Timestamp"], format="%Y/%m/%d %H:%M")
    pat["origen"] = pat["From Bank"] + "|" + pat["Account"]
    pat["destino"] = pat["To Bank"] + "|" + pat["Account.1"]
    return pat


def bucles_de_conversion(ruta_csv):
    """Bucles del CSV completo con moneda pagada distinta de la recibida."""
    df = pd.read_csv(ruta_csv, dtype=str)
    df.columns = COLUMNAS
    b = df[(df["Account"] == df["Account.1"]) & (df["From Bank"] == df["To Bank"])
           & (df["Payment Currency"] != df["Receiving Currency"])].copy()
    b["t"] = pd.to_datetime(b["Timestamp"], format="%Y/%m/%d %H:%M")
    b["cuenta"] = b["From Bank"] + "|" + b["Account"]
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="HI-Small_Trans.csv completo")
    ap.add_argument("--patrones", required=True, help="fichero de patrones de AMLworld (solo se lee)")
    ap.add_argument("--salida", default="results/reenvios_patrones.json")
    args = ap.parse_args()

    pat = leer_patrones(args.patrones)
    conversiones = bucles_de_conversion(args.csv)
    print(f"Patrones: {pat['intento'].nunique()} intentos, {len(pat)} transacciones")

    # Reenvío: la cuenta cobró antes en el mismo intento y paga en una moneda que no cobró en él
    reenvios, con_bucle = 0, 0
    for _, g in pat.groupby("intento"):
        for i, pago in g.iterrows():
            cobros = g[(g["destino"] == pago["origen"]) & (g.index != i) & (g["t"] <= pago["t"])]
            if len(cobros) == 0 or pago["Payment Currency"] in set(cobros["Receiving Currency"]):
                continue
            reenvios += 1
            # ¿Entre algún cobro y el pago, la cuenta convierte la moneda cobrada en la pagada?
            b = conversiones[(conversiones["cuenta"] == pago["origen"])
                             & (conversiones["Receiving Currency"] == pago["Payment Currency"])
                             & (conversiones["t"] <= pago["t"])]
            for _, cobro in cobros.iterrows():
                if ((b["Payment Currency"] == cobro["Receiving Currency"]) & (b["t"] >= cobro["t"])).any():
                    con_bucle += 1
                    break

    res = {"csv": args.csv, "patrones": args.patrones,
           "definicion": "reenvío: pago de una cuenta que cobró antes en el mismo intento, en una moneda que no "
                         "cobró en él; con bucle: entre algún cobro y el pago, la cuenta tiene un bucle que "
                         "convierte la moneda cobrada en la pagada",
           "reenvios_con_moneda_no_recibida": reenvios,
           "con_bucle_de_conversion": con_bucle,
           "porcentaje": round(100 * con_bucle / max(reenvios, 1), 2)}
    print(f"{reenvios} reenvíos con moneda no recibida, {con_bucle} con bucle de conversión ({res['porcentaje']} %)")

    Path(args.salida).parent.mkdir(parents=True, exist_ok=True)
    with open(args.salida, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("Guardado en", args.salida)


if __name__ == "__main__":
    main()
