import argparse
 
import pandas as pd
 
# Columnas tal como las muestra el cuaderno (pandas renombra la segunda "Account" a "Account.1")
COLUMNAS = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Received",
            "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]
 
# Filas que imprime el cuaderno, con su número de fila en el CSV (índice de pandas al leerlo)
FILAS = {
    0:       ("2022/09/01 00:20", 10, "8000EBD30", 10, "8000EBD30", 3697.34, "US Dollar", 3697.34, "US Dollar", "Reinvestment", 0),
    1:       ("2022/09/01 00:20", 3208, "8000F4580", 1, "8000F5340", 0.01, "US Dollar", 0.01, "US Dollar", "Cheque", 0),
    2:       ("2022/09/01 00:00", 3209, "8000F4670", 3209, "8000F4670", 14675.57, "US Dollar", 14675.57, "US Dollar", "Reinvestment", 0),
    3:       ("2022/09/01 00:02", 12, "8000F5030", 12, "8000F5030", 2806.97, "US Dollar", 2806.97, "US Dollar", "Reinvestment", 0),
    4:       ("2022/09/01 00:06", 10, "8000F5200", 10, "8000F5200", 36682.97, "US Dollar", 36682.97, "US Dollar", "Reinvestment", 0),
    1173:    ("2022/09/01 00:22", 1362, "80030A870", 1362, "80030A870", 52.11, "Euro", 61.06, "US Dollar", "ACH", 0),
    7156:    ("2022/09/01 00:28", 11318, "800C51010", 11318, "800C51010", 76.06, "Euro", 89.12, "US Dollar", "ACH", 0),
    7925:    ("2022/09/01 00:12", 795, "800D98770", 795, "800D98770", 17.69, "Australian Dollar", 12.52, "US Dollar", "ACH", 0),
    8467:    ("2022/09/01 00:01", 1047, "800E92CF0", 1047, "800E92CF0", 19.43, "Euro", 22.77, "US Dollar", "ACH", 0),
    11529:   ("2022/09/01 00:22", 11157, "80135FFC0", 11157, "80135FFC0", 98.34, "Euro", 115.24, "US Dollar", "ACH", 0),
    5078167: ("2022/09/10 23:30", 23537, "803949A90", 23537, "803949A90", 26421.50, "Shekel", 7823.96, "US Dollar", "ACH", 0),
    5078234: ("2022/09/10 23:59", 16163, "803638A90", 16163, "803638A90", 47517.49, "Saudi Riyal", 12667.62, "US Dollar", "ACH", 0),
    5078236: ("2022/09/10 23:55", 16163, "803638A90", 16163, "803638A90", 11329.85, "Saudi Riyal", 3020.41, "US Dollar", "ACH", 0),
    5078316: ("2022/09/10 23:44", 215064, "808F06E11", 215064, "808F06E10", 0.000006, "Bitcoin", 0.07, "US Dollar", "ACH", 0),
    5078318: ("2022/09/10 23:45", 215064, "808F06E11", 215064, "808F06E10", 0.000004, "Bitcoin", 0.05, "US Dollar", "Wire", 0),
}
 
# Recuentos que imprime el cuaderno sobre el fichero completo
RECUENTOS = {"importe recibido != pagado": 72158, "divisa recibida != pagada": 72170}
 
 
def igual(a, b):
    """Los importes del cuaderno salen redondeados (Bitcoin a 6 decimales): se comparan con margen."""
    if isinstance(b, float):
        return abs(float(a) - b) <= (5e-7 if b < 0.001 else 0.005)
    return str(a) == str(b)
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/raw/HI-Small_Trans.csv")
    df = pd.read_csv(ap.parse_args().csv)                 # sin ordenar: hay que mirar el orden original
 
    print("Columnas iguales:", list(df.columns) == COLUMNAS)
    print("Filas en tu CSV:", len(df), "(el cuaderno llega al menos hasta la 5.078.318)")
 
    mal = 0
    for i, esperada in FILAS.items():
        if i >= len(df):
            print(f"fila {i}: no existe en tu CSV"); mal += 1; continue
        tuya = df.iloc[i].tolist()
        dif = [c for c, a, b in zip(COLUMNAS, tuya, esperada) if not igual(a, b)]
        if dif:
            mal += 1
            print(f"fila {i}: DIFERENTE en {dif} -> tuya {tuya}")
    print(f"Filas sueltas: {len(FILAS) - mal} de {len(FILAS)} idénticas")
 
    tuyos = {"importe recibido != pagado": int((df["Amount Received"] != df["Amount Paid"]).sum()),
             "divisa recibida != pagada": int((df["Receiving Currency"] != df["Payment Currency"]).sum())}
    for k, v in RECUENTOS.items():
        print(f"{k}: tuyo {tuyos[k]} | cuaderno {v} | {'OK' if tuyos[k] == v else 'DIFERENTE'}")
    # De paso: ¿los importes solo cambian cuando cambia la divisa? (si sí, no hay comisiones)
    solo_importe = ((df["Amount Received"] != df["Amount Paid"]) & (df["Receiving Currency"] == df["Payment Currency"])).sum()
    print("Importe distinto con la misma divisa (comisiones):", int(solo_importe))
 
 
if __name__ == "__main__":
    main()