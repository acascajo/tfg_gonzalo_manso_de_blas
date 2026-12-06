| Experimento | Carpeta | Semillas | AUC-PR | F1 | Recall al 1 % | × azar |
|---|---|---|---|---|---|---|
| e1_importe | baseline/full | 5 | 0,0049 ± 0,0001 | 0,017 ± 0,000 | 0,000 ± 0,000 | ×4 |
| e2_importe_cuentas | baseline/full | 5 | 0,0318 ± 0,0016 | 0,084 ± 0,003 | 0,338 ± 0,013 | ×28 |
| e2_control | baseline/full_controles | 5 | 0,0318 ± 0,0016 | 0,084 ± 0,003 | 0,338 ± 0,013 | ×28 |
| e3_formato | baseline/full_controles | 5 | 0,0627 ± 0,0050 | 0,155 ± 0,014 | 0,461 ± 0,031 | ×56 |
| e5_hora | baseline/full_controles | 5 | 0,0330 ± 0,0009 | 0,093 ± 0,006 | 0,339 ± 0,006 | ×29 |
| e2_dia | baseline/full_visibles | 5 | 0,0318 ± 0,0017 | 0,089 ± 0,006 | 0,327 ± 0,016 | ×28 |
| e2b_visibles | baseline/full_visibles | 5 | 0,0294 ± 0,0017 | 0,085 ± 0,003 | 0,338 ± 0,012 | ×26 |
| gnn | gnn/full | 5 | 0,1102 ± 0,0201 | 0,164 ± 0,016 | 0,382 ± 0,049 | ×98 |
| e2_sin_peso | baseline/full_equilibrado | 5 | 0,0954 ± 0,0047 | 0,146 ± 0,010 | 0,435 ± 0,013 | ×85 |
| e2_sub_1a100 | baseline/full_equilibrado | 5 | 0,0715 ± 0,0032 | 0,130 ± 0,005 | 0,426 ± 0,005 | ×64 |
| e2_sub_1a10 | baseline/full_equilibrado | 5 | 0,0418 ± 0,0067 | 0,099 ± 0,012 | 0,380 ± 0,046 | ×37 |
| e2_sub_1a1 | baseline/full_equilibrado | 5 | 0,0286 ± 0,0019 | 0,084 ± 0,005 | 0,323 ± 0,010 | ×25 |
| gnn_bloques_1h | gnn/full_sin_futuro | 5 | 0,0962 ± 0,0187 | 0,152 ± 0,021 | 0,384 ± 0,049 | ×86 |
| gnn_bloques_24h | gnn/full_sin_futuro | 5 | 0,0997 ± 0,0171 | 0,154 ± 0,021 | 0,382 ± 0,047 | ×89 |
| gnn_sin_corte | gnn/full_sin_futuro | 5 | 0,1109 ± 0,0200 | 0,164 ± 0,015 | 0,382 ± 0,049 | ×98 |

Desviación muestral (n − 1). Test del grafo completo.
