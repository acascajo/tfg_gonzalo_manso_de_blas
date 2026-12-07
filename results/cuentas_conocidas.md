Cuentas marcadas (tocan alguna ilícita de train): 3170

| Grupo | Transacciones | Positivos | Negativos | % del blanqueo de test |
|---|---|---|---|---|
| Cuenta conocida | 112.599 | 319 | 112.280 | 27.9 % |
| Cuentas nuevas | 902.819 | 824 | 901.995 | 72.1 % |
| Todo test | 1.015.418 | 1.143 | 1.014.275 | 100.0 % |

| Modelo | Grupo | AUC-PR | ROC-AUC | Recall al 1 % FPR | Recall al 0,1 % FPR | Exhaustividad (umbral de val) | % falsas alarmas (umbral de val) | Detectadas |
|---|---|---|---|---|---|---|---|---|
| XGBoost (e2, sin peso) | Cuenta conocida | 0,2167 ± 0,0018 | 0,7583 ± 0,0058 | 0,391 ± 0,017 | 0,224 ± 0,004 | 0,221 ± 0,025 | 0,094 ± 0,036 | 70,4 ± 7,9 |
| XGBoost (e2, sin peso) | Cuentas nuevas | 0,0529 ± 0,0044 | 0,9356 ± 0,0030 | 0,456 ± 0,014 | 0,131 ± 0,011 | 0,161 ± 0,036 | 0,151 ± 0,067 | 132,6 ± 29,4 |
| XGBoost (e2, sin peso) | Todo test | 0,0954 ± 0,0047 | 0,9226 ± 0,0028 | 0,435 ± 0,013 | 0,152 ± 0,011 | 0,178 ± 0,032 | 0,144 ± 0,063 | 203,0 ± 37,0 |
| GNN (sin peso) | Cuenta conocida | 0,2665 ± 0,0245 | 0,7085 ± 0,0193 | 0,428 ± 0,028 | 0,280 ± 0,025 | 0,221 ± 0,024 | 0,036 ± 0,011 | 70,4 ± 7,7 |
| GNN (sin peso) | Cuentas nuevas | 0,0932 ± 0,0121 | 0,8910 ± 0,0347 | 0,456 ± 0,060 | 0,160 ± 0,016 | 0,119 ± 0,028 | 0,050 ± 0,022 | 97,8 ± 23,4 |
| GNN (sin peso) | Todo test | 0,1331 ± 0,0143 | 0,8809 ± 0,0308 | 0,445 ± 0,046 | 0,186 ± 0,013 | 0,147 ± 0,022 | 0,048 ± 0,021 | 168,2 ± 25,3 |

Media ± desviación muestral (n − 1) de 5 semillas. Test del grafo completo.
