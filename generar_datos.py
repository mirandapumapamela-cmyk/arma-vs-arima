"""
generar_datos.py - Genera datos.csv (serie simulada, reproducible).

Variable: ventas netas mensuales de una distribuidora mayorista de abarrotes
(empresa ficticia, Juliaca), en miles de soles. Ene-2018 a Dic-2025 (96 meses).
Proceso generador: ARIMA(1,1,0) con deriva
    Δy_t = 0,9 + 0,45 (Δy_{t-1} - 0,9) + ε_t ,  ε_t ~ N(0; 3,2²) ,  y_0 = 118
Ejecutar:  python generar_datos.py
"""
import numpy as np
import pandas as pd

SEMILLA, N, DERIVA, PHI, SIGMA, INICIO = 2038, 96, 0.9, 0.45, 3.2, 118

rng = np.random.default_rng(SEMILLA)
dy = np.zeros(N)
e = rng.normal(0, SIGMA, N)
for t in range(1, N):
    dy[t] = DERIVA + PHI * (dy[t - 1] - DERIVA) + e[t]
y = np.round(INICIO + np.cumsum(dy), 1)

fechas = pd.date_range("2018-01-01", periods=N, freq="MS").strftime("%Y-%m-%d")
pd.DataFrame({"fecha": fechas, "valor": y}).to_csv("datos.csv", index=False)
print(f"datos.csv generado: {N} observaciones, de {y.min()} a {y.max()} miles de S/")
