"""
modelo.py - Lógica estadística del simulador ARMA vs ARIMA.

Se separa de la interfaz (app.py) para poder probar los cálculos por
separado y reutilizarlos (por ejemplo, desde una API en FastAPI).

Bibliotecas: pandas, numpy y statsmodels.
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, pacf

MIN_OBS = 50  # mínimo exigido por el trabajo


# ---------------------------------------------------------------------------
# 1. Lectura y validación de datos
# ---------------------------------------------------------------------------
def validar_serie(df: pd.DataFrame) -> pd.Series:
    """Recibe un DataFrame con columnas 'fecha' y 'valor' y devuelve una
    serie limpia con índice de fechas. Lanza ValueError con un mensaje claro
    si algo no cumple."""
    if df is None or df.empty:
        raise ValueError("El archivo está vacío.")
    cols = {c.strip().lower(): c for c in df.columns}
    if "fecha" not in cols or "valor" not in cols:
        raise ValueError(
            "El CSV debe tener dos columnas llamadas 'fecha' y 'valor'. "
            f"Columnas encontradas: {list(df.columns)}"
        )
    df = df.rename(columns={cols["fecha"]: "fecha", cols["valor"]: "valor"})

    fechas = pd.to_datetime(df["fecha"], errors="coerce")
    if fechas.isna().any():
        malas = df.loc[fechas.isna(), "fecha"].head(3).tolist()
        raise ValueError(f"Hay fechas que no se pueden leer, por ejemplo: {malas}. "
                         "Use el formato AAAA-MM-DD.")
    valores = pd.to_numeric(df["valor"], errors="coerce")
    if valores.isna().any():
        n_malos = int(valores.isna().sum())
        raise ValueError(f"Hay {n_malos} valor(es) vacíos o no numéricos en la columna 'valor'.")

    y = pd.Series(valores.values, index=fechas, name="valor").sort_index()
    if y.index.duplicated().any():
        raise ValueError("Hay fechas repetidas en la serie.")
    if len(y) < MIN_OBS:
        raise ValueError(
            f"La serie tiene {len(y)} observaciones; se necesitan al menos {MIN_OBS} "
            "para estimar y validar los modelos con confianza."
        )
    if y.std() == 0:
        raise ValueError("La serie es constante: no hay variación que modelar.")

    # Intentar reconocer la frecuencia (mensual, trimestral, etc.)
    freq = pd.infer_freq(y.index)
    if freq is not None:
        y.index = pd.DatetimeIndex(y.index, freq=freq)
    return y


def simular_serie(tipo: str, n: int = 96, semilla: int = 1, inicio: float = 100.0,
                  deriva: float = 0.8, phi: float = 0.5, sigma: float = 3.0) -> pd.Series:
    """Genera una serie mensual simulada.
    tipo = 'no_estacionaria' -> ARIMA(1,1,0) con deriva (ventas con tendencia)
    tipo = 'estacionaria'    -> AR(1) alrededor de una media (p. ej. desviación presupuestal)
    """
    rng = np.random.default_rng(semilla)
    e = rng.normal(0, sigma, n)
    x = np.zeros(n)
    if tipo == "no_estacionaria":
        for t in range(1, n):
            x[t] = deriva + phi * (x[t - 1] - deriva) + e[t]
        y = inicio + np.cumsum(x)
    else:
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        y = inicio + x
    idx = pd.date_range("2018-01-01", periods=n, freq="MS")
    return pd.Series(np.round(y, 2), index=idx, name="valor")


# ---------------------------------------------------------------------------
# 2. Estacionariedad: Dickey-Fuller aumentada (ADF)
# ---------------------------------------------------------------------------
def prueba_adf(y: pd.Series, regresion: str = "c", nombre: str = "") -> dict:
    """ADF con selección automática de rezagos por AIC.
    H0: la serie tiene raíz unitaria (no es estacionaria)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = adfuller(y.dropna(), regression=regresion, autolag="AIC")
    est, pval, rezagos, nobs, crit = r[0], r[1], r[2], r[3], r[4]
    return {
        "Serie": nombre,
        "Términos": {"c": "constante", "ct": "constante + tendencia", "n": "ninguno"}[regresion],
        "Estadístico ADF": est,
        "Valor p": pval,
        "Valor crítico 5 %": crit["5%"],
        "Rezagos usados": rezagos,
        "Conclusión": "Estacionaria (se rechaza raíz unitaria)" if pval < 0.05
        else "No estacionaria (no se rechaza raíz unitaria)",
    }


def tabla_adf(y: pd.Series, regresion_nivel: str = "ct", d_max: int = 1) -> pd.DataFrame:
    """ADF al nivel y a las diferencias 1..d_max."""
    filas = [prueba_adf(y, regresion_nivel, "Nivel (d = 0)")]
    z = y.copy()
    for d in range(1, d_max + 1):
        z = z.diff()
        filas.append(prueba_adf(z, "c", f"Diferencia {d} (d = {d})"))
    return pd.DataFrame(filas)


def correlogramas(y: pd.Series, rezagos: int = 24) -> pd.DataFrame:
    """ACF y PACF muestrales con su banda aproximada de ±1,96/√n."""
    z = y.dropna()
    k = min(rezagos, len(z) // 2 - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = acf(z, nlags=k, fft=True)
        p = pacf(z, nlags=k, method="ywm")
    return pd.DataFrame({"rezago": range(k + 1), "ACF": a, "PACF": p,
                         "banda": 1.96 / np.sqrt(len(z))})


# ---------------------------------------------------------------------------
# 3. Estimación de modelos
# ---------------------------------------------------------------------------
def tendencia(d: int, constante: bool) -> str:
    """Término determinístico coherente con d.
    d = 0 -> 'c' (media del proceso) ; d = 1 -> 't' (deriva) ; d >= 2 -> 'n'."""
    if not constante:
        return "n"
    return {0: "c", 1: "t"}.get(d, "n")


def ajustar(y: pd.Series, p: int, d: int, q: int, constante: bool = True):
    """Estima un ARIMA(p,d,q) por máxima verosimilitud (statsmodels).
    Con d = 0 el modelo es un ARMA(p,q)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modelo = ARIMA(y, order=(p, d, q), trend=tendencia(d, constante))
        return modelo.fit()


def nombre_modelo(p: int, d: int, q: int) -> str:
    return f"ARMA({p},{q})" if d == 0 else f"ARIMA({p},{d},{q})"


def rmse(real, pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(real) - np.asarray(pred)) ** 2)))


def mae(real, pred) -> float:
    return float(np.mean(np.abs(np.asarray(real) - np.asarray(pred))))


def mape(real, pred) -> float:
    real, pred = np.asarray(real), np.asarray(pred)
    if np.any(real == 0):
        return float("nan")
    return float(np.mean(np.abs((real - pred) / real)) * 100)


def ljung_box(res, d: int, rezagos: int = 10) -> tuple:
    """Ljung-Box sobre los residuos (se omiten los primeros d, que en un
    modelo diferenciado arrastran la condición inicial).
    H0: los residuos no están autocorrelacionados (ruido blanco)."""
    r = pd.Series(res.resid).iloc[max(d, 1):].dropna()
    k = int(min(rezagos, len(r) // 5))
    lb = acorr_ljungbox(r, lags=[k], return_df=True)
    return float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]), k


# ---------------------------------------------------------------------------
# 4. Comparación válida y pronóstico
# ---------------------------------------------------------------------------
def comparar(y: pd.Series, h: int, cfg_arma: tuple, cfg_arima: tuple,
             constante: bool = True) -> dict:
    """cfg_arma = (p, q) ; cfg_arima = (p, d, q).

    Paso 1 (validación): se reservan los últimos h datos, se estima con el
    resto y se mide el error de pronóstico fuera de muestra (RMSE). Este es el
    criterio COMÚN para comparar ARMA y ARIMA.

    Paso 2 (pronóstico): se reestima con toda la serie y se pronostican h
    períodos con intervalos de confianza del 95 %.
    """
    n = len(y)
    if h < 1:
        raise ValueError("El horizonte h debe ser al menos 1.")
    if n - h < 40:
        raise ValueError(f"Con h = {h} quedan solo {n - h} datos para estimar; "
                         "reduzca h para dejar al menos 40.")
    p1, q1 = cfg_arma
    p2, d2, q2 = cfg_arima
    if d2 < 1:
        raise ValueError("El ARIMA debe tener d ≥ 1 (si d = 0 sería otro ARMA).")
    specs = {
        "ARMA": (p1, 0, q1),
        "ARIMA": (p2, d2, q2),
    }
    entreno, prueba = y.iloc[:-h], y.iloc[-h:]

    salida = {"validacion": {}, "final": {}, "pronostico": {}, "ajuste": {},
              "metricas": [], "coeficientes": {}, "prueba": prueba, "entreno": entreno}

    for clave, (p, d, q) in specs.items():
        nom = nombre_modelo(p, d, q)
        # --- Paso 1: validación fuera de muestra
        m_val = ajustar(entreno, p, d, q, constante)
        pred_val = m_val.get_forecast(h).summary_frame(alpha=0.05)
        pred_val.index = prueba.index
        salida["validacion"][clave] = pred_val
        lb_stat, lb_p, lb_k = ljung_box(m_val, d)

        # --- Paso 2: reestimación con toda la serie y pronóstico
        m_fin = ajustar(y, p, d, q, constante)
        fc = m_fin.get_forecast(h).summary_frame(alpha=0.05)
        if isinstance(y.index, pd.DatetimeIndex) and y.index.freq is not None:
            fc.index = pd.date_range(y.index[-1], periods=h + 1, freq=y.index.freq)[1:]
        salida["pronostico"][clave] = fc
        ajuste = m_fin.fittedvalues.copy()
        ajuste.iloc[:max(d, 1)] = np.nan  # los primeros valores ajustados no son informativos
        salida["ajuste"][clave] = ajuste
        salida["final"][clave] = m_fin

        coefs = pd.DataFrame({"coeficiente": m_fin.params, "error estándar": m_fin.bse,
                              "valor p": m_fin.pvalues})
        salida["coeficientes"][clave] = coefs

        salida["metricas"].append({
            "Modelo": nom,
            "d": d,
            "RMSE validación": rmse(prueba, pred_val["mean"]),
            "MAE validación": mae(prueba, pred_val["mean"]),
            "MAPE validación (%)": mape(prueba, pred_val["mean"]),
            f"Ljung-Box p (rezago {lb_k})": lb_p,
            "AIC (serie con su d)": m_fin.aic,
            "BIC (serie con su d)": m_fin.bic,
            "Ancho IC95 al período h": float(fc["mean_ci_upper"].iloc[-1] - fc["mean_ci_lower"].iloc[-1]),
        })
    salida["metricas"] = pd.DataFrame(salida["metricas"])
    salida["specs"] = specs
    return salida


# ---------------------------------------------------------------------------
# 5. Interpretación automática para un gerente
# ---------------------------------------------------------------------------
def interpretar(res: dict, adf: pd.DataFrame, h: int, unidad: str = "") -> str:
    m = res["metricas"].set_index("Modelo")
    nom_arma, nom_arima = m.index[0], m.index[1]
    e_arma, e_arima = m.loc[nom_arma, "RMSE validación"], m.loc[nom_arima, "RMSE validación"]
    gana, pierde = (nom_arima, nom_arma) if e_arima < e_arma else (nom_arma, nom_arima)
    e_g, e_p = min(e_arma, e_arima), max(e_arma, e_arima)
    mejora = (1 - e_g / e_p) * 100 if e_p > 0 else 0
    u = f" {unidad}" if unidad else ""

    nivel_estac = adf.iloc[0]["Valor p"] < 0.05
    dif_estac = adf.iloc[1]["Valor p"] < 0.05

    txt = (f"**Recomendación:** para planificar los próximos {h} períodos conviene usar el "
           f"**{gana}**. Al probar ambos modelos con los últimos {h} datos (que no se usaron para "
           f"estimarlos), el {gana} se equivocó en promedio **{e_g:,.2f}{u}**, frente a "
           f"{e_p:,.2f}{u} del {pierde}; es decir, un error **{mejora:.0f} % menor**. ")
    if not nivel_estac and dif_estac and gana == nom_arma:
        txt += ("**Atención:** la prueba de Dickey-Fuller indica que la serie **no tiene un nivel "
                "estable**, así que el buen resultado del ARMA en este tramo puede deberse a que la "
                "tendencia se frenó justo en los meses de prueba. A plazos largos el ARMA vuelve a "
                "su promedio histórico; si la tendencia se reanuda, subestimará. Úselo solo para "
                "el corto plazo y vuelva a validar cada trimestre. ")
    elif not nivel_estac and dif_estac:
        txt += ("Esto es coherente con la prueba de Dickey-Fuller: la serie **no tiene un nivel "
                "estable** (sube o baja de forma persistente), pero sus variaciones sí son estables. "
                "Por eso el ARIMA, que trabaja con las variaciones, recoge mejor la tendencia, "
                "mientras que el ARMA tiende a «regresar» a un promedio histórico que ya no es "
                "representativo. ")
    elif nivel_estac and gana == nom_arma:
        txt += ("La prueba de Dickey-Fuller indica que la serie **sí fluctúa alrededor de un nivel "
                "estable**, situación en la que un ARMA es el modelo adecuado y diferenciar es "
                "innecesario. ")
    elif nivel_estac:
        txt += ("**Atención:** Dickey-Fuller indica que la serie fluctúa alrededor de un nivel "
                "estable, así que diferenciarla no debería ser necesario; la ventaja del ARIMA en "
                "este tramo puede ser casual y sus intervalos crecen sin límite. Compare también "
                "con otro tramo de validación antes de decidir. ")
    else:
        txt += ("Ni el nivel ni la primera diferencia resultan claramente estables según "
                "Dickey-Fuller; conviene revisar d = 2 o transformar la serie (por ejemplo, logaritmos). ")

    lb_col = [c for c in m.columns if c.startswith("Ljung-Box")][0]
    if m.loc[gana, lb_col] < 0.05:
        txt += (f"**Cautela:** los errores del {gana} todavía muestran un patrón "
                "(Ljung-Box p < 0,05); el modelo puede mejorarse ajustando p o q. ")
    ancho = m.loc[gana, "Ancho IC95 al período h"]
    txt += (f"Para el último mes pronosticado, el rango razonable (95 %) tiene un ancho de "
            f"{ancho:,.2f}{u}: úselo para fijar escenarios mínimo y máximo, no solo la cifra central.")
    return txt
