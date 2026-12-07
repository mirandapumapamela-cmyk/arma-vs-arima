"""
app.py - Simulador ARMA vs ARIMA (Streamlit)
Curso: Métodos Cuantitativos para los Negocios (CON314) - UNAP

Ejecutar:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import modelo as M

st.set_page_config(page_title="ARMA vs ARIMA", page_icon="📈", layout="wide")

COLOR = {"real": "#1f2937", "ARMA": "#d97706", "ARIMA": "#2563eb", "prueba": "#6b7280"}

# ---------------------------------------------------------------------------
# Barra lateral: datos y parámetros
# ---------------------------------------------------------------------------
st.sidebar.header("1. Datos")
fuente = st.sidebar.radio("Origen de la serie",
                          ["Serie del trabajo (datos.csv)", "Cargar mi CSV", "Simular una serie"])
unidad = st.sidebar.text_input("Unidad de la variable", "miles de S/")

y, error = None, None
try:
    if fuente == "Serie del trabajo (datos.csv)":
        y = M.validar_serie(pd.read_csv("datos.csv"))
    elif fuente == "Cargar mi CSV":
        archivo = st.sidebar.file_uploader("CSV con columnas 'fecha' y 'valor'", type="csv")
        if archivo is not None:
            y = M.validar_serie(pd.read_csv(archivo))
    else:
        tipo = st.sidebar.selectbox("Tipo de serie", ["no_estacionaria", "estacionaria"],
                                    format_func=lambda t: {
                                        "no_estacionaria": "Con tendencia (p. ej. ventas brutas)",
                                        "estacionaria": "Estable (p. ej. desviación presupuestal)"}[t])
        n_sim = st.sidebar.number_input("Número de observaciones", 10, 500, 96)
        semilla = st.sidebar.number_input("Semilla", 0, 9999, 7)
        phi_sim = st.sidebar.slider("Persistencia φ", -0.9, 0.9, 0.5, 0.05)
        sim = M.simular_serie(tipo, int(n_sim), int(semilla), phi=phi_sim)
        y = M.validar_serie(pd.DataFrame({"fecha": sim.index, "valor": sim.values}))
except ValueError as e:
    error = str(e)

st.sidebar.header("2. Modelos")
c1, c2 = st.sidebar.columns(2)
c1.markdown("**ARMA (d = 0)**")
p_arma = c1.number_input("p ARMA", 0, 5, 2)
q_arma = c1.number_input("q ARMA", 0, 5, 0)
c2.markdown("**ARIMA (d ≥ 1)**")
p_arima = c2.number_input("p ARIMA", 0, 5, 1)
d_arima = c2.number_input("d ARIMA", 1, 2, 1)
q_arima = c2.number_input("q ARIMA", 0, 5, 0)
constante = st.sidebar.checkbox("Incluir constante (ARMA) / deriva (ARIMA con d = 1)", True,
                                help="Con d = 2 no se incluye término determinístico.")
h = st.sidebar.number_input("Horizonte h (validación y pronóstico)", 1, 36, 12)
reg_adf = st.sidebar.selectbox("ADF en nivel: términos", ["ct", "c"],
                               format_func=lambda r: {"ct": "constante + tendencia",
                                                      "c": "solo constante"}[r])

# ---------------------------------------------------------------------------
# Cabecera
# ---------------------------------------------------------------------------
st.title("📈 Simulador ARMA vs ARIMA")
st.caption("Recibe una serie, diagnostica su estacionariedad, ajusta un ARMA y un ARIMA, "
           "los compara con datos de validación y pronostica con intervalos de confianza del 95 %.")

if error:
    st.error(f"⚠️ {error}")
    st.stop()
if y is None:
    st.info("Cargue un archivo CSV para comenzar. Ejemplo de formato:\n\n"
            "```\nfecha,valor\n2018-01-01,118.0\n2018-02-01,121.4\n...\n```")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Observaciones", len(y))
k2.metric("Desde", y.index[0].strftime("%Y-%m"))
k3.metric("Hasta", y.index[-1].strftime("%Y-%m"))
k4.metric("Último valor", f"{y.iloc[-1]:,.1f}")

tab1, tab2, tab3, tab4 = st.tabs(["① Estacionariedad", "② Comparación", "③ Pronóstico",
                                  "④ Detalle técnico"])

# ---------------------------------------------------------------------------
# ① Estacionariedad
# ---------------------------------------------------------------------------
with tab1:
    adf = M.tabla_adf(y, reg_adf, d_max=int(d_arima))
    st.subheader("Prueba de Dickey-Fuller aumentada")
    st.caption("H₀: la serie tiene raíz unitaria (no es estacionaria). Si el valor p < 0,05 "
               "se rechaza H₀ y la serie puede tratarse como estacionaria.")
    st.dataframe(adf.style.format({"Estadístico ADF": "{:.3f}", "Valor p": "{:.4f}",
                                   "Valor crítico 5 %": "{:.3f}"}),
                 hide_index=True, width="stretch")

    g1, g2 = st.columns(2)
    fig = go.Figure(go.Scatter(x=y.index, y=y, mode="lines", line=dict(color=COLOR["real"])))
    fig.update_layout(title="Serie en niveles", height=300, margin=dict(t=40, b=10),
                      yaxis_title=unidad)
    g1.plotly_chart(fig, width="stretch")
    dy = y.copy()
    for _ in range(int(d_arima)):  # diferenciar d veces
        dy = dy.diff()
    fig = go.Figure(go.Scatter(x=dy.index, y=dy, mode="lines", line=dict(color=COLOR["ARIMA"])))
    fig.add_hline(y=0, line_dash="dot", line_color="gray")
    fig.update_layout(title=f"Serie diferenciada (d = {d_arima})", height=300,
                      margin=dict(t=40, b=10), yaxis_title=unidad)
    g2.plotly_chart(fig, width="stretch")

    st.subheader("Correlogramas (ACF y PACF)")
    st.caption("Guía: PACF que se corta en el rezago p → AR(p); ACF que se corta en q → MA(q). "
               "Una ACF del nivel que decae muy lentamente es señal de raíz unitaria.")
    serie_cg = st.radio("Correlograma de:", ["Nivel", "Primera diferencia"], horizontal=True, index=1)
    cg = M.correlogramas(y if serie_cg == "Nivel" else y.diff())
    a1, a2 = st.columns(2)
    for col, nombre in [(a1, "ACF"), (a2, "PACF")]:
        f = go.Figure(go.Bar(x=cg["rezago"][1:], y=cg[nombre][1:], marker_color=COLOR["prueba"]))
        b = cg["banda"].iloc[0]
        f.add_hrect(y0=-b, y1=b, fillcolor="#93c5fd", opacity=0.3, line_width=0)
        f.update_layout(title=f"{nombre} - {serie_cg.lower()}", height=280,
                        margin=dict(t=40, b=10), xaxis_title="rezago", yaxis_range=[-1, 1])
        col.plotly_chart(f, width="stretch")

# ---------------------------------------------------------------------------
# Cálculo principal
# ---------------------------------------------------------------------------
try:
    with st.spinner("Estimando modelos..."):
        res = M.comparar(y, int(h), (int(p_arma), int(q_arma)),
                         (int(p_arima), int(d_arima), int(q_arima)), constante)
except Exception as e:  # errores de estimación o de parámetros
    st.error(f"No se pudieron estimar los modelos: {e}")
    st.stop()

nom = {k: M.nombre_modelo(*v) for k, v in res["specs"].items()}

# ---------------------------------------------------------------------------
# ② Comparación válida
# ---------------------------------------------------------------------------
with tab2:
    st.subheader(f"Validación fuera de muestra: últimos {h} datos")
    st.caption(f"Se estimó cada modelo con los primeros {len(y) - h} datos y se pronosticaron los "
               f"últimos {h}, que el modelo no conocía. El **RMSE** mide el error promedio y es el "
               "criterio común para comparar un ARMA con un ARIMA.")
    fig = go.Figure()
    zona = y.iloc[-(3 * h + h):]
    fig.add_trace(go.Scatter(x=zona.index, y=zona, name="Real", line=dict(color=COLOR["real"])))
    for k in ["ARMA", "ARIMA"]:
        v = res["validacion"][k]
        fig.add_trace(go.Scatter(x=v.index, y=v["mean"], name=f"{nom[k]} (pronóstico de validación)",
                                 line=dict(color=COLOR[k], dash="dash")))
    fig.add_vrect(x0=res["prueba"].index[0], x1=res["prueba"].index[-1],
                  fillcolor="gray", opacity=0.08, line_width=0, annotation_text="validación")
    fig.update_layout(height=380, yaxis_title=unidad, legend=dict(orientation="h", y=-0.15),
                      margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")

    met = res["metricas"]
    lb_col = [c for c in met.columns if c.startswith("Ljung-Box")][0]
    st.dataframe(met.style.format({"RMSE validación": "{:.3f}", "MAE validación": "{:.3f}",
                                   "MAPE validación (%)": "{:.2f}", lb_col: "{:.3f}",
                                   "AIC (serie con su d)": "{:.2f}", "BIC (serie con su d)": "{:.2f}",
                                   "Ancho IC95 al período h": "{:.2f}"})
                 .highlight_min(subset=["RMSE validación"], color="#bbf7d0"),
                 hide_index=True, width="stretch")
    st.warning("⚠️ **AIC y BIC no se comparan entre ARMA y ARIMA.** Solo son comparables entre "
               "modelos con el **mismo d**, porque el ARMA (d = 0) se estima sobre los niveles y el "
               f"ARIMA (d = {d_arima}) sobre las diferencias: son datos distintos. Use AIC/BIC para "
               "elegir p y q **dentro** de cada familia, y el RMSE de validación para elegir **entre** familias.")
    st.caption(f"Ljung-Box (H₀: residuos sin autocorrelación). Valor p > 0,05 → los residuos se "
               "comportan como ruido blanco y el modelo capturó la dinámica de la serie.")

# ---------------------------------------------------------------------------
# ③ Pronóstico
# ---------------------------------------------------------------------------
with tab3:
    st.subheader(f"Pronóstico de {h} períodos con intervalo de confianza del 95 %")
    st.caption("Ambos modelos se reestimaron con toda la serie. Las líneas punteadas son el ajuste "
               "dentro de la muestra; las bandas, el rango donde se espera el valor real con 95 % de confianza.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y.index, y=y, name="Real", line=dict(color=COLOR["real"], width=2)))
    for k, rgba in [("ARMA", "217,119,6"), ("ARIMA", "37,99,235")]:
        fc = res["pronostico"][k]
        fig.add_trace(go.Scatter(x=res["ajuste"][k].index, y=res["ajuste"][k], name=f"Ajuste {nom[k]}",
                                 line=dict(color=COLOR[k], width=1, dash="dot"), opacity=0.7))
        fig.add_trace(go.Scatter(x=list(fc.index) + list(fc.index[::-1]),
                                 y=list(fc["mean_ci_upper"]) + list(fc["mean_ci_lower"][::-1]),
                                 fill="toself", fillcolor=f"rgba({rgba},0.15)", line=dict(width=0),
                                 name=f"IC 95 % {nom[k]}", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fc.index, y=fc["mean"], name=f"Pronóstico {nom[k]}",
                                 line=dict(color=COLOR[k], width=2.5)))
    fig.update_layout(height=480, yaxis_title=unidad, xaxis_title="Fecha",
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")

    tabla = pd.DataFrame(index=res["pronostico"]["ARMA"].index)
    for k in ["ARMA", "ARIMA"]:
        fc = res["pronostico"][k]
        tabla[f"{nom[k]} pronóstico"] = fc["mean"]
        tabla[f"{nom[k]} IC95 inf."] = fc["mean_ci_lower"]
        tabla[f"{nom[k]} IC95 sup."] = fc["mean_ci_upper"]
    tabla.index = tabla.index.strftime("%Y-%m") if isinstance(tabla.index, pd.DatetimeIndex) else tabla.index
    st.dataframe(tabla.style.format("{:,.2f}"), width="stretch")
    st.download_button("Descargar pronóstico (CSV)", tabla.to_csv().encode("utf-8"),
                       "pronostico.csv", "text/csv")

    st.subheader("Interpretación para la gerencia")
    st.success(M.interpretar(res, adf, int(h), unidad))

# ---------------------------------------------------------------------------
# ④ Detalle técnico
# ---------------------------------------------------------------------------
with tab4:
    for k in ["ARMA", "ARIMA"]:
        st.markdown(f"**{nom[k]}** — coeficientes estimados con toda la serie "
                    f"(término determinístico: `{M.tendencia(res['specs'][k][1], constante)}`)")
        st.dataframe(res["coeficientes"][k].style.format("{:.4f}"), width="stretch")
    st.caption("Notación statsmodels: `const` = media del proceso (ARMA); `x1` = deriva por período "
               "(ARIMA con d = 1); `ar.L1` = φ₁; `ma.L1` = θ₁; `sigma2` = varianza del error.")
    with st.expander("Resumen completo de statsmodels"):
        for k in ["ARMA", "ARIMA"]:
            st.text(res["final"][k].summary().as_text())
