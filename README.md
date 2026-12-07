# Simulador ARMA vs ARIMA (Streamlit)

Herramienta web del trabajo encargado **«Modelos ARMA y ARIMA: criterios de selección y simulador web»**
— Métodos Cuantitativos para los Negocios (CON314), EP Ciencias Contables, IX ciclo, 2026-II.

## Qué hace

1. **Recibe una serie** de al menos 50 observaciones: la serie del trabajo (`datos.csv`), un CSV propio
   (columnas `fecha` y `valor`) o una serie **simulada** (con tendencia o estable). Rechaza con un mensaje
   claro archivos sin esas columnas, con fechas o valores inválidos o con menos de 50 datos.
2. **Diagnostica la estacionariedad** con la prueba de Dickey-Fuller aumentada (ADF) al nivel y a la
   primera diferencia (estadístico, valor p, valor crítico al 5 %) y muestra los correlogramas ACF/PACF.
3. **Estima un ARMA(p, q)** (d = 0, con constante) y un **ARIMA(p, d, q)** (d ≥ 1, con deriva si d = 1),
   con p, d, q configurables.
4. **Los compara de forma válida:** reserva los últimos *h* datos, mide el **RMSE** (y MAE, MAPE) de
   pronóstico fuera de muestra y aplica **Ljung-Box** a los residuos. Muestra AIC y BIC **advirtiendo que
   solo son comparables entre modelos con el mismo d**.
5. **Pronostica** *h* períodos con **intervalos de confianza del 95 %** para ambos modelos, tras reestimar
   con toda la serie (tabla descargable en CSV).
6. **Interpreta** el resultado en lenguaje gerencial: qué modelo conviene, por qué y con qué cautelas.

## Archivos

| Archivo | Contenido |
|---|---|
| `app.py` | Interfaz Streamlit (barra lateral de datos y parámetros, cuatro pestañas). |
| `modelo.py` | Lógica estadística: validación, ADF, ACF/PACF, estimación, validación, pronóstico, interpretación. |
| `datos.csv` | Serie del trabajo: ventas netas mensuales (miles de S/), ene-2018 a dic-2025, n = 96. |
| `generar_datos.py` | Script reproducible que genera `datos.csv` (serie simulada, semilla 2038). |
| `requirements.txt` | Bibliotecas y versiones mínimas. |
| `capturas/` | Capturas de pantalla de la herramienta. |

## Instalación

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución

```bash
streamlit run app.py
```

Se abre en el navegador en `http://localhost:8501`.

## Uso rápido

- Barra lateral → **1. Datos**: elija la fuente de la serie y la unidad.
- **2. Modelos**: p y q del ARMA; p, d y q del ARIMA; horizonte *h* (por defecto 12).
- Pestañas: **① Estacionariedad** → **② Comparación** → **③ Pronóstico e interpretación** → **④ Detalle técnico**.

Formato del CSV:

```
fecha,valor
2018-01-01,118.0
2018-02-01,112.4
...
```

## Captura de pantalla

![Pronóstico](capturas/3_pronostico.png)

![Comparación](capturas/2_comparacion.png)

## Nota metodológica

El AIC/BIC de un ARMA (estimado sobre niveles) y el de un ARIMA con d = 1 (estimado sobre diferencias) se
calculan con datos distintos y **no se comparan entre sí**. Se usan para elegir p y q **dentro** de cada
familia; la elección **entre** ARMA y ARIMA se hace con el error de pronóstico en validación y el
diagnóstico de residuos.
