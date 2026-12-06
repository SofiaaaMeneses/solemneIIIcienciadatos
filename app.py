import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ==============================================================================
# CONFIGURACIÓN GENERAL DE LA PÁGINA
# ==============================================================================
st.set_page_config(
    page_title="CRO Predictor | Grupo 18 (CRISP-DM)",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(90deg, #0F172A 0%, #1E3A8A 100%);
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        color: #FFFFFF;
        margin-bottom: 1rem;
    }
    .main-header h1 {
        font-size: 1.55rem;
        margin: 0 0 0.25rem 0;
        color: #FFFFFF;
    }
    .main-header p {
        font-size: 0.9rem;
        margin: 0;
        color: #CBD5E1;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 0.75rem 1rem;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

COLUMNAS_BASE = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

COLUMNAS_NUMERICAS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]

MESES_VALIDOS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITANTES_VALIDOS = ["New_Visitor", "Returning_Visitor", "Other"]


# ==============================================================================
# UTILIDADES DE NORMALIZACIÓN E INGENIERÍA DE CARACTERÍSTICAS
# ==============================================================================
def normalizar_booleano(serie: pd.Series) -> pd.Series:
    """Convierte columnas booleanas, numéricas (0/1) o de texto a bool puro."""
    if pd.api.types.is_bool_dtype(serie):
        return serie.astype(bool)
    if pd.api.types.is_numeric_dtype(serie):
        return serie.fillna(0).astype(float) != 0.0
    mapa_bool = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False,
        "si": True,
        "sí": True,
        "no": False,
    }
    return (
        serie.astype(str)
        .str.strip()
        .str.lower()
        .map(mapa_bool)
        .fillna(False)
        .astype(bool)
    )


def agregar_variables_derivadas(df_in: pd.DataFrame) -> pd.DataFrame:
    """Replica exactamente las 3 variables derivadas creadas en la celda 9."""
    df = df_in.copy()

    if "Tiempo_Por_Pag_Producto" not in df.columns:
        df["Tiempo_Por_Pag_Producto"] = np.where(
            df["ProductRelated"] > 0,
            df["ProductRelated_Duration"] / df["ProductRelated"],
            0.0,
        )

    if "Proporcion_Pag_Producto" not in df.columns:
        total_paginas = (
            df["Administrative"] + df["Informational"] + df["ProductRelated"]
        )
        df["Proporcion_Pag_Producto"] = np.where(
            total_paginas > 0,
            df["ProductRelated"] / total_paginas,
            0.0,
        )

    if "Indice_Retencion_Sesion" not in df.columns:
        df["Indice_Retencion_Sesion"] = 1.0 - (
            (df["BounceRates"] + df["ExitRates"]) / 2.0
        )

    return df


# ==============================================================================
# CARGA DE ARTEFACTOS Y DATOS (CON RESPALDO REPRODUCIBLE SEMILLA = 18)
# ==============================================================================
def _construir_artefacto_respaldo(ruta_datos="datos_exploracion_g18.csv"):
    """Reconstruye el Pipeline exacto del Grupo 18 si el .joblib falla por entorno."""
    if not os.path.exists(ruta_datos):
        return None, f"No se encontró `{ruta_datos}` para inicializar el modelo."
    try:
        df_base = pd.read_csv(ruta_datos)
        faltantes = [c for c in COLUMNAS_BASE + ["Revenue"] if c not in df_base.columns]
        if faltantes:
            return None, f"Faltan columnas en `{ruta_datos}`: {', '.join(faltantes)}."

        df_clean = df_base[COLUMNAS_BASE].copy()
        for col in COLUMNAS_NUMERICAS:
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce").fillna(0)
        df_clean["Weekend"] = normalizar_booleano(df_clean["Weekend"])

        X = agregar_variables_derivadas(df_clean)
        y = normalizar_booleano(df_base["Revenue"]).astype(int)

        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.30, random_state=18, stratify=y
        )

        cols_cat = [
            "Month",
            "OperatingSystems",
            "Browser",
            "Region",
            "TrafficType",
            "VisitorType",
            "Weekend",
        ]
        cols_num = [c for c in X.columns if c not in cols_cat]

        preprocesador = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), cols_num),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cols_cat),
            ]
        )
        modelo = RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced",
            random_state=18,
            n_jobs=-1,
        )

        X_train_trans = preprocesador.fit_transform(X_train)
        modelo.fit(X_train_trans, y_train)

        return {
            "modelo": modelo,
            "preprocesador": preprocesador,
            "columnas_esperadas": list(X.columns),
            "umbral_default": 0.50,
        }, None
    except Exception as e:
        return None, f"Error al construir respaldo del modelo: {e}"


@st.cache_resource
def cargar_artefacto(
    ruta="artefacto_modelo_g18.joblib",
    ruta_datos="datos_exploracion_g18.csv",
):
    if os.path.exists(ruta):
        try:
            obj = joblib.load(ruta)
            if isinstance(obj, dict):
                modelo = (
                    obj.get("modelo")
                    or obj.get("model")
                    or obj.get("pipeline")
                    or obj.get("clf")
                    or obj.get("estimador")
                )
                preprocesador = (
                    obj.get("preprocesador")
                    or obj.get("preprocessor")
                    or obj.get("transformador")
                )
                columnas_esperadas = (
                    obj.get("columnas_entrada")
                    or obj.get("feature_names_in")
                    or obj.get("features")
                    or obj.get("columnas")
                )
                umbral_default = float(obj.get("umbral") or obj.get("threshold") or 0.50)
                if modelo is None:
                    for val in obj.values():
                        if hasattr(val, "predict_proba"):
                            modelo = val
                            break
                if modelo is not None:
                    return {
                        "modelo": modelo,
                        "preprocesador": preprocesador,
                        "columnas_esperadas": (
                            list(columnas_esperadas)
                            if columnas_esperadas is not None
                            else None
                        ),
                        "umbral_default": umbral_default,
                    }, None
            elif hasattr(obj, "predict_proba"):
                cols = (
                    list(obj.feature_names_in_)
                    if hasattr(obj, "feature_names_in_")
                    else None
                )
                return {
                    "modelo": obj,
                    "preprocesador": None,
                    "columnas_esperadas": cols,
                    "umbral_default": 0.50,
                }, None
        except Exception:
            pass

    return _construir_artefacto_respaldo(ruta_datos)


@st.cache_data
def cargar_datos(ruta="datos_exploracion_g18.csv"):
    if not os.path.exists(ruta):
        return None, f"No se encontró el archivo `{ruta}` en la raíz del proyecto."
    try:
        df = pd.read_csv(ruta)
        if "Weekend" in df.columns:
            df["Weekend"] = normalizar_booleano(df["Weekend"])
        if "Revenue" in df.columns:
            df["Revenue"] = normalizar_booleano(df["Revenue"])
        return df, None
    except Exception as e:
        return None, f"Error al leer `{ruta}`: {e}"


# ==============================================================================
# VALIDACIÓN DE ENTRADAS E INFERENCIA
# ==============================================================================
def validar_dataframe_entrada(df: pd.DataFrame):
    """Valida columnas, nulos, tipos y rangos numéricos (Requisito 9.4)."""
    errores = []
    if df is None or df.empty:
        return False, ["El archivo o formulario no contiene registros para evaluar."]

    faltantes = [c for c in COLUMNAS_BASE if c not in df.columns]
    if faltantes:
        errores.append(
            f"Faltan {len(faltantes)} columnas obligatorias: {', '.join(faltantes)}."
        )
        return False, errores

    df_check = df[COLUMNAS_BASE].copy()

    nulos_por_col = df_check.isnull().sum()
    cols_con_nulos = nulos_por_col[nulos_por_col > 0]
    if not cols_con_nulos.empty:
        detalle_nulos = ", ".join(
            [f"{col} ({cnt})" for col, cnt in cols_con_nulos.items()]
        )
        errores.append(f"Se detectaron valores nulos en: {detalle_nulos}.")

    for col in COLUMNAS_NUMERICAS:
        serie_num = pd.to_numeric(df_check[col], errors="coerce")
        if serie_num.isnull().sum() > df_check[col].isnull().sum():
            errores.append(f"La columna `{col}` contiene valores no numéricos.")
        else:
            if (serie_num < 0).any():
                errores.append(
                    f"La columna `{col}` contiene valores negativos no permitidos."
                )
            if col in ("BounceRates", "ExitRates", "SpecialDay") and (serie_num > 1).any():
                errores.append(
                    f"La columna `{col}` debe estar en el rango [0, 1]."
                )

    meses_invalidos = set(df_check["Month"].dropna().astype(str).str.strip()) - set(MESES_VALIDOS)
    if meses_invalidos:
        errores.append(
            f"Valores no reconocidos en `Month`: {', '.join(sorted(meses_invalidos))}. "
            f"Válidos: {', '.join(MESES_VALIDOS)}."
        )

    visitantes_invalidos = set(df_check["VisitorType"].dropna().astype(str).str.strip()) - set(VISITANTES_VALIDOS)
    if visitantes_invalidos:
        errores.append(
            f"Valores no reconocidos en `VisitorType`: {', '.join(sorted(visitantes_invalidos))}. "
            f"Válidos: {', '.join(VISITANTES_VALIDOS)}."
        )

    return len(errores) == 0, errores


def predecir_sesiones(df_raw: pd.DataFrame, artefacto: dict, umbral: float) -> pd.DataFrame:
    df_prep = df_raw[COLUMNAS_BASE].copy()

    for col in COLUMNAS_NUMERICAS:
        df_prep[col] = pd.to_numeric(df_prep[col], errors="raise")

    df_prep["Month"] = df_prep["Month"].astype(str).str.strip()
    df_prep["VisitorType"] = df_prep["VisitorType"].astype(str).str.strip()
    df_prep["Weekend"] = normalizar_booleano(df_prep["Weekend"])

    df_feat = agregar_variables_derivadas(df_prep)

    columnas_esperadas = artefacto.get("columnas_esperadas")
    if columnas_esperadas is not None:
        faltantes_modelo = [c for c in columnas_esperadas if c not in df_feat.columns]
        if not faltantes_modelo:
            df_feat = df_feat[columnas_esperadas]

    modelo = artefacto["modelo"]
    preprocesador = artefacto.get("preprocesador")

    if preprocesador is not None:
        X_trans = preprocesador.transform(df_feat)
        probs = modelo.predict_proba(X_trans)[:, 1]
    else:
        probs = modelo.predict_proba(df_feat)[:, 1]

    resultado = df_raw.copy()
    resultado["Indice_Retencion_Sesion"] = np.round(
        1.0 - ((df_prep["BounceRates"] + df_prep["ExitRates"]) / 2.0), 4
    )
    resultado["Probabilidad_Compra"] = np.round(probs, 4)
    resultado["Prediccion_Revenue"] = probs >= umbral
    resultado["Accion_CRO_Recomendada"] = np.where(
        probs >= umbral,
        "Activar Incentivo (Cupón / Envío Gratis)",
        "No Intervenir (Navegación Estándar)",
    )
    return resultado


# ==============================================================================
# INTERFAZ PRINCIPAL
# ==============================================================================
st.markdown(
    """
    <div class="main-header">
        <h1>Predicción de Intención de Compra en E-commerce (CRISP-DM 1.0)</h1>
        <p>Solemne III – Introducción a la Ciencia de Datos | Grupo 18 (random_state = 18) | Autora: Sofia Andrea Meneses Corvalán</p>
    </div>
    """,
    unsafe_allow_html=True,
)

artefacto, err_mod = cargar_artefacto()
df_datos, err_dat = cargar_datos()

if err_mod:
    st.error(f"Error crítico de modelo: {err_mod}")
    st.stop()

if err_dat:
    st.error(f"Error crítico de datos: {err_dat}")
    st.stop()

# ==============================================================================
# BARRA LATERAL: CONTROLES INTERACTIVOS (REQUISITO 9.6)
# ==============================================================================
with st.sidebar:
    st.header("Controles Operativos CRO")
    st.caption("Ajusta el umbral de decisión y segmenta la muestra de exploración del Grupo 18.")

    umbral_decision = st.slider(
        "Umbral de probabilidad para activar cupón:",
        min_value=0.10,
        max_value=0.90,
        value=float(artefacto.get("umbral_default", 0.50)),
        step=0.01,
        help="Sesiones con probabilidad >= umbral reciben incentivo comercial.",
    )

    tipos_disponibles = sorted(df_datos["VisitorType"].dropna().unique().tolist())
    filtro_visitante = st.multiselect(
        "Tipo de Visitante (VisitorType):",
        options=tipos_disponibles,
        default=tipos_disponibles,
    )

    meses_orden = [m for m in MESES_VALIDOS if m in df_datos["Month"].unique()]
    if not meses_orden:
        meses_orden = sorted(df_datos["Month"].dropna().unique().tolist())
    filtro_mes = st.multiselect(
        "Mes de Navegación (Month):",
        options=meses_orden,
        default=meses_orden,
    )

    filtro_weekend = st.radio(
        "Día de la semana (Weekend):",
        options=["Todos", "Solo Fin de Semana (True)", "Días Hábiles (False)"],
        index=0,
    )

    st.divider()
    st.markdown(
        "**Modelo Activo:** Random Forest (`n_estimators=150`, `class_weight='balanced'`)  \n"
        "**Criterios Fase 1:** `F1 ≥ 0,60` | `Recall ≥ 0,65`"
    )

df_filtrado = df_datos.copy()
if filtro_visitante:
    df_filtrado = df_filtrado[df_filtrado["VisitorType"].isin(filtro_visitante)]
if filtro_mes:
    df_filtrado = df_filtrado[df_filtrado["Month"].isin(filtro_mes)]
if filtro_weekend == "Solo Fin de Semana (True)":
    df_filtrado = df_filtrado[df_filtrado["Weekend"] == True]
elif filtro_weekend == "Días Hábiles (False)":
    df_filtrado = df_filtrado[df_filtrado["Weekend"] == False]

# ==============================================================================
# PESTAÑAS DEL DASHBOARD
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Exploración y Negocio",
        "2. Evaluación
