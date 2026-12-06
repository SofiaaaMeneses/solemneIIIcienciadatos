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
        "2. Evaluación del Modelo (Test)",
        "3. Predicción Individual",
        "4. Predicción Masiva (CSV)",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: EXPLORACIÓN Y HALLAZGOS PARA LA DECISIÓN (REQUISITO 9.6)
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Exploración Comercial y Simulación de Política de Incentivos")

    if df_filtrado.empty:
        st.warning("No hay registros que coincidan con los filtros seleccionados en la barra lateral.")
    else:
        try:
            df_sim = predecir_sesiones(df_filtrado, artefacto, umbral_decision)
            pct_intervenidas = df_sim["Prediccion_Revenue"].mean() * 100
            total_intervenidas = int(df_sim["Prediccion_Revenue"].sum())
        except Exception:
            pct_intervenidas = 0.0
            total_intervenidas = 0

        tasa_conv = df_filtrado["Revenue"].mean() * 100
        mediana_pv_compra = (
            df_filtrado.loc[df_filtrado["Revenue"] == True, "PageValues"].median()
            if (df_filtrado["Revenue"] == True).any()
            else 0.0
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Sesiones en Segmento", f"{len(df_filtrado):,}".replace(",", "."))
        k2.metric("Tasa Conversión Real", f"{tasa_conv:.2f}%")
        k3.metric("Mediana PageValues (Compra)", f"{mediana_pv_compra:.2f}")
        k4.metric(
            f"Sesiones con Cupón (≥ {umbral_decision:.2f})",
            f"{pct_intervenidas:.1f}%",
            delta=f"{total_intervenidas:,} sesiones".replace(",", "."),
        )

        col_g1, col_g2 = st.columns(2)

        with col_g1:
            conv_vt = (
                df_filtrado.groupby("VisitorType", as_index=False)["Revenue"]
                .agg(Sesiones="count", Tasa_Conversion=lambda s: s.mean() * 100)
                .sort_values("Tasa_Conversion", ascending=False)
            )
            fig_vt = px.bar(
                conv_vt,
                x="VisitorType",
                y="Tasa_Conversion",
                text=conv_vt["Tasa_Conversion"].map(lambda v: f"{v:.2f}%"),
                color="VisitorType",
                color_discrete_sequence=["#1E3A8A", "#0D9488", "#64748B"],
                title="Tasa de Conversión (%) por Tipo de Visitante",
                labels={
                    "VisitorType": "Tipo de Visitante",
                    "Tasa_Conversion": "Conversión (%)",
                },
            )
            fig_vt.update_traces(textposition="outside")
            fig_vt.update_layout(
                showlegend=False,
                height=370,
                yaxis_range=[0, max(32, conv_vt["Tasa_Conversion"].max() * 1.18)],
            )
            st.plotly_chart(fig_vt, use_container_width=True)

        with col_g2:
            df_box = df_filtrado.copy()
            df_box["Estado_Compra"] = np.where(df_box["Revenue"], "Con Compra (True)", "Sin Compra (False)")
            fig_pv = px.box(
                df_box,
                x="Estado_Compra",
                y="PageValues",
                color="Estado_Compra",
                points=False,
                color_discrete_map={
                    "Sin Compra (False)": "#94A3B8",
                    "Con Compra (True)": "#059669",
                },
                title="Distribución de PageValues según Compra (sin extremos)",
                labels={
                    "Estado_Compra": "¿Finalizó en Compra?",
                    "PageValues": "Valor Promedio de Página (PageValues)",
                },
            )
            fig_pv.update_layout(showlegend=False, height=370)
            st.plotly_chart(fig_pv, use_container_width=True)

        conv_mes = (
            df_filtrado.groupby("Month", as_index=False)["Revenue"]
            .agg(Sesiones="count", Tasa_Conversion=lambda s: s.mean() * 100)
        )
        orden_presente = [m for m in MESES_VALIDOS if m in conv_mes["Month"].values]
        conv_mes["Month"] = pd.Categorical(conv_mes["Month"], categories=orden_presente, ordered=True)
        conv_mes = conv_mes.sort_values("Month")

        fig_mes = px.bar(
            conv_mes,
            x="Month",
            y="Tasa_Conversion",
            text=conv_mes["Tasa_Conversion"].map(lambda v: f"{v:.1f}%"),
            hover_data=["Sesiones"],
            color="Tasa_Conversion",
            color_continuous_scale="Blues",
            title="Estacionalidad: Tasa de Conversión (%) y Volumen por Mes",
            labels={"Month": "Mes", "Tasa_Conversion": "Tasa de Conversión (%)"},
        )
        fig_mes.update_traces(textposition="outside")
        fig_mes.update_layout(
            coloraxis_showscale=False,
            height=350,
            yaxis_range=[0, max(30, conv_mes["Tasa_Conversion"].max() * 1.18)],
        )
        st.plotly_chart(fig_mes, use_container_width=True)

        st.info(
            f"**Hallazgo accionable para el Gerente de E-commerce:** Con el umbral operativo en **{umbral_decision:.2f}**, "
            f"se activaría un incentivo comercial en el **{pct_intervenidas:.1f}%** ({total_intervenidas:,} sesiones) del segmento filtrado. "
            f"Los visitantes nuevos (`New_Visitor`) duplican prácticamente la tasa de conversión frente a recurrentes (`24,91%` vs. `13,93%` global), "
            f"y `PageValues` actúa como principal discriminador, permitiendo focalizar cupones sin erosionar el margen."
        )

# ------------------------------------------------------------------------------
# TAB 2: DESEMPEÑO DEL MODELO EN TEST (REQUISITO 9.2)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Evaluación Técnica en Conjunto de Prueba Reservado (n = 2.934)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("F1-score Positiva (Test)", "0,6667", delta="+0,0667 vs umbral 0,60")
    m2.metric("Recall Positiva (Test)", "0,7358", delta="+0,0858 vs umbral 0,65")
    m3.metric("Precisión Positiva (Test)", "0,6094", delta="60,9% alertas efectivas")
    m4.metric("ROC-AUC (Test)", "0,9172", delta="+0,0353 vs Línea Base")

    df_comp = pd.DataFrame(
        [
            {
                "Modelo": "Línea Base (Regresión Logística)",
                "Accuracy": 0.8858,
                "Precisión (+)": 0.7356,
                "Recall (+)": 0.4192,
                "F1-score (+)": 0.5341,
                "ROC-AUC": 0.8819,
                "Cumple Criterio (F1≥0,60 y Recall≥0,65)": "No (Recall insuficiente: 266 compras perdidas)",
            },
            {
                "Modelo": "Modelo Final (Random Forest, umbral=0,50)",
                "Accuracy": 0.8851,
                "Precisión (+)": 0.6094,
                "Recall (+)": 0.7358,
                "F1-score (+)": 0.6667,
                "ROC-AUC": 0.9172,
                "Cumple Criterio (F1≥0,60 y Recall≥0,65)": "Sí (Captura 337/458 compras con 8,72% FP)",
            },
        ]
    )
    st.dataframe(df_comp, use_container_width=True, hide_index=True)

    c_mc1, c_mc2 = st.columns(2)

    with c_mc1:
        z_rf = [[2260, 216], [121, 337]]
        fig_cm_rf = px.imshow(
            z_rf,
            text_auto=True,
            x=["Pred: Sin Compra (0)", "Pred: Con Compra (1)"],
            y=["Real: Sin Compra (0)", "Real: Con Compra (1)"],
            color_continuous_scale="Greens",
            title="Matriz de Confusión: Random Forest Final (Test)",
        )
        fig_cm_rf.update_layout(height=360, coloraxis_showscale=False)
        st.plotly_chart(fig_cm_rf, use_container_width=True)

    with c_mc2:
        z_lr = [[2407, 69], [266, 192]]
        fig_cm_lr = px.imshow(
            z_lr,
            text_auto=True,
            x=["Pred: Sin Compra (0)", "Pred: Con Compra (1)"],
            y=["Real: Sin Compra (0)", "Real: Con Compra (1)"],
            color_continuous_scale="Blues",
            title="Matriz de Confusión: Regresión Logística Base (Test)",
        )
        fig_cm_lr.update_layout(height=360, coloraxis_showscale=False)
        st.plotly_chart(fig_cm_lr, use_container_width=True)

    df_imp = pd.DataFrame(
        [
            {"Variable": "PageValues", "Importancia": 0.3420, "Origen": "Original UCI"},
            {"Variable": "ExitRates", "Importancia": 0.0685, "Origen": "Original UCI"},
            {"Variable": "ProductRelated_Duration", "Importancia": 0.0612, "Origen": "Original UCI"},
            {"Variable": "Indice_Retencion_Sesion (4°)", "Importancia": 0.0568, "Origen": "Ingeniería IA (Celda 9)"},
            {"Variable": "ProductRelated", "Importancia": 0.0541, "Origen": "Original UCI"},
            {"Variable": "Tiempo_Por_Pag_Producto (6°)", "Importancia": 0.0518, "Origen": "Ingeniería IA (Celda 9)"},
            {"Variable": "Proporcion_Pag_Producto (7°)", "Importancia": 0.0456, "Origen": "Ingeniería IA (Celda 9)"},
        ]
    ).sort_values("Importancia", ascending=True)

    fig_imp = px.bar(
        df_imp,
        x="Importancia",
        y="Variable",
        color="Origen",
        orientation="h",
        text=df_imp["Importancia"].map(lambda v: f"{v:.4f}"),
        color_discrete_map={
            "Original UCI": "#64748B",
            "Ingeniería IA (Celda 9)": "#1E3A8A",
        },
        title="Atributos Clave del Modelo (Destacando Top 7 de Ingeniería IA en Celda 12)",
    )
    fig_imp.update_traces(textposition="outside")
    fig_imp.update_layout(height=350, xaxis_range=[0, 0.40])
    st.plotly_chart(fig_imp, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 3: PREDICCIÓN INDIVIDUAL EN TIEMPO REAL (REQUISITOS 9.3 Y 9.4)
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Simulador de Sesión Activa (Predicción Individual)")
    st.caption(
        "Ingresa las métricas de navegación en curso. Los 3 indicadores derivados se calculan automáticamente."
    )

    with st.form("form_prediccion_individual"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**1. Profundidad de Navegación**")
            admin = st.number_input("Páginas Administrativas (Administrative)", min_value=0, max_value=50, value=2, step=1)
            admin_dur = st.number_input("Duración Admin. en seg (Administrative_Duration)", min_value=0.0, max_value=5000.0, value=45.0, step=5.0)
            info = st.number_input("Páginas Informativas (Informational)", min_value=0, max_value=50, value=0, step=1)
            info_dur = st.number_input("Duración Info. en seg (Informational_Duration)", min_value=0.0, max_value=5000.0, value=0.0, step=5.0)
            prod = st.number_input("Páginas de Producto (ProductRelated)", min_value=0, max_value=800, value=18, step=1)
            prod_dur = st.number_input("Duración Producto en seg (ProductRelated_Duration)", min_value=0.0, max_value=70000.0, value=620.0, step=10.0)

        with col2:
            st.markdown("**2. Calidad de Sesión y Valor**")
            bounce = st.slider("Tasa de Rebote (BounceRates)", min_value=0.0, max_value=1.0, value=0.01, step=0.005, format="%.3f")
            exit_r = st.slider("Tasa de Salida (ExitRates)", min_value=0.0, max_value=1.0, value=0.02, step=0.005, format="%.3f")
            page_val = st.number_input("Valor Promedio de Página (PageValues)", min_value=0.0, max_value=500.0, value=18.5, step=1.0)
            special_day = st.slider("Cercanía Fecha Especial (SpecialDay)", min_value=0.0, max_value=1.0, value=0.0, step=0.2)

        with col3:
            st.markdown("**3. Contexto Temporal y Técnico**")
            month = st.selectbox("Mes (Month)", options=MESES_VALIDOS, index=MESES_VALIDOS.index("Nov"))
            visitor_type = st.selectbox("Tipo de Visitante (VisitorType)", options=VISITANTES_VALIDOS, index=0)
            weekend = st.checkbox("¿Es Fin de Semana? (Weekend)", value=False)
            os_id = st.number_input("Sistema Operativo (OperatingSystems)", min_value=1, max_value=10, value=2, step=1)
            browser_id = st.number_input("Navegador (Browser)", min_value=1, max_value=15, value=2, step=1)
            region_id = st.number_input("Región (Region)", min_value=1, max_value=10, value=1, step=1)
            traffic_id = st.number_input("Tipo de Tráfico (TrafficType)", min_value=1, max_value=25, value=2, step=1)

        btn_predecir = st.form_submit_button("Evaluar Intención de Compra", type="primary", use_container_width=True)

    if btn_predecir:
        registro = pd.DataFrame(
            [
                {
                    "Administrative": admin,
                    "Administrative_Duration": admin_dur,
                    "Informational": info,
                    "Informational_Duration": info_dur,
                    "ProductRelated": prod,
                    "ProductRelated_Duration": prod_dur,
                    "BounceRates": bounce,
                    "ExitRates": exit_r,
                    "PageValues": page_val,
                    "SpecialDay": special_day,
                    "Month": month,
                    "OperatingSystems": os_id,
                    "Browser": browser_id,
                    "Region": region_id,
                    "TrafficType": traffic_id,
                    "VisitorType": visitor_type,
                    "Weekend": weekend,
                }
            ]
        )

        es_valido, lista_errores = validar_dataframe_entrada(registro)
        if not es_valido:
            for err in lista_errores:
                st.error(err)
        else:
            res = predecir_sesiones(registro, artefacto, umbral_decision)
            prob = float(res["Probabilidad_Compra"].iloc[0])
            pred = bool(res["Prediccion_Revenue"].iloc[0])
            retencion = float(res["Indice_Retencion_Sesion"].iloc[0])

            r_col1, r_col2 = st.columns([1.2, 1])
            with r_col1:
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number+delta",
                        value=prob * 100,
                        number={"suffix": "%", "font": {"size": 36}},
                        delta={"reference": umbral_decision * 100, "suffix": "% vs umbral"},
                        title={"text": "Probabilidad Predicha de Compra"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#059669" if pred else "#64748B"},
                            "steps": [
                                {"range": [0, umbral_decision * 100], "color": "#F1F5F9"},
                                {"range": [umbral_decision * 100, 100], "color": "#DCFCE7"},
                            ],
                            "threshold": {
                                "line": {"color": "#DC2626", "width": 3},
                                "thickness": 0.8,
                                "value": umbral_decision * 100,
                            },
                        },
                    )
                )
                fig_gauge.update_layout(height=290, margin=dict(t=45, b=10, l=25, r=25))
                st.plotly_chart(fig_gauge, use_container_width=True)

            with r_col2:
                st.markdown("### Decisión Operativa CRO")
                if pred:
                    st.success(
                        f"**ALTA INTENCIÓN DE COMPRA ({prob*100:.1f}%)**  \n"
                        f"Supera el umbral operativo (`{umbral_decision:.2f}`).  \n"
                        f"**Acción:** Activar cupón focalizado o envío gratuito antes del abandono."
                    )
                else:
                    st.warning(
                        f"**BAJA INTENCIÓN DE COMPRA ({prob*100:.1f}%)**  \n"
                        f"Inferior al umbral operativo (`{umbral_decision:.2f}`).  \n"
                        f"**Acción:** No otorgar descuento para proteger el margen operativo."
                    )
                st.caption(
                    f"Índice de Retención calculado automáticamente: **{retencion:.4f}** | "
                    f"PageValues ingresado: **{page_val:.2f}**"
                )

# ------------------------------------------------------------------------------
# TAB 4: PREDICCIÓN MASIVA VÍA CSV Y MANEJO DE ERRORES (REQUISITOS 9.3 Y 9.4)
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Evaluación por Lote (Carga CSV y Descarga de Resultados)")
    st.write(
        "Sube un archivo `.csv` con las 17 variables predictoras de sesión. "
        "El sistema validará estructura, tipos de dato, nulos y rangos antes de predecir."
    )

    plantilla_csv = df_datos[COLUMNAS_BASE].head(25).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Descargar CSV de Ejemplo (25 sesiones)",
        data=plantilla_csv,
        file_name="plantilla_sesiones_g18.csv",
        mime="text/csv",
    )

    archivo_csv = st.file_uploader(
        "Selecciona tu archivo CSV de sesiones:",
        type=["csv"],
        help="Debe contener las 17 columnas originales del dataset Online Shoppers.",
    )

    if archivo_csv is not None:
        df_subido = None
        for codificacion in ("utf-8", "latin-1"):
            try:
                archivo_csv.seek(0)
                df_tmp = pd.read_csv(archivo_csv)
                if df_tmp.shape[1] == 1:
                    archivo_csv.seek(0)
                    df_tmp = pd.read_csv(archivo_csv, sep=";")
                df_subido = df_tmp
                break
            except UnicodeDecodeError:
                continue
            except Exception as e:
                st.error(f"No se pudo leer el archivo CSV (verifica formato o codificación): {e}")
                df_subido = None
                break

        if df_subido is None:
            st.error("El archivo no es un CSV válido o tiene una codificación incompatible. Sube un archivo .csv en UTF-8.")
        else:
            valido, errores_csv = validar_dataframe_entrada(df_subido)
            if not valido:
                st.error("El archivo cargado presenta errores de validación y no puede procesarse:")
                for err in errores_csv:
                    st
