# Predicción de Intención de Compra en E-commerce (CRISP-DM 1.0)
**Solemne III – Introducción a la Ciencia de Datos (USS) | Grupo 18 (`random_state = 18`)**  
**Autora:** Sofia Andrea Meneses Corvalán

## Descripción
Dashboard interactivo desarrollado en **Streamlit** y **Plotly** para predecir la intención de compra (`Revenue = True`) sobre el dataset *Online Shoppers Purchasing Intention* (UCI) mediante un clasificador **Random Forest** (`F1 = 0,6667`, `Recall = 0,7358`, `ROC-AUC = 0,9172` en Test).

## Estructura del repositorio
- `app.py`: Aplicación web interactiva (métricas, filtros, predicción individual y carga masiva CSV).
- `artefacto_modelo_g18.joblib`: Modelo entrenado serializado.
- `datos_exploracion_g18.csv`: Conjunto de datos de exploración del grupo.
- `SolemneIII (1).ipynb`: Cuaderno completo con las fases CRISP-DM (celdas 1 a 15).
- `requirements.txt`: Dependencias de Python.

## Ejecución local
```bash
pip install -r requirements.txt && streamlit run app.py
```# solemneIIIcienciadatos
