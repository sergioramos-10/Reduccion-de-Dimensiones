
# ============================================================
# EXPERIMENTO BASELINE: COMPARACION DE MODELOS
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

RAIZ = Path(__file__).resolve().parents[2]

DATASET = RAIZ / "data" / "raw" / "OnlineNewsPopularity.csv"
TABLAS = RAIZ / "resultados" / "metricas"

TABLAS.mkdir(parents=True, exist_ok=True)

VARIABLES_11 = [
    "data_channel_is_world",
    "global_rate_positive_words",
    "LDA_02",
    "data_channel_is_bus",
    "data_channel_is_entertainment",
    "data_channel_is_socmed",
    "data_channel_is_tech",
    "num_imgs",
    "LDA_00",
    "num_hrefs",
    "global_subjectivity"
]

# ------------------------------------------------------------
# 1. CARGAR DATOS
# ------------------------------------------------------------

df = pd.read_csv(DATASET)
df.columns = df.columns.str.strip()

X58 = df.drop(
    columns=["url", "timedelta", "shares"],
    errors="ignore"
).select_dtypes(include=[np.number])

X11 = X58[VARIABLES_11].copy()
y = pd.to_numeric(df["shares"], errors="coerce")

datos = pd.concat(
    [X58, y.rename("shares")],
    axis=1
).replace([np.inf, -np.inf], np.nan).dropna()

X58 = datos[X58.columns]
X11 = datos[VARIABLES_11]
y = datos["shares"]

# ------------------------------------------------------------
# 2. MISMA PARTICION PARA TODOS LOS MODELOS
# ------------------------------------------------------------

indices = np.arange(len(y))

idx_train, idx_test = train_test_split(
    indices,
    test_size=0.20,
    random_state=42
)

X58_train, X58_test = X58.iloc[idx_train], X58.iloc[idx_test]
X11_train, X11_test = X11.iloc[idx_train], X11.iloc[idx_test]

y_train, y_test = y.iloc[idx_train], y.iloc[idx_test]

# ------------------------------------------------------------
# 3. FUNCION DE EVALUACION
# ------------------------------------------------------------

resultados = []

def evaluar(nombre, modelo, X_train, X_test):

    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    pred = np.maximum(pred, 0)

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    resultados.append({
        "Modelo": nombre,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"\n{nombre}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.6f}")


# ------------------------------------------------------------
# 4. BASELINE: PREDICCION DE LA MEDIA
# ------------------------------------------------------------

dummy = DummyRegressor(strategy="mean")

evaluar(
    "Baseline - Media",
    dummy,
    X58_train,
    X58_test
)

# ------------------------------------------------------------
# 5. ARBOL CON 58 VARIABLES
# ------------------------------------------------------------

parametros = {
    "max_depth": [3, 5, 7, 10],
    "min_samples_leaf": [5, 10, 20],
    "min_samples_split": [2, 10, 20]
}

busqueda_58 = GridSearchCV(
    DecisionTreeRegressor(random_state=42),
    parametros,
    scoring="neg_mean_absolute_error",
    cv=5,
    n_jobs=-1
)

busqueda_58.fit(X58_train, y_train)

evaluar(
    "Arbol - 58 variables",
    busqueda_58.best_estimator_,
    X58_train,
    X58_test
)

# ------------------------------------------------------------
# 6. ARBOL CON 11 VARIABLES
# ------------------------------------------------------------

busqueda_11 = GridSearchCV(
    DecisionTreeRegressor(random_state=42),
    parametros,
    scoring="neg_mean_absolute_error",
    cv=5,
    n_jobs=-1
)

busqueda_11.fit(X11_train, y_train)

evaluar(
    "Arbol - 11 variables",
    busqueda_11.best_estimator_,
    X11_train,
    X11_test
)

# ------------------------------------------------------------
# 7. RESULTADOS
# ------------------------------------------------------------

tabla = pd.DataFrame(resultados)

print("\n" + "=" * 65)
print("COMPARACION BASELINE Y ARBOLES")
print("=" * 65)

print(tabla.to_string(index=False))

tabla.to_csv(
    TABLAS / "comparacion_baseline.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nArchivo guardado en:", TABLAS)
print("EXPERIMENTO BASELINE COMPLETADO.")
