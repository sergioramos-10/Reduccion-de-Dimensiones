
# ============================================================
# FASE 6: VALIDACION DE LAS 11 VARIABLES INTEGRADAS
# IMN + JENSEN-SHANNON + MST
# Modelo: Decision Tree Regressor
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. RUTAS
# ============================================================

RAIZ = Path(__file__).resolve().parents[2]

DATASET = RAIZ / "data" / "raw" / "OnlineNewsPopularity.csv"

CARPETA_TABLAS = RAIZ / "resultados" / "metricas"
CARPETA_GRAFICOS = RAIZ / "resultados" / "diapositivas"

CARPETA_TABLAS.mkdir(parents=True, exist_ok=True)
CARPETA_GRAFICOS.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. VARIABLES SELECCIONADAS POR EL METODO INTEGRADO
# ============================================================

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


# ============================================================
# 3. CARGAR DATASET
# ============================================================

print("=" * 70)
print("FASE 6: VALIDACION DE SELECCION INTEGRADA")
print("=" * 70)

if not DATASET.exists():
    raise FileNotFoundError(
        f"No se encontro el dataset: {DATASET}"
    )

df = pd.read_csv(DATASET)

df.columns = df.columns.str.strip()

# Comprobar variables seleccionadas
faltantes = [
    variable for variable in VARIABLES_11
    if variable not in df.columns
]

if faltantes:
    raise ValueError(
        f"Estas variables no existen en el dataset: {faltantes}"
    )

if "shares" not in df.columns:
    raise ValueError("No se encontro la variable objetivo shares.")

# Preparar X e y
X_58 = df.drop(
    columns=["url", "timedelta", "shares"],
    errors="ignore"
)

# Conservar solamente predictores numericos
X_58 = X_58.select_dtypes(include=[np.number])

X_11 = X_58[VARIABLES_11].copy()

y = pd.to_numeric(
    df["shares"],
    errors="coerce"
)

# Eliminar filas con datos invalidos
datos = pd.concat(
    [X_58, y.rename("shares")],
    axis=1
).replace([np.inf, -np.inf], np.nan).dropna()

X_58 = datos[X_58.columns]
X_11 = datos[VARIABLES_11]
y = datos["shares"]

print("\nINFORMACION DEL DATASET")
print("Registros:", len(datos))
print("Variables originales:", X_58.shape[1])
print("Variables seleccionadas:", X_11.shape[1])
print("Variable objetivo: shares")


# ============================================================
# 4. DIVISION ENTRENAMIENTO Y PRUEBA
# ============================================================

# La misma particion se utiliza en los cuatro experimentos.
# Asi la comparacion es mas justa.

indices = np.arange(len(y))

idx_train, idx_test = train_test_split(
    indices,
    test_size=0.20,
    random_state=42
)

X58_train = X_58.iloc[idx_train]
X58_test = X_58.iloc[idx_test]

X11_train = X_11.iloc[idx_train]
X11_test = X_11.iloc[idx_test]

y_train = y.iloc[idx_train]
y_test = y.iloc[idx_test]

print("\nDIVISION DE DATOS")
print("Entrenamiento:", len(idx_train))
print("Prueba:", len(idx_test))


# ============================================================
# 5. CONFIGURACION DEL ARBOL DE DECISION
# ============================================================

parametros = {
    "max_depth": [3, 5, 7, 10],
    "min_samples_leaf": [5, 10, 20],
    "min_samples_split": [2, 10, 20]
}


# ============================================================
# 6. FUNCION DE ENTRENAMIENTO Y EVALUACION
# ============================================================

def entrenar_evaluar(
    nombre,
    X_train,
    X_test,
    y_train_real,
    y_test_real,
    transformar_log=False
):

    print("\n" + "-" * 60)
    print("ENTRENANDO:", nombre)
    print("-" * 60)

    # Transformacion del objetivo solamente en entrenamiento
    if transformar_log:

        y_train_modelo = np.log1p(y_train_real)

    else:

        y_train_modelo = y_train_real

    modelo_base = DecisionTreeRegressor(
        random_state=42
    )

    busqueda = GridSearchCV(
        estimator=modelo_base,
        param_grid=parametros,
        scoring="neg_mean_absolute_error",
        cv=5,
        n_jobs=-1,
        verbose=0
    )

    busqueda.fit(
        X_train,
        y_train_modelo
    )

    mejor_modelo = busqueda.best_estimator_

    predicciones_modelo = mejor_modelo.predict(X_test)

    # Regresar las predicciones a la escala original
    if transformar_log:

        predicciones = np.expm1(predicciones_modelo)

    else:

        predicciones = predicciones_modelo

    # Evitar predicciones negativas de popularidad
    predicciones = np.maximum(predicciones, 0)

    # Evaluar siempre en la escala original de shares
    mae = mean_absolute_error(
        y_test_real,
        predicciones
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test_real,
            predicciones
        )
    )

    r2 = r2_score(
        y_test_real,
        predicciones
    )

    resultados = {
        "Modelo": nombre,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Mejores_parametros": str(busqueda.best_params_)
    }

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 6))
    print("Mejores parametros:", busqueda.best_params_)

    predicciones_df = pd.DataFrame({
        "Real": y_test_real.to_numpy(),
        "Predicho": predicciones
    })

    return resultados, predicciones_df


# ============================================================
# 7. EXPERIMENTO 1: 58 VARIABLES, SHARES ORIGINAL
# ============================================================

resultado_58, pred_58 = entrenar_evaluar(
    nombre="58 variables - Original",
    X_train=X58_train,
    X_test=X58_test,
    y_train_real=y_train,
    y_test_real=y_test,
    transformar_log=False
)


# ============================================================
# 8. EXPERIMENTO 2: 11 VARIABLES, SHARES ORIGINAL
# ============================================================

resultado_11, pred_11 = entrenar_evaluar(
    nombre="11 variables integradas - Original",
    X_train=X11_train,
    X_test=X11_test,
    y_train_real=y_train,
    y_test_real=y_test,
    transformar_log=False
)


# ============================================================
# 9. EXPERIMENTO 3: 58 VARIABLES, LOG1P
# ============================================================

resultado_58_log, pred_58_log = entrenar_evaluar(
    nombre="58 variables - Log",
    X_train=X58_train,
    X_test=X58_test,
    y_train_real=y_train,
    y_test_real=y_test,
    transformar_log=True
)


# ============================================================
# 10. EXPERIMENTO 4: 11 VARIABLES, LOG1P
# ============================================================

resultado_11_log, pred_11_log = entrenar_evaluar(
    nombre="11 variables integradas - Log",
    X_train=X11_train,
    X_test=X11_test,
    y_train_real=y_train,
    y_test_real=y_test,
    transformar_log=True
)


# ============================================================
# 11. CONSOLIDAR RESULTADOS
# ============================================================

resultados = pd.DataFrame([
    resultado_58,
    resultado_11,
    resultado_58_log,
    resultado_11_log
])

print("\n" + "=" * 70)
print("COMPARACION FINAL DE LOS CUATRO EXPERIMENTOS")
print("=" * 70)

print(
    resultados[
        ["Modelo", "MAE", "RMSE", "R2"]
    ].to_string(index=False)
)

resultados.to_csv(
    CARPETA_TABLAS / "validacion_seleccion_integrada.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 12. GUARDAR PREDICCIONES
# ============================================================

pred_58.to_csv(
    CARPETA_TABLAS / "predicciones_58_integradas.csv",
    index=False,
    encoding="utf-8-sig"
)

pred_11.to_csv(
    CARPETA_TABLAS / "predicciones_11_integradas.csv",
    index=False,
    encoding="utf-8-sig"
)

pred_58_log.to_csv(
    CARPETA_TABLAS / "predicciones_58_log_integradas.csv",
    index=False,
    encoding="utf-8-sig"
)

pred_11_log.to_csv(
    CARPETA_TABLAS / "predicciones_11_log_integradas.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 13. GRAFICO COMPARATIVO DE MAE Y RMSE
# ============================================================

nombres = resultados["Modelo"].tolist()

posiciones = np.arange(len(nombres))
ancho = 0.36

plt.figure(figsize=(13, 7))

plt.bar(
    posiciones - ancho / 2,
    resultados["MAE"],
    width=ancho,
    label="MAE"
)

plt.bar(
    posiciones + ancho / 2,
    resultados["RMSE"],
    width=ancho,
    label="RMSE"
)

plt.xticks(
    posiciones,
    nombres,
    rotation=15,
    ha="right"
)

plt.title(
    "Comparacion del error de prediccion",
    fontsize=15,
    fontweight="bold"
)

plt.ylabel("Error en numero de shares")
plt.legend()
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    CARPETA_GRAFICOS / "validacion_integrada_MAE_RMSE.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 14. GRAFICO COMPARATIVO R2
# ============================================================

plt.figure(figsize=(12, 7))

plt.bar(
    nombres,
    resultados["R2"]
)

plt.axhline(
    0,
    color="red",
    linestyle="--",
    label="R2 = 0"
)

plt.title(
    "Comparacion del coeficiente de determinacion R2",
    fontsize=15,
    fontweight="bold"
)

plt.ylabel("R2")
plt.xticks(rotation=15, ha="right")
plt.legend()
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    CARPETA_GRAFICOS / "validacion_integrada_R2.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 15. GRAFICO DE PREDICCIONES: 11 VARIABLES
# ============================================================

muestra = pred_11.sample(
    n=min(150, len(pred_11)),
    random_state=42
).sort_values("Real")

plt.figure(figsize=(12, 7))

plt.plot(
    muestra["Real"].to_numpy(),
    label="Valores reales",
    marker="o",
    linestyle="",
    alpha=0.7
)

plt.plot(
    muestra["Predicho"].to_numpy(),
    label="Predicciones",
    marker="x",
    linestyle="",
    alpha=0.7
)

plt.title(
    "Predicciones del arbol con 11 variables integradas",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Observaciones de prueba")
plt.ylabel("Shares")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    CARPETA_GRAFICOS / "predicciones_11_variables_integradas.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 16. CONCLUSION AUTOMATICA
# ============================================================

mejor_mae = resultados.loc[
    resultados["MAE"].idxmin()
]

mejor_r2 = resultados.loc[
    resultados["R2"].idxmax()
]

print("\n" + "=" * 70)
print("RESUMEN DE VALIDACION")
print("=" * 70)

print(
    "Menor MAE:",
    mejor_mae["Modelo"],
    "-",
    round(mejor_mae["MAE"], 4)
)

print(
    "Mayor R2:",
    mejor_r2["Modelo"],
    "-",
    round(mejor_r2["R2"], 6)
)

print("\nTablas guardadas en:", CARPETA_TABLAS)
print("Graficos guardados en:", CARPETA_GRAFICOS)

print("\nFASE 6: VALIDACION INTEGRADA COMPLETADA.")
