
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =====================================================
# 1. CONFIGURACIÓN
# =====================================================

RUTA_DATA = "data/raw/OnlineNewsPopularity.csv"
RUTA_SELECCION = "resultados/tablas/variables_seleccionadas.csv"

CARPETA_RESULTADOS = "resultados/metricas"
CARPETA_DIAPOSITIVAS = "resultados/diapositivas"

os.makedirs(CARPETA_RESULTADOS, exist_ok=True)
os.makedirs(CARPETA_DIAPOSITIVAS, exist_ok=True)

print("=" * 60)
print("FASE 6: VALIDACIÓN MEDIANTE MACHINE LEARNING")
print("=" * 60)

# =====================================================
# 2. CARGAR DATASET Y VARIABLES SELECCIONADAS
# =====================================================

df = pd.read_csv(RUTA_DATA)
df.columns = df.columns.str.strip()

seleccion = pd.read_csv(RUTA_SELECCION)
variables = seleccion["Variable"].tolist()

# Eliminar identificadores y variable objetivo
X_completo = df.drop(
    columns=["shares", "url", "timedelta"],
    errors="ignore"
)

X_reducido = X_completo[variables]
y = df["shares"]

print("\nRegistros:", len(df))
print("Variables originales:", X_completo.shape[1])
print("Variables seleccionadas:", len(variables))

# =====================================================
# 3. DIVISIÓN 80% ENTRENAMIENTO Y 20% PRUEBA
# =====================================================

X_train_full, X_test_full, y_train, y_test = train_test_split(
    X_completo, y,
    test_size=0.20,
    random_state=42
)

X_train_red = X_reducido.loc[X_train_full.index]
X_test_red = X_reducido.loc[X_test_full.index]

# =====================================================
# 4. ENTRENAMIENTO Y AJUSTE DEL ÁRBOL
# =====================================================

parametros = {
    "max_depth": [5, 10, 15, None],
    "min_samples_split": [2, 10, 20],
    "min_samples_leaf": [1, 5, 10]
}

def entrenar_modelo(X_train, y_train):
    modelo = GridSearchCV(
        DecisionTreeRegressor(random_state=42),
        parametros,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    modelo.fit(X_train, y_train)
    return modelo.best_estimator_, modelo.best_params_

print("\nEntrenando modelo con 58 variables...")
modelo_completo, parametros_completos = entrenar_modelo(
    X_train_full, y_train
)

print("\nEntrenando modelo con 11 variables...")
modelo_reducido, parametros_reducidos = entrenar_modelo(
    X_train_red, y_train
)

# =====================================================
# 5. EVALUACIÓN
# =====================================================

def evaluar(nombre, modelo, X_test):
    predicciones = modelo.predict(X_test)

    mae = mean_absolute_error(y_test, predicciones)
    rmse = np.sqrt(mean_squared_error(y_test, predicciones))
    r2 = r2_score(y_test, predicciones)

    return {
        "Modelo": nombre,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }, predicciones

resultado_full, pred_full = evaluar(
    "Árbol con 58 variables",
    modelo_completo,
    X_test_full
)

resultado_red, pred_red = evaluar(
    "Árbol con 11 variables",
    modelo_reducido,
    X_test_red
)

resultados = pd.DataFrame([resultado_full, resultado_red])

print("\nRESULTADOS DE EVALUACIÓN")
print(resultados.to_string(index=False))

print("\nMejores parámetros, 58 variables:")
print(parametros_completos)

print("\nMejores parámetros, 11 variables:")
print(parametros_reducidos)

# =====================================================
# 6. GUARDAR RESULTADOS
# =====================================================

resultados.to_csv(
    f"{CARPETA_RESULTADOS}/comparacion_modelos.csv",
    index=False
)

pd.DataFrame({
    "Real": y_test,
    "Prediccion_58": pred_full,
    "Prediccion_11": pred_red
}).to_csv(
    f"{CARPETA_RESULTADOS}/predicciones.csv",
    index=True
)

# =====================================================
# 7. GRÁFICO COMPARATIVO
# =====================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

metricas = ["MAE", "RMSE", "R2"]

for i, metrica in enumerate(metricas):
    axes[i].bar(
        resultados["Modelo"],
        resultados[metrica]
    )
    axes[i].set_title(metrica)
    axes[i].tick_params(axis="x", rotation=25)
    axes[i].grid(axis="y", alpha=0.3)

fig.suptitle(
    "Comparación: 58 variables frente a 11 variables",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig(
    f"{CARPETA_DIAPOSITIVAS}/comparacion_machine_learning.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# =====================================================
# 8. GRÁFICO DE PREDICCIONES
# =====================================================

plt.figure(figsize=(8, 6))

limite = max(y_test.max(), pred_red.max())

plt.scatter(y_test, pred_red, alpha=0.35)
plt.plot([0, limite], [0, limite], "r--")

plt.xlabel("Popularidad real (shares)")
plt.ylabel("Popularidad predicha")
plt.title("Predicción con las 11 variables seleccionadas")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    f"{CARPETA_DIAPOSITIVAS}/predicciones_11_variables.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nFASE 6 COMPLETADA.")
print("Revisa resultados/metricas/")
print("Revisa resultados/diapositivas/")
