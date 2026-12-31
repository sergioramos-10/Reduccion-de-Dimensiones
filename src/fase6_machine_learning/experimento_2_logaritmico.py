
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

CARPETA = "resultados/metricas"
DIAPOSITIVAS = "resultados/diapositivas"

os.makedirs(CARPETA, exist_ok=True)
os.makedirs(DIAPOSITIVAS, exist_ok=True)

print("=" * 60)
print("EXPERIMENTO 2: TRANSFORMACIÓN LOGARÍTMICA")
print("=" * 60)

# =====================================================
# 2. CARGAR DATOS
# =====================================================

df = pd.read_csv(RUTA_DATA)
df.columns = df.columns.str.strip()

seleccion = pd.read_csv(RUTA_SELECCION)
variables = seleccion["Variable"].tolist()

X_completo = df.drop(
    columns=["shares", "url", "timedelta"],
    errors="ignore"
)

X_reducido = X_completo[variables]

# Transformación de la variable objetivo
y_original = df["shares"]
y_log = np.log1p(y_original)

print("Registros:", len(df))
print("Variables originales:", X_completo.shape[1])
print("Variables seleccionadas:", len(variables))
print("Transformación: log1p(shares)")

# =====================================================
# 3. DIVISIÓN DE DATOS
# =====================================================

X_train_full, X_test_full, y_train_log, y_test_log = train_test_split(
    X_completo,
    y_log,
    test_size=0.20,
    random_state=42
)

X_train_red = X_reducido.loc[X_train_full.index]
X_test_red = X_reducido.loc[X_test_full.index]

y_test_original = y_original.loc[y_test_log.index]

# =====================================================
# 4. ENTRENAMIENTO
# =====================================================

parametros = {
    "max_depth": [5, 10, 15, None],
    "min_samples_split": [2, 10, 20],
    "min_samples_leaf": [1, 5, 10]
}

def entrenar(X_train, y_train):
    busqueda = GridSearchCV(
        DecisionTreeRegressor(random_state=42),
        parametros,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    busqueda.fit(X_train, y_train)

    return busqueda.best_estimator_, busqueda.best_params_

print("\nEntrenando modelo con 58 variables...")
modelo_full, params_full = entrenar(
    X_train_full, y_train_log
)

print("\nEntrenando modelo con 11 variables...")
modelo_red, params_red = entrenar(
    X_train_red, y_train_log
)

# =====================================================
# 5. PREDICCIÓN Y RETORNO A ESCALA ORIGINAL
# =====================================================

pred_log_full = modelo_full.predict(X_test_full)
pred_log_red = modelo_red.predict(X_test_red)

# Revertir transformación logarítmica
pred_full = np.expm1(pred_log_full)
pred_red = np.expm1(pred_log_red)

# Evitar predicciones negativas
pred_full = np.maximum(pred_full, 0)
pred_red = np.maximum(pred_red, 0)

# =====================================================
# 6. EVALUACIÓN EN ESCALA ORIGINAL
# =====================================================

def evaluar(nombre, reales, predichos):
    return {
        "Modelo": nombre,
        "MAE": mean_absolute_error(reales, predichos),
        "RMSE": np.sqrt(mean_squared_error(reales, predichos)),
        "R2": r2_score(reales, predichos)
    }

resultados = pd.DataFrame([
    evaluar("58 variables - Log", y_test_original, pred_full),
    evaluar("11 variables - Log", y_test_original, pred_red)
])

print("\nRESULTADOS DEL EXPERIMENTO 2")
print(resultados.to_string(index=False))

print("\nMejores parámetros - 58 variables:")
print(params_full)

print("\nMejores parámetros - 11 variables:")
print(params_red)

# =====================================================
# 7. GUARDAR RESULTADOS
# =====================================================

resultados.to_csv(
    f"{CARPETA}/experimento_2_logaritmico.csv",
    index=False
)

pd.DataFrame({
    "Real": y_test_original,
    "Prediccion_58_Log": pred_full,
    "Prediccion_11_Log": pred_red
}).to_csv(
    f"{CARPETA}/predicciones_experimento_2.csv",
    index=True
)

# =====================================================
# 8. GRÁFICO COMPARATIVO
# =====================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, metrica in enumerate(["MAE", "RMSE", "R2"]):
    axes[i].bar(
        resultados["Modelo"],
        resultados[metrica]
    )
    axes[i].set_title(metrica)
    axes[i].tick_params(axis="x", rotation=25)
    axes[i].grid(axis="y", alpha=0.3)

fig.suptitle(
    "Experimento 2: modelos con transformación logarítmica",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig(
    f"{DIAPOSITIVAS}/experimento_2_logaritmico.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nEXPERIMENTO 2 COMPLETADO.")
print("Resultados guardados en:", CARPETA)
print("Gráfico guardado en:", DIAPOSITIVAS)
