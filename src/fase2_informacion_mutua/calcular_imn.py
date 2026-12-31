
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import normalized_mutual_info_score

# ==========================================
# CONFIGURACIÓN
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "raw" / "OnlineNewsPopularity.csv"
PROCESSED = ROOT / "data" / "processed"
MATRICES = ROOT / "resultados" / "matrices"
SLIDES = ROOT / "resultados" / "diapositivas"
TABLES = ROOT / "resultados" / "tablas"

for folder in [MATRICES, SLIDES, TABLES]:
    folder.mkdir(parents=True, exist_ok=True)

TARGET = "shares"
EXCLUDED = ["url", "timedelta", TARGET]

SUBSETS = ["B2C", "W2C", "B4C", "W4C"]
N_BINS = 10


# ==========================================
# 1. DISCRETIZACIÓN COMÚN
# ==========================================

def discretizar_variables(X):

    X_disc = pd.DataFrame(index=X.index)

    for col in X.columns:

        serie = X[col]

        # Las variables binarias conservan sus valores
        if serie.nunique() <= 2:
            X_disc[col] = serie.astype(int)

        # Las variables constantes no aportan información
        elif serie.nunique() == 1:
            X_disc[col] = 0

        # Las continuas se discretizan en cuantiles
        else:
            codigos = pd.qcut(
                serie,
                q=N_BINS,
                labels=False,
                duplicates="drop"
            )

            X_disc[col] = codigos.astype(int)

    return X_disc


# ==========================================
# 2. CÁLCULO DE LA MATRIZ IMN
# ==========================================

def calcular_matriz_imn(datos):

    columnas = datos.columns
    cantidad = len(columnas)

    matriz = pd.DataFrame(
        np.zeros((cantidad, cantidad)),
        index=columnas,
        columns=columnas
    )

    for i in range(cantidad):

        for j in range(i, cantidad):

            x = datos.iloc[:, i]
            y = datos.iloc[:, j]

            if i == j:
                valor = 1.0

            elif x.nunique() <= 1 or y.nunique() <= 1:
                valor = 0.0

            else:
                valor = normalized_mutual_info_score(
                    x,
                    y,
                    average_method="geometric"
                )

            matriz.iloc[i, j] = valor
            matriz.iloc[j, i] = valor

    return matriz


# ==========================================
# 3. EJECUCIÓN DE LOS CUATRO ESCENARIOS
# ==========================================

def ejecutar_fase2():

    print("\n" + "=" * 60)
    print(" FASE 2: INFORMACIÓN MUTUA NORMALIZADA")
    print("=" * 60)

    df = pd.read_csv(DATA_FILE)
    df.columns = df.columns.str.strip()

    # Recuperar las 58 variables predictoras
    X = df.drop(
        columns=[c for c in EXCLUDED if c in df.columns]
    )

    if not all(pd.api.types.is_numeric_dtype(X[c]) for c in X):
        raise TypeError("Todas las variables predictoras deben ser numéricas")

    print("\nVariables predictoras:", X.shape[1])

    # Discretizar una sola vez para mantener
    # los mismos intervalos en los cuatro escenarios.
    X_disc = discretizar_variables(X)

    resumen = []

    for nombre in SUBSETS:

        print("\nCalculando:", nombre)

        archivo = PROCESSED / f"{nombre}.csv"
        subconjunto = pd.read_csv(archivo)

        # id_original permite recuperar exactamente
        # las filas del dataset original.
        indices = subconjunto["id_original"].astype(int) - 1

        datos = X_disc.iloc[indices.to_numpy()].reset_index(drop=True)

        matriz = calcular_matriz_imn(datos)

        # Guardar matriz
        matriz.to_csv(
            MATRICES / f"IMN_{nombre}.csv"
        )

        # Media de relaciones entre pares distintos
        valores = matriz.to_numpy()
        mascara = np.triu(
            np.ones(valores.shape, dtype=bool),
            k=1
        )

        media_imn = valores[mascara].mean()

        resumen.append({
            "Subconjunto": nombre,
            "Registros": len(datos),
            "Variables": datos.shape[1],
            "IMN_media": media_imn
        })

        # ==================================
        # 4. MAPA DE CALOR
        # ==================================

        plt.figure(figsize=(16, 13))

        sns.heatmap(
            matriz,
            cmap="YlGnBu",
            vmin=0,
            vmax=1,
            square=True,
            xticklabels=True,
            yticklabels=True
        )

        plt.title(
            f"Matriz de Información Mutua Normalizada - {nombre}",
            fontsize=15,
            fontweight="bold"
        )

        plt.xticks(rotation=90, fontsize=6)
        plt.yticks(fontsize=6)
        plt.tight_layout()

        plt.savefig(
            SLIDES / f"IMN_{nombre}_heatmap.png",
            dpi=250
        )

        plt.close()

        print("Matriz guardada:", nombre)
        print("IMN media:", round(media_imn, 4))

    # ======================================
    # 5. RESUMEN COMPARATIVO
    # ======================================

    resumen_df = pd.DataFrame(resumen)

    resumen_df.to_csv(
        TABLES / "comparacion_IMN.csv",
        index=False
    )

    print("\nRESUMEN COMPARATIVO")
    print(resumen_df.to_string(index=False))

    # ======================================
    # 6. GRÁFICO COMPARATIVO
    # ======================================

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=resumen_df,
        x="Subconjunto",
        y="IMN_media"
    )

    plt.title(
        "Comparación de IMN media entre subconjuntos",
        fontsize=14,
        fontweight="bold"
    )

    plt.ylabel("Promedio de IMN")
    plt.xlabel("Subconjuntos")
    plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        SLIDES / "comparacion_IMN_subconjuntos.png",
        dpi=300
    )

    plt.close()

    print("\nFASE 2 COMPLETADA.")
    print("Revisa resultados/matrices/")
    print("Revisa resultados/diapositivas/")


if __name__ == "__main__":
    ejecutar_fase2()
