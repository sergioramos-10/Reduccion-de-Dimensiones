
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# CONFIGURACIÓN DEL PROYECTO
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "raw" / "OnlineNewsPopularity.csv"

PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "resultados"

TABLES = RESULTS / "tablas"
SLIDES = RESULTS / "diapositivas"

for folder in [PROCESSED, TABLES, SLIDES]:
    folder.mkdir(parents=True, exist_ok=True)

TARGET = "shares"

# ==========================================
# FASE 1: CARGA DEL DATASET
# ==========================================

def preparar_datos():

    print("\n" + "=" * 55)
    print(" FASE 1: PREPARACIÓN DEL DATASET")
    print("=" * 55)

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    # Limpiar espacios de los nombres
    df.columns = df.columns.str.strip()

    # ======================================
    # 1. INFORMACIÓN GENERAL
    # ======================================

    print("\n1. INFORMACIÓN GENERAL")

    print("Registros:", df.shape[0])
    print("Columnas originales:", df.shape[1])

    if TARGET not in df.columns:
        raise ValueError("No existe la columna shares")

    # ======================================
    # 2. REVISIÓN DE CALIDAD
    # ======================================

    print("\n2. CALIDAD DE LOS DATOS")

    print("Valores nulos:", df.isnull().sum().sum())
    print("Filas duplicadas:", df.duplicated().sum())

    print("\nTipos de datos:")
    print(df.dtypes.value_counts())

    # ======================================
    # 3. SEPARACIÓN DE VARIABLES
    # ======================================

    print("\n3. SELECCIÓN INICIAL DE VARIABLES")

    columnas_excluir = [
        TARGET,
        "url",
        "timedelta"
    ]

    X = df.drop(
        columns=[
            c for c in columnas_excluir
            if c in df.columns
        ]
    )

    y = df[TARGET]

    print("Variables predictoras:", X.shape[1])
    print("Variable objetivo:", TARGET)

    # ======================================
    # 4. ESTADÍSTICAS DE SHARES
    # ======================================

    print("\n4. ESTADÍSTICAS DE LA VARIABLE OBJETIVO")

    print(y.describe())

    # ======================================
    # 5. GUARDAR INFORMACIÓN
    # ======================================

    X.to_csv(
        PROCESSED / "variables_predictoras.csv",
        index=False
    )

    y.to_csv(
        PROCESSED / "variable_objetivo.csv",
        index=False
    )

    df.describe().T.to_csv(
        TABLES / "estadisticas_generales.csv"
    )

    # ======================================
    # 6. GRÁFICO DE DISTRIBUCIÓN
    # ======================================

    plt.figure(figsize=(12, 6))

    plt.hist(
        y,
        bins=60,
        edgecolor="black",
        alpha=0.8
    )

    plt.title(
        "Distribución de la popularidad de las noticias"
    )

    plt.xlabel("Número de veces compartida (shares)")
    plt.ylabel("Cantidad de noticias")

    plt.grid(alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        SLIDES / "01_distribucion_shares.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # 7. RESUMEN FINAL
    # ======================================

    resumen = pd.DataFrame({
        "Indicador": [
            "Registros",
            "Columnas originales",
            "Variables predictoras",
            "Valores nulos",
            "Filas duplicadas",
            "Variable objetivo"
        ],
        "Resultado": [
            df.shape[0],
            df.shape[1],
            X.shape[1],
            df.isnull().sum().sum(),
            df.duplicated().sum(),
            TARGET
        ]
    })

    resumen.to_csv(
        TABLES / "resumen_fase1.csv",
        index=False
    )

    print("\n" + "=" * 55)
    print(" FASE 1: REVISIÓN COMPLETADA")
    print("=" * 55)

    print(resumen.to_string(index=False))

    print("\nArchivos guardados correctamente.")


if __name__ == "__main__":
    preparar_datos()
