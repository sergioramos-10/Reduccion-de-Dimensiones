
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# CONFIGURACIÓN
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "raw" / "OnlineNewsPopularity.csv"

PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "resultados" / "tablas"
SLIDES = ROOT / "resultados" / "diapositivas"

for folder in [PROCESSED, TABLES, SLIDES]:
    folder.mkdir(parents=True, exist_ok=True)

TARGET = "shares"


# ==========================================
# FASE 1.2: RANKING Y PARTICIONES
# ==========================================

def generar_particiones():

    print("\n" + "=" * 60)
    print(" FASE 1.2: RANKING Y NIVELES DE PRESIÓN")
    print("=" * 60)

    df = pd.read_csv(DATA_FILE)
    df.columns = df.columns.str.strip()

    # Verificar variable objetivo
    if TARGET not in df.columns:
        raise ValueError("No existe la variable shares")

    if not pd.api.types.is_numeric_dtype(df[TARGET]):
        raise TypeError("shares debe ser numérica")

    # Conservar el identificador original
    df = df.reset_index(drop=True)
    df["id_original"] = df.index + 1

    # ======================================
    # 1. ORDENAMIENTO
    # ======================================

    # Mayor popularidad primero.
    # mergesort mantiene un orden estable en empates.
    ranking = df.sort_values(
        by=TARGET,
        ascending=False,
        kind="mergesort"
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "ranking",
        range(1, len(ranking) + 1)
    )

    n = len(ranking)

    mitad = n // 2
    cuarto = n // 4

    # ======================================
    # 2. GENERAR SUBCONJUNTOS
    # ======================================

    B2C = ranking.iloc[:mitad].copy()
    W2C = ranking.iloc[mitad:].copy()

    B4C = ranking.iloc[:cuarto].copy()
    W4C = ranking.iloc[-cuarto:].copy()

    subconjuntos = {
        "B2C": B2C,
        "W2C": W2C,
        "B4C": B4C,
        "W4C": W4C
    }

    # ======================================
    # 3. GUARDAR ARCHIVOS
    # ======================================

    ranking.to_csv(
        PROCESSED / "ranking_completo.csv",
        index=False
    )

    for nombre, datos in subconjuntos.items():

        datos.to_csv(
            PROCESSED / f"{nombre}.csv",
            index=False
        )

    # ======================================
    # 4. RESUMEN ESTADÍSTICO
    # ======================================

    filas = []

    for nombre, datos in subconjuntos.items():

        valores = datos[TARGET]

        filas.append({
            "Subconjunto": nombre,
            "Registros": len(datos),
            "Porcentaje": round(len(datos) / n * 100, 2),
            "Mínimo": valores.min(),
            "Máximo": valores.max(),
            "Media": round(valores.mean(), 2),
            "Mediana": round(valores.median(), 2),
            "Desviación": round(valores.std(), 2)
        })

    resumen = pd.DataFrame(filas)

    resumen.to_csv(
        TABLES / "resumen_particiones.csv",
        index=False
    )

    # ======================================
    # 5. MOSTRAR RESULTADOS
    # ======================================

    print("\nTOTAL DE REGISTROS:", n)

    print("\nRESUMEN DE LOS SUBCONJUNTOS")
    print(resumen.to_string(index=False))

    print("\nARCHIVOS GENERADOS:")
    print("- ranking_completo.csv")
    print("- B2C.csv")
    print("- W2C.csv")
    print("- B4C.csv")
    print("- W4C.csv")
    print("- resumen_particiones.csv")

    # ======================================
    # 6. GRÁFICO COMPARATIVO
    # ======================================

    nombres = resumen["Subconjunto"]
    cantidades = resumen["Registros"]

    fig, ax = plt.subplots(figsize=(10, 5))

    barras = ax.bar(
        nombres,
        cantidades,
        edgecolor="black"
    )

    ax.set_title(
        "Distribución de los niveles de presión",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_ylabel("Cantidad de noticias")
    ax.set_xlabel("Subconjuntos")

    ax.bar_label(barras, padding=4)

    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        SLIDES / "02_distribucion_particiones.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # 7. DIAPOSITIVA RESUMEN
    # ======================================

    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#F2F6FC")

    fig.text(
        0.5, 0.94,
        "FASE 1 · RANKING Y NIVELES DE PRESIÓN",
        ha="center",
        fontsize=22,
        fontweight="bold",
        color="#07366D"
    )

    fig.text(
        0.5, 0.89,
        "ONLINE NEWS POPULARITY · VARIABLE OBJETIVO: SHARES",
        ha="center",
        fontsize=13,
        color="#2875B8"
    )

    # Tabla de resultados
    ax1 = fig.add_axes([0.06, 0.49, 0.88, 0.31])
    ax1.axis("off")

    tabla = ax1.table(
        cellText=resumen.round(2).values,
        colLabels=resumen.columns,
        loc="center",
        cellLoc="center"
    )

    tabla.auto_set_font_size(False)
    tabla.set_fontsize(10)
    tabla.scale(1, 2)

    for (fila, columna), celda in tabla.get_celld().items():
        if fila == 0:
            celda.set_facecolor("#07366D")
            celda.set_text_props(
                color="white",
                weight="bold"
            )
        else:
            celda.set_facecolor(
                "#E5F1FF" if fila % 2 else "white"
            )

    # Gráfico de cantidades
    ax2 = fig.add_axes([0.12, 0.12, 0.76, 0.27])

    bars = ax2.bar(
        nombres,
        cantidades,
        color=["#168B68", "#397BB8", "#72B99B", "#8DB4D9"]
    )

    ax2.set_title(
        "Cantidad de registros por subconjunto",
        fontweight="bold"
    )

    ax2.set_ylabel("Número de noticias")
    ax2.grid(axis="y", alpha=0.2)
    ax2.bar_label(bars, padding=3)

    fig.savefig(
        SLIDES / "02_diapositiva_ranking_particiones.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nDIAPOSITIVA GENERADA CORRECTAMENTE.")
    print("Revisa la carpeta resultados/diapositivas/")


if __name__ == "__main__":
    generar_particiones()
