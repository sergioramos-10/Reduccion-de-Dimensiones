
import networkx as nx
import pandas as pd
import numpy as np

from pathlib import Path

# ==========================================
# CONFIGURACIÓN
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

MST_DIR = ROOT / "resultados" / "arboles_mst"
TABLES = ROOT / "resultados" / "tablas"
SLIDES = ROOT / "resultados" / "diapositivas"

for folder in [TABLES, SLIDES]:
    folder.mkdir(parents=True, exist_ok=True)

SUBSETS = ["B2C", "W2C", "B4C", "W4C"]
ALGORITHMS = ["Prim", "Kruskal"]

# ==========================================
# 1. CARGAR LOS OCHO ÁRBOLES
# ==========================================

def cargar_arboles():

    arboles = {}

    for subset in SUBSETS:
        for algorithm in ALGORITHMS:

            path = (
                MST_DIR /
                f"MST_{algorithm}_{subset}.graphml"
            )

            if not path.exists():
                raise FileNotFoundError(
                    f"No se encontró: {path}"
                )

            G = nx.read_graphml(path)

            if not nx.is_tree(G):
                raise ValueError(
                    f"{algorithm}_{subset} no es un árbol"
                )

            arboles[f"{algorithm}_{subset}"] = G

    return arboles


# ==========================================
# 2. CALCULAR INDICADORES ESTRUCTURALES
# ==========================================

def calcular_indicadores(arboles):

    resultados = []

    for nombre, G in arboles.items():

        grados = dict(G.degree())

        intermediacion = nx.betweenness_centrality(
            G,
            normalized=True,
            weight=None
        )

        cercania = nx.closeness_centrality(G)

        for variable in G.nodes():

            resultados.append({
                "Arbol": nombre,
                "Variable": variable,
                "Grado": grados[variable],
                "Intermediacion": intermediacion[variable],
                "Cercania": cercania[variable]
            })

    return pd.DataFrame(resultados)


# ==========================================
# 3. CONSOLIDAR PRIM Y KRUSKAL
# ==========================================

def consolidar_por_escenario(df):

    # Promediar indicadores de Prim y Kruskal
    # dentro de cada escenario.
    df["Escenario"] = df["Arbol"].str.split("_").str[-1]

    consolidado = (
        df.groupby(["Escenario", "Variable"])
        [["Grado", "Intermediacion", "Cercania"]]
        .mean()
        .reset_index()
    )

    return consolidado


# ==========================================
# 4. ANALIZAR ESTABILIDAD
# ==========================================

def analizar_estabilidad(consolidado):

    resumen = (
        consolidado.groupby("Variable")
        .agg(
            Grado_medio=("Grado", "mean"),
            Grado_desviacion=("Grado", "std"),
            Intermediacion_media=("Intermediacion", "mean"),
            Cercania_media=("Cercania", "mean"),
            Escenarios_presentes=("Escenario", "nunique")
        )
        .reset_index()
    )

    # Rango de grado: menor variación indica
    # mayor estabilidad estructural.
    resumen["Grado_desviacion"] = (
        resumen["Grado_desviacion"].fillna(0)
    )

    # Normalizar indicadores para que sean comparables.
    columnas = [
        "Grado_medio",
        "Intermediacion_media",
        "Cercania_media"
    ]

    for col in columnas:
        minimo = resumen[col].min()
        maximo = resumen[col].max()

        if maximo > minimo:
            resumen[col + "_norm"] = (
                (resumen[col] - minimo) /
                (maximo - minimo)
            )
        else:
            resumen[col + "_norm"] = 0.0

    # Estabilidad de presencia en los cuatro escenarios.
    resumen["Estabilidad"] = (
        resumen["Escenarios_presentes"] / 4
    )

    # Puntuación estructural:
    # 40% grado, 35% intermediación,
    # 15% cercanía, 10% estabilidad.
    resumen["Puntuacion"] = (
        0.40 * resumen["Grado_medio_norm"] +
        0.35 * resumen["Intermediacion_media_norm"] +
        0.15 * resumen["Cercania_media_norm"] +
        0.10 * resumen["Estabilidad"]
    )

    resumen = resumen.sort_values(
        "Puntuacion",
        ascending=False
    ).reset_index(drop=True)

    resumen["Ranking"] = range(1, len(resumen) + 1)

    return resumen


# ==========================================
# 5. SELECCIONAR LAS 11 VARIABLES
# ==========================================

def seleccionar_variables(resumen):

    seleccion = resumen.head(11).copy()

    seleccion["Seleccionada"] = True

    seleccion.to_csv(
        TABLES / "variables_seleccionadas.csv",
        index=False
    )

    return seleccion


# ==========================================
# 6. EJECUTAR FASE 5
# ==========================================

def ejecutar_fase5():

    print("\n" + "=" * 65)
    print(" FASE 5: ANÁLISIS DE SENSIBILIDAD")
    print("=" * 65)

    arboles = cargar_arboles()

    df = calcular_indicadores(arboles)

    df.to_csv(
        TABLES / "indicadores_por_arbol.csv",
        index=False
    )

    consolidado = consolidar_por_escenario(df)

    consolidado.to_csv(
        TABLES / "indicadores_por_escenario.csv",
        index=False
    )

    resumen = analizar_estabilidad(consolidado)

    resumen.to_csv(
        TABLES / "ranking_sensibilidad.csv",
        index=False
    )

    seleccion = seleccionar_variables(resumen)

    print("\nTOP 15 VARIABLES POR PUNTUACIÓN ESTRUCTURAL")
    print(
        resumen[
            [
                "Ranking",
                "Variable",
                "Grado_medio",
                "Intermediacion_media",
                "Estabilidad",
                "Puntuacion"
            ]
        ].head(15).round(4).to_string(index=False)
    )

    print("\n11 VARIABLES SELECCIONADAS")
    print(
        seleccion[
            ["Ranking", "Variable", "Puntuacion"]
        ].round(4).to_string(index=False)
    )

    print("\nFASE 5 COMPLETADA.")
    print("Revisa resultados/tablas/")


if __name__ == "__main__":
    ejecutar_fase5()
