
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from pathlib import Path
from itertools import combinations

# ==========================================
# CONFIGURACIÓN
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

MATRICES = ROOT / "resultados" / "matrices"
GRAPH_DIR = ROOT / "resultados" / "grafos"
TABLES = ROOT / "resultados" / "tablas"
SLIDES = ROOT / "resultados" / "diapositivas"

for folder in [GRAPH_DIR, TABLES, SLIDES]:
    folder.mkdir(parents=True, exist_ok=True)

SUBSETS = ["B2C", "W2C", "B4C", "W4C"]


# ==========================================
# FASE 3: CONSTRUCCIÓN DE GRAFOS
# ==========================================

def construir_grafo(nombre):

    archivo = MATRICES / f"IMN_{nombre}.csv"

    if not archivo.exists():
        raise FileNotFoundError(f"No existe: {archivo}")

    matriz = pd.read_csv(archivo, index_col=0)

    # Comprobar que la matriz sea cuadrada
    if matriz.shape[0] != matriz.shape[1]:
        raise ValueError("La matriz IMN no es cuadrada")

    if not np.allclose(matriz.values, matriz.values.T):
        raise ValueError("La matriz IMN no es simétrica")

    G = nx.Graph(nombre=nombre)

    variables = matriz.columns.tolist()

    # Crear nodos
    for variable in variables:
        G.add_node(variable)

    # Crear las 1 653 aristas
    for variable_a, variable_b in combinations(variables, 2):

        imn = float(matriz.loc[variable_a, variable_b])

        # Distancia inversa a la información mutua
        distancia = 1.0 - imn

        G.add_edge(
            variable_a,
            variable_b,
            imn=imn,
            weight=distancia
        )

    return G


# ==========================================
# EJECUTAR LOS CUATRO GRAFOS
# ==========================================

def ejecutar_fase3():

    print("\n" + "=" * 60)
    print(" FASE 3: CONSTRUCCIÓN DE GRAFOS")
    print("=" * 60)

    resumen = []

    for nombre in SUBSETS:

        print(f"\nConstruyendo grafo {nombre}...")

        G = construir_grafo(nombre)

        # Guardar grafo completo
        nx.write_graphml(
            G,
            GRAPH_DIR / f"Grafo_{nombre}.graphml"
        )

        # Exportar todas las aristas
        aristas = []

        for u, v, datos in G.edges(data=True):

            aristas.append({
                "Variable_1": u,
                "Variable_2": v,
                "IMN": datos["imn"],
                "Distancia": datos["weight"]
            })

        df_aristas = pd.DataFrame(aristas)

        df_aristas.to_csv(
            GRAPH_DIR / f"Aristas_{nombre}.csv",
            index=False
        )

        # Ordenar relaciones más fuertes
        top = df_aristas.sort_values(
            "IMN",
            ascending=False
        )

        top.to_csv(
            TABLES / f"Relaciones_fuertes_{nombre}.csv",
            index=False
        )

        # Resumen
        resumen.append({
            "Subconjunto": nombre,
            "Nodos": G.number_of_nodes(),
            "Aristas": G.number_of_edges(),
            "IMN_maxima": df_aristas["IMN"].max(),
            "IMN_minima": df_aristas["IMN"].min(),
            "IMN_media": df_aristas["IMN"].mean()
        })

        # ==================================
        # VISUALIZACIÓN LEGIBLE
        # ==================================

        # Mostrar únicamente el 5 % de relaciones
        # más fuertes en la imagen.
        # El grafo completo se conserva para el MST.

        limite = top["IMN"].quantile(0.95)

        G_visual = nx.Graph()
        G_visual.add_nodes_from(G.nodes(data=True))

        for _, fila in top.iterrows():

            if fila["IMN"] >= limite:

                G_visual.add_edge(
                    fila["Variable_1"],
                    fila["Variable_2"],
                    weight=fila["IMN"]
                )

        plt.figure(figsize=(16, 12))

        posiciones = nx.spring_layout(
            G_visual,
            seed=42,
            k=0.8,
            iterations=100
        )

        nx.draw_networkx_nodes(
            G_visual,
            posiciones,
            node_size=450,
            node_color="#8EC5E8",
            edgecolors="#174A70"
        )

        nx.draw_networkx_edges(
            G_visual,
            posiciones,
            width=1.2,
            alpha=0.45,
            edge_color="#2878A8"
        )

        nx.draw_networkx_labels(
            G_visual,
            posiciones,
            font_size=6
        )

        plt.title(
            f"Grafo de relaciones IMN - {nombre}\n"
            "Visualización del 5 % de relaciones más fuertes",
            fontsize=16,
            fontweight="bold"
        )

        plt.axis("off")
        plt.tight_layout()

        plt.savefig(
            SLIDES / f"Grafo_{nombre}.png",
            dpi=250
        )

        plt.close()

        print("Nodos:", G.number_of_nodes())
        print("Aristas:", G.number_of_edges())
        print("IMN máxima:", round(top["IMN"].max(), 5))
        print("\nCinco relaciones más fuertes:")
        print(top.head(5).to_string(index=False))

    # ======================================
    # RESUMEN FINAL
    # ======================================

    resumen_df = pd.DataFrame(resumen)

    resumen_df.to_csv(
        TABLES / "resumen_grafos.csv",
        index=False
    )

    print("\nRESUMEN DE LOS CUATRO GRAFOS")
    print(resumen_df.to_string(index=False))

    print("\nFASE 3 COMPLETADA.")
    print("Revisa resultados/grafos/")
    print("Revisa resultados/diapositivas/")


if __name__ == "__main__":
    ejecutar_fase3()
