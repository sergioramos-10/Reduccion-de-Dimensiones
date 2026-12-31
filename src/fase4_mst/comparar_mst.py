
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# ==========================================
# CONFIGURACIÓN
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

GRAPH_DIR = ROOT / "resultados" / "grafos"
MST_DIR = ROOT / "resultados" / "arboles_mst"
TABLES = ROOT / "resultados" / "tablas"
SLIDES = ROOT / "resultados" / "diapositivas"

for folder in [MST_DIR, TABLES, SLIDES]:
    folder.mkdir(parents=True, exist_ok=True)

SUBSETS = ["B2C", "W2C", "B4C", "W4C"]


# ==========================================
# 1. EJECUTAR PRIM Y KRUSKAL
# ==========================================

def calcular_mst(nombre):

    archivo = GRAPH_DIR / f"Grafo_{nombre}.graphml"

    if not archivo.exists():
        raise FileNotFoundError(
            f"No se encontró {archivo}. Ejecuta primero la Fase 3."
        )

    G = nx.read_graphml(archivo)

    # Comprobar que el grafo sea conectado
    if not nx.is_connected(G):
        raise ValueError(
            f"El grafo {nombre} no está conectado."
        )

    # Árbol de expansión mínima con Prim
    mst_prim = nx.minimum_spanning_tree(
        G,
        algorithm="prim",
        weight="weight"
    )

    # Árbol de expansión mínima con Kruskal
    mst_kruskal = nx.minimum_spanning_tree(
        G,
        algorithm="kruskal",
        weight="weight"
    )

    return G, mst_prim, mst_kruskal


# ==========================================
# 2. EXTRAER LAS ARISTAS DEL MST
# ==========================================

def extraer_aristas(mst, algoritmo, nombre):

    filas = []

    for u, v, datos in mst.edges(data=True):

        filas.append({
            "Subconjunto": nombre,
            "Algoritmo": algoritmo,
            "Variable_1": u,
            "Variable_2": v,
            "IMN": datos.get("imn", 1 - datos["weight"]),
            "Distancia": datos["weight"]
        })

    return pd.DataFrame(filas)


# ==========================================
# 3. VISUALIZAR LOS ÁRBOLES
# ==========================================

def dibujar_mst(mst, nombre, algoritmo):

    plt.figure(figsize=(17, 12))

    posiciones = nx.spring_layout(
        mst,
        seed=42,
        weight="weight",
        iterations=200
    )

    nx.draw_networkx_nodes(
        mst,
        posiciones,
        node_size=600,
        node_color="#8EC5E8",
        edgecolors="#174A70"
    )

    nx.draw_networkx_edges(
        mst,
        posiciones,
        width=1.7,
        edge_color="#2878A8"
    )

    nx.draw_networkx_labels(
        mst,
        posiciones,
        font_size=7,
        font_weight="bold"
    )

    peso_total = mst.size(weight="weight")

    plt.title(
        f"MST - {algoritmo} - {nombre}\n"
        f"58 nodos | 57 aristas | Peso total: {peso_total:.4f}",
        fontsize=15,
        fontweight="bold"
    )

    plt.axis("off")
    plt.tight_layout()

    archivo = SLIDES / f"MST_{algoritmo}_{nombre}.png"

    plt.savefig(
        archivo,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# 4. COMPARACIÓN PRIM VS KRUSKAL
# ==========================================

def ejecutar_fase4():

    print("\n" + "=" * 65)
    print(" FASE 4: ÁRBOL DE EXPANSIÓN MÍNIMA")
    print("=" * 65)

    resumen = []
    aristas_completas = []

    for nombre in SUBSETS:

        print(f"\nProcesando {nombre}...")

        G, prim, kruskal = calcular_mst(nombre)

        # Guardar árboles
        nx.write_graphml(
            prim,
            MST_DIR / f"MST_Prim_{nombre}.graphml"
        )

        nx.write_graphml(
            kruskal,
            MST_DIR / f"MST_Kruskal_{nombre}.graphml"
        )

        # Exportar aristas
        df_prim = extraer_aristas(prim, "Prim", nombre)
        df_kruskal = extraer_aristas(kruskal, "Kruskal", nombre)

        df_prim.to_csv(
            MST_DIR / f"Aristas_Prim_{nombre}.csv",
            index=False
        )

        df_kruskal.to_csv(
            MST_DIR / f"Aristas_Kruskal_{nombre}.csv",
            index=False
        )

        aristas_completas.extend([
            df_prim,
            df_kruskal
        ])

        # Pesos totales
        peso_prim = prim.size(weight="weight")
        peso_kruskal = kruskal.size(weight="weight")

        # Comparación de conexiones
        conexiones_prim = {
            frozenset((u, v)) for u, v in prim.edges()
        }

        conexiones_kruskal = {
            frozenset((u, v)) for u, v in kruskal.edges()
        }

        comunes = len(
            conexiones_prim & conexiones_kruskal
        )

        coincidencia = comunes / 57 * 100

        resumen.append({
            "Subconjunto": nombre,
            "Nodos": prim.number_of_nodes(),
            "Aristas_Prim": prim.number_of_edges(),
            "Aristas_Kruskal": kruskal.number_of_edges(),
            "Peso_Prim": peso_prim,
            "Peso_Kruskal": peso_kruskal,
            "Conexiones_comunes": comunes,
            "Coincidencia_%": coincidencia
        })

        # Visualizar
        dibujar_mst(prim, nombre, "Prim")
        dibujar_mst(kruskal, nombre, "Kruskal")

        print("Nodos:", prim.number_of_nodes())
        print("Aristas Prim:", prim.number_of_edges())
        print("Aristas Kruskal:", kruskal.number_of_edges())
        print("Peso total Prim:", round(peso_prim, 6))
        print("Peso total Kruskal:", round(peso_kruskal, 6))
        print("Conexiones comunes:", comunes)
        print("Coincidencia:", round(coincidencia, 2), "%")

    # ======================================
    # 5. GUARDAR COMPARACIONES
    # ======================================

    resumen_df = pd.DataFrame(resumen)

    resumen_df.to_csv(
        TABLES / "comparacion_Prim_Kruskal.csv",
        index=False
    )

    pd.concat(
        aristas_completas,
        ignore_index=True
    ).to_csv(
        TABLES / "todas_las_aristas_MST.csv",
        index=False
    )

    print("\nRESUMEN GENERAL")
    print(resumen_df.to_string(index=False))

    print("\nFASE 4 COMPLETADA.")
    print("Revisa resultados/arboles_mst/")
    print("Revisa resultados/diapositivas/")


if __name__ == "__main__":
    ejecutar_fase4()
