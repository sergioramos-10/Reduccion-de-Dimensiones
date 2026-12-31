
# ============================================================
# FASE 5: INTEGRACION DE SENSIBILIDAD INFORMACIONAL Y TOPOLOGICA
# BEST-WORST: B2C, W2C, B4C, W4C
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. RUTAS
# ------------------------------------------------------------

RAIZ = Path(__file__).resolve().parents[2]

TABLAS = RAIZ / "resultados" / "tablas"
DIAPOSITIVAS = RAIZ / "resultados" / "diapositivas"

DIAPOSITIVAS.mkdir(parents=True, exist_ok=True)

ARCHIVO_IMN = TABLAS / "ranking_extremos_comparativo.csv"
ARCHIVO_MST = TABLAS / "indicadores_por_escenario.csv"
ARCHIVO_ARISTAS = TABLAS / "todas_las_aristas_MST.csv"

# ------------------------------------------------------------
# 2. COMPROBAR ARCHIVOS
# ------------------------------------------------------------

for archivo in [ARCHIVO_IMN, ARCHIVO_MST, ARCHIVO_ARISTAS]:
    if not archivo.exists():
        raise FileNotFoundError(
            f"No se encontro el archivo: {archivo}"
        )

# ------------------------------------------------------------
# 3. CARGAR INFORMACION
# ------------------------------------------------------------

informacion = pd.read_csv(ARCHIVO_IMN)
indicadores = pd.read_csv(ARCHIVO_MST)
aristas = pd.read_csv(ARCHIVO_ARISTAS)

print("=" * 65)
print("INTEGRACION DE SENSIBILIDAD")
print("=" * 65)

print("Variables informacionales:", len(informacion))
print("Registros de indicadores:", len(indicadores))
print("Registros de aristas:", len(aristas))

# ------------------------------------------------------------
# 4. VERIFICAR COINCIDENCIA PRIM-KRUSKAL
# ------------------------------------------------------------

def conjunto_aristas(subconjunto, algoritmo):
    datos = aristas[
        (aristas["Subconjunto"] == subconjunto)
        & (aristas["Algoritmo"] == algoritmo)
    ]

    return {
        tuple(sorted((fila.Variable_1, fila.Variable_2)))
        for fila in datos.itertuples()
    }


print("\nCOINCIDENCIA ENTRE PRIM Y KRUSKAL")

coincidencias = []

for escenario in ["B2C", "W2C", "B4C", "W4C"]:

    prim = conjunto_aristas(escenario, "Prim")
    kruskal = conjunto_aristas(escenario, "Kruskal")

    union = prim | kruskal
    interseccion = prim & kruskal

    porcentaje = (
        100 * len(interseccion) / len(union)
        if union else 0
    )

    coincidencias.append({
        "Escenario": escenario,
        "Aristas_Prim": len(prim),
        "Aristas_Kruskal": len(kruskal),
        "Aristas_Comunes": len(interseccion),
        "Coincidencia_porcentaje": porcentaje
    })

    print(
        f"{escenario}: {len(interseccion)}/{len(union)} "
        f"aristas comunes ({porcentaje:.2f}%)"
    )

pd.DataFrame(coincidencias).to_csv(
    TABLAS / "coincidencia_prim_kruskal.csv",
    index=False,
    encoding="utf-8-sig"
)

# ------------------------------------------------------------
# 5. PREPARAR INDICADORES TOPOLOGICOS
# ------------------------------------------------------------

escenarios = ["B2C", "W2C", "B4C", "W4C"]

metricas = [
    "Grado",
    "Intermediacion",
    "Cercania"
]

for columna in ["Escenario", "Variable"] + metricas:
    if columna not in indicadores.columns:
        raise ValueError(
            f"Falta la columna {columna} en indicadores_por_escenario.csv"
        )

if indicadores.duplicated(["Escenario", "Variable"]).any():
    raise ValueError(
        "Hay variables duplicadas dentro de un escenario."
    )

if set(indicadores["Escenario"].unique()) != set(escenarios):
    raise ValueError("Los cuatro escenarios no estan completos.")

# Crear tabla con una columna por escenario y metrica
tablas_metricas = {}

for metrica in metricas:

    tabla = indicadores.pivot(
        index="Variable",
        columns="Escenario",
        values=metrica
    )

    tablas_metricas[metrica] = tabla

# ------------------------------------------------------------
# 6. CALCULAR SENSIBILIDAD TOPOLOGICA
# ------------------------------------------------------------

topologia = pd.DataFrame(index=tablas_metricas["Grado"].index)

for metrica, tabla in tablas_metricas.items():

    topologia[f"{metrica}_Diferencia_50"] = (
        tabla["B2C"] - tabla["W2C"]
    ).abs()

    topologia[f"{metrica}_Diferencia_25"] = (
        tabla["B4C"] - tabla["W4C"]
    ).abs()

# ------------------------------------------------------------
# 7. NORMALIZACION MIN-MAX
# ------------------------------------------------------------

def normalizar(serie):

    minimo = serie.min()
    maximo = serie.max()

    if np.isclose(maximo, minimo):
        return pd.Series(0.0, index=serie.index)

    return (serie - minimo) / (maximo - minimo)


columnas_topologicas = list(topologia.columns)

for columna in columnas_topologicas:
    topologia[columna + "_Norm"] = normalizar(
        topologia[columna]
    )

columnas_norm = [
    columna + "_Norm"
    for columna in columnas_topologicas
]

# Igual peso a las tres metricas y a las dos escalas
topologia["Sensibilidad_Topologica"] = (
    topologia[columnas_norm].mean(axis=1)
)

topologia.index.name = "Variable"

# ------------------------------------------------------------
# 8. PREPARAR RANKING INFORMACIONAL
# ------------------------------------------------------------

columnas_informacion = [
    "Variable",
    "Ranking_IMN",
    "Ranking_JS",
    "Ranking_promedio",
    "Extremo_IMN",
    "JS_integrado"
]

for columna in columnas_informacion:
    if columna not in informacion.columns:
        raise ValueError(
            f"Falta la columna {columna} en ranking_extremos_comparativo.csv"
        )

informacion = informacion.set_index("Variable")

# Convertir puestos a puntuaciones entre 0 y 1.
# Un puesto mejor obtiene una puntuacion mayor.
n_variables = len(informacion)

informacion["Puntuacion_IMN"] = (
    n_variables - informacion["Ranking_IMN"] + 1
) / n_variables

informacion["Puntuacion_JS"] = (
    n_variables - informacion["Ranking_JS"] + 1
) / n_variables

# Ambos criterios informacionales tienen igual peso
informacion["Sensibilidad_Informacional"] = (
    informacion["Puntuacion_IMN"]
    + informacion["Puntuacion_JS"]
) / 2

# ------------------------------------------------------------
# 9. INTEGRAR INFORMACION Y TOPOLOGIA
# ------------------------------------------------------------

comun = informacion.index.intersection(topologia.index)

if len(comun) != n_variables:
    faltan_info = sorted(set(topologia.index) - set(informacion.index))
    faltan_mst = sorted(set(informacion.index) - set(topologia.index))

    raise ValueError(
        "Las variables de ambos metodos no coinciden.\n"
        f"Faltan en informacion: {faltan_info}\n"
        f"Faltan en MST: {faltan_mst}"
    )

resultado = informacion.loc[comun].copy()

resultado = resultado.join(
    topologia.loc[comun]
)

# Peso igual para las dos grandes dimensiones
resultado["Puntuacion_Informacional"] = (
    resultado["Sensibilidad_Informacional"]
)

resultado["Puntuacion_Topologica"] = (
    resultado["Sensibilidad_Topologica"]
)

resultado["Puntuacion_Integrada"] = (
    0.50 * resultado["Puntuacion_Informacional"]
    + 0.50 * resultado["Puntuacion_Topologica"]
)

resultado = resultado.sort_values(
    "Puntuacion_Integrada",
    ascending=False
)

resultado.insert(
    0,
    "Ranking_Integrado",
    range(1, len(resultado) + 1)
)

# ------------------------------------------------------------
# 10. SELECCIONAR 11 VARIABLES
# ------------------------------------------------------------

seleccionadas = resultado.head(11).copy()

seleccionadas.insert(
    0,
    "Seleccion",
    range(1, len(seleccionadas) + 1)
)

# ------------------------------------------------------------
# 11. GUARDAR RESULTADOS
# ------------------------------------------------------------

resultado.to_csv(
    TABLAS / "ranking_integrado_IMN_MST.csv",
    encoding="utf-8-sig"
)

seleccionadas.to_csv(
    TABLAS / "11_variables_integradas.csv",
    encoding="utf-8-sig"
)

topologia.to_csv(
    TABLAS / "sensibilidad_topologica.csv",
    encoding="utf-8-sig"
)

# ------------------------------------------------------------
# 12. GRAFICO DE PUNTUACION INTEGRADA
# ------------------------------------------------------------

grafico = seleccionadas.sort_values(
    "Puntuacion_Integrada",
    ascending=True
)

plt.figure(figsize=(13, 8))

plt.barh(
    grafico.index,
    grafico["Puntuacion_Integrada"]
)

plt.title(
    "Seleccion integrada de 11 variables: IMN + MST",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Puntuacion integrada")
plt.ylabel("Variables")

plt.grid(axis="x", alpha=0.25)
plt.tight_layout()

plt.savefig(
    DIAPOSITIVAS / "seleccion_11_variables_IMN_MST.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ------------------------------------------------------------
# 13. GRAFICO DE COMPARACION DE DIMENSIONES
# ------------------------------------------------------------

grafico = seleccionadas.sort_values(
    "Puntuacion_Informacional"
)

plt.figure(figsize=(13, 8))

posiciones = np.arange(len(grafico))
ancho = 0.38

plt.barh(
    posiciones - ancho / 2,
    grafico["Puntuacion_Informacional"],
    height=ancho,
    label="Informacional"
)

plt.barh(
    posiciones + ancho / 2,
    grafico["Puntuacion_Topologica"],
    height=ancho,
    label="Topologica"
)

plt.yticks(posiciones, grafico.index)

plt.title(
    "Comparacion de sensibilidad informacional y topologica",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Puntuacion normalizada")
plt.legend()
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()

plt.savefig(
    DIAPOSITIVAS / "comparacion_sensibilidad_IMN_MST.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ------------------------------------------------------------
# 14. MOSTRAR RESULTADOS
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("TOP 15: RANKING INTEGRADO IMN + MST")
print("=" * 65)

print(
    resultado[
        [
            "Ranking_Integrado",
            "Puntuacion_Informacional",
            "Puntuacion_Topologica",
            "Puntuacion_Integrada"
        ]
    ].head(15).to_string()
)

print("\n" + "=" * 65)
print("11 VARIABLES SELECCIONADAS")
print("=" * 65)

print(
    seleccionadas[
        [
            "Seleccion",
            "Puntuacion_Informacional",
            "Puntuacion_Topologica",
            "Puntuacion_Integrada"
        ]
    ].to_string()
)

print("\nARCHIVOS GUARDADOS EN:")
print(TABLAS)
print(DIAPOSITIVAS)

print("\nFASE 5: INTEGRACION COMPLETADA.")
