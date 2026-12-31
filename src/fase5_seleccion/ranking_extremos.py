
# ============================================================
# FASE 5: RANKING DE EXTREMOS BEST-WORST
# Metodo basado en Teoria de la Informacion
#
# Dataset: Online News Popularity
# Variables: 58
# Matrices: B2C, W2C, B4C, W4C
#
# Indicadores:
# 1. Suma de Informacion Mutua Normalizada
# 2. Diferencias BEST-WORST
# 3. Divergencia Jensen-Shannon
# 4. Ranking comparativo
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.spatial.distance import jensenshannon


# ============================================================
# 1. CONFIGURACION DE RUTAS
# ============================================================

RAIZ = Path(__file__).resolve().parents[2]

CARPETA_MATRICES = RAIZ / "resultados" / "matrices"
CARPETA_TABLAS = RAIZ / "resultados" / "tablas"
CARPETA_GRAFICOS = RAIZ / "resultados" / "diapositivas"

CARPETA_TABLAS.mkdir(parents=True, exist_ok=True)
CARPETA_GRAFICOS.mkdir(parents=True, exist_ok=True)


# ============================================================