# resultados_cap5.py

import time
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from nlp_pipeline import preprocess_texts, get_embeddings
from clustering_module import cluster_comments
from report_module import build_report  # se asume que ya existe

# ======================= CONFIGURACIÓN =======================

# Ajusta esta ruta al nombre real de tu archivo CSV sintético
RUTA_CSV = "DATASET.csv"  # ejemplo: "dataset_sintetico_1000.csv"

COLUMNA_COMENTARIOS = "comentario"
K_CLUSTERS = 10
CARPETA_FIGURAS = "fig_cap5"

os.makedirs(CARPETA_FIGURAS, exist_ok=True)

# ======================= 1. CARGA DE DATOS =======================

t0 = time.time()
df = pd.read_csv(RUTA_CSV, encoding="utf-8-sig")
t_carga = time.time() - t0

print(f"Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")

# ======================= 2. PREPROCESAMIENTO =======================

comentarios = df[COLUMNA_COMENTARIOS].astype(str).tolist()

t1 = time.time()
textos_limpios = preprocess_texts(comentarios)
t_preproc = time.time() - t1

# ======================= 3. EMBEDDINGS =======================

t2 = time.time()
embeddings = get_embeddings(textos_limpios)
t_embeddings = time.time() - t2

# ======================= 4. CLUSTERING (para métricas y figuras) =======================

t3 = time.time()
kmeans = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init="auto")
labels = kmeans.fit_predict(embeddings)
t_clustering = time.time() - t3

print(f"Se generaron {K_CLUSTERS} clusters (KMeans interno para métricas/gráficos).")

# ======================= 5. CLUSTERING PARA EL LLM =======================
# Aquí usamos tu función cluster_comments tal como en la app,
# SOLO para poder pasar la estructura correcta a build_report.

clusters_for_llm = cluster_comments(
    embeddings,
    comentarios,
    n_clusters=K_CLUSTERS,
)

print(f"cluster_comments devolvió {len(clusters_for_llm)} clusters (para el LLM).")

# ======================= 6. GENERACIÓN DE REPORTE CON LLM =======================

curso_ctx = "Todos los cursos (dataset sintético)"
profesor_ctx = "Todos los profesores (dataset sintético)"
periodo_ctx = "2023-1 a 2025-2 (dataset sintético)"

reporte = []
t_llm = float("nan")  # por defecto, en caso de fallo

try:
    t4 = time.time()
    reporte = build_report(
        clusters_for_llm,
        curso_ctx,
        profesor_ctx,
        periodo_ctx,
    )
    t_llm = time.time() - t4
    print(f"Reporte generado para {len(reporte)} clusters.")
except Exception as e:
    print("\n[AVISO] No se pudo generar el reporte con el LLM.")
    print(f"Detalle del error: {repr(e)}")
    print("Se continuará con la generación de figuras y tabla de tiempos sin la Figura 5.5.\n")

# ======================= FIGURA 5.1 =======================
# Distribución de comentarios por programa_academico

if "programa_academico" in df.columns:
    plt.figure(figsize=(10, 6))
    conteo_programa = df["programa_academico"].value_counts().sort_values(ascending=False)

    conteo_programa.plot(kind="bar")
    plt.xlabel("Programa académico")
    plt.ylabel("Número de comentarios")
    plt.title("Distribución de comentarios por programa académico")
    plt.tight_layout()
    plt.xticks(rotation=45, ha="right")

    ruta_fig_51 = os.path.join(CARPETA_FIGURAS, "fig5_1_distrib_programa.png")
    plt.savefig(ruta_fig_51, dpi=300)
    plt.close()

    print(f"Figura 5.1 guardada en {ruta_fig_51}")
else:
    print("Aviso: no se encontró la columna 'programa_academico' en el dataset.")

# ======================= FIGURA 5.2 =======================
# Distribución de comentarios por periodo_academico

if "periodo_academico" in df.columns:
    plt.figure(figsize=(10, 6))

    conteo_periodo = df["periodo_academico"].value_counts()
    conteo_periodo = conteo_periodo.sort_index()

    conteo_periodo.plot(kind="bar")
    plt.xlabel("Periodo académico")
    plt.ylabel("Número de comentarios")
    plt.title("Distribución de comentarios por periodo académico")
    plt.tight_layout()
    plt.xticks(rotation=45, ha="right")

    ruta_fig_52 = os.path.join(CARPETA_FIGURAS, "fig5_2_distrib_periodo.png")
    plt.savefig(ruta_fig_52, dpi=300)
    plt.close()

    print(f"Figura 5.2 guardada en {ruta_fig_52}")
else:
    print("Aviso: no se encontró la columna 'periodo_academico' en el dataset.")

# ======================= FIGURA 5.3 =======================
# Tamaño de cada cluster (usando labels de KMeans)

unique_clusters, counts = np.unique(labels, return_counts=True)
df_clusters = pd.DataFrame(
    {"cluster_id": unique_clusters, "n_comentarios": counts}
).sort_values("cluster_id")

plt.figure(figsize=(8, 5))
plt.bar(df_clusters["cluster_id"].astype(str), df_clusters["n_comentarios"])
plt.xlabel("Cluster")
plt.ylabel("Número de comentarios")
plt.title(f"Tamaño de clusters para k = {K_CLUSTERS}")
plt.tight_layout()

ruta_fig_53 = os.path.join(CARPETA_FIGURAS, "fig5_3_tamano_clusters.png")
plt.savefig(ruta_fig_53, dpi=300)
plt.close()

print(f"Figura 5.3 guardada en {ruta_fig_53}")

# ======================= FIGURA 5.4 =======================
# Proyección 2D de embeddings con PCA coloreada por cluster (usando labels)

pca = PCA(n_components=2)
emb_2d = pca.fit_transform(embeddings)

plt.figure(figsize=(8, 6))
plt.scatter(
    emb_2d[:, 0],
    emb_2d[:, 1],
    c=labels,
    alpha=0.7,
)
plt.xlabel("Componente principal 1")
plt.ylabel("Componente principal 2")
plt.title(f"Proyección 2D de embeddings coloreada por cluster (k = {K_CLUSTERS})")
plt.tight_layout()

ruta_fig_54 = os.path.join(CARPETA_FIGURAS, "fig5_4_pca_clusters.png")
plt.savefig(ruta_fig_54, dpi=300)
plt.close()

print(f"Figura 5.4 guardada en {ruta_fig_54}")

# ======================= FIGURA 5.5 (opcional) =======================
# Ejemplo de un cluster con título, síntesis y recomendaciones

if reporte:
    rows = []
    for b in reporte:
        recs = b.get("recomendaciones", [])
        fila = {
            "cluster_id": b.get("cluster_id"),
            "titulo_tema": b.get("titulo", ""),
            "sintesis": b.get("sintesis", ""),
            "n_comentarios": b.get("n_comentarios", None),
        }
        for i in range(5):
            col_name = f"recomendacion_{i+1}"
            MAX_LEN = 140  # ~2 líneas en LaTeX con p{10cm}

            def recortar(texto, max_len=MAX_LEN):
                texto = texto.strip()
                if len(texto) <= max_len:
                    return texto
                # Cortar en límite y añadir puntos suspensivos
                return texto[:max_len].rsplit(" ", 1)[0] + " ..."

            # Al construir la fila:
            for i in range(5):
                col_name = f"recomendacion_{i+1}"
                if i < len(recs):
                    fila[col_name] = recortar(recs[i])
                else:
                    fila[col_name] = ""

        rows.append(fila)

    df_reporte = pd.DataFrame(rows)

    cluster_ejemplo = df_reporte[df_reporte["cluster_id"] == 0].copy()
    if cluster_ejemplo.empty:
        cluster_ejemplo = df_reporte.head(1).copy()

    ruta_csv_cluster = os.path.join(CARPETA_FIGURAS, "fig5_5_cluster_ejemplo.csv")
    cluster_ejemplo.to_csv(ruta_csv_cluster, index=False, encoding="utf-8-sig")

    print("Ejemplo de cluster para la figura 5.5:")
    print(cluster_ejemplo)
    print(f"Cluster ejemplo guardado en {ruta_csv_cluster}")
else:
    print("Figura 5.5 no generada porque no se obtuvo reporte del LLM.")

# ======================= TABLA 5.1 =======================
# Tiempos de procesamiento por etapa

df_tiempos = pd.DataFrame(
    [
        ["Carga de datos", t_carga],
        ["Preprocesamiento", t_preproc],
        ["Generación de embeddings", t_embeddings],
        ["Clustering (KMeans interno)", t_clustering],
        ["Generación de reportes LLM", t_llm],
    ],
    columns=["etapa", "tiempo_segundos"],
)

ruta_tabla_tiempos = os.path.join(CARPETA_FIGURAS, "tabla5_1_tiempos_procesamiento.csv")
df_tiempos.to_csv(ruta_tabla_tiempos, index=False, encoding="utf-8-sig")

print("\nTiempos de procesamiento (segundos):")
print(df_tiempos)
print(f"Tabla 5.1 guardada en {ruta_tabla_tiempos}")