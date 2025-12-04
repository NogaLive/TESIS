# clustering_module.py
from typing import List, Dict, Any
from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans


def cluster_comments(
    embeddings: np.ndarray,
    original_comments: List[str],
    n_clusters: int = 10,
) -> Dict[int, Dict[str, Any]]:
    """
    Devuelve un dict:
    {
      id_cluster: {
         "comentarios": [...],             # TODOS los comentarios del cluster
         "indices": [...],                 # índices originales
         "comentarios_destacados": [...],  # 3 comentarios más representativos
      }
    }
    """
    if len(original_comments) == 0:
        return {}

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(embeddings)

    clusters: Dict[int, Dict[str, Any]] = defaultdict(
        lambda: {"comentarios": [], "indices": []}
    )

    # Asignar comentarios a cada cluster
    for idx, label in enumerate(labels):
        label = int(label)
        clusters[label]["comentarios"].append(original_comments[idx])
        clusters[label]["indices"].append(idx)

    # Calcular los 3 comentarios más cercanos al centroide de cada cluster
    centers = kmeans.cluster_centers_
    for cid, info in clusters.items():
        idxs = info["indices"]
        if not idxs:
            info["comentarios_destacados"] = []
            continue

        emb_sub = embeddings[idxs]          # embeddings de ese cluster
        centroid = centers[cid]             # centroide del cluster

        # Distancia euclídea al centroide
        dists = np.linalg.norm(emb_sub - centroid, axis=1)
        order = np.argsort(dists)           # del más cercano al más lejano

        top_k = order[:3]                   # tomamos los 3 más cercanos
        info["comentarios_destacados"] = [
            info["comentarios"][i] for i in top_k
        ]

    return dict(clusters)