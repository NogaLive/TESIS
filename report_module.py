# report_module.py
from typing import Dict, Any, List, Optional
from io import BytesIO

import pandas as pd
from docx import Document

from llm_module import summarize_clusters_batch


def build_report(
    clusters: Dict[int, Dict[str, Any]],
    curso: Optional[str],
    profesor: Optional[str],
    periodo: Optional[str],
) -> List[dict]:
    """
    Devuelve una lista de dicts:
    [
      {
        "cluster_id": 0,
        "n_comentarios": 120,
        "titulo": "...",
        "resumen": "...",
        "recomendaciones": [...],
        "comentarios": [...],              # TODOS los comentarios
        "comentarios_destacados": [...],   # 3 representativos
      },
      ...
    ]
    """

    contexto = (
        f"Curso filtrado: {curso or 'todos'}; "
        f"Profesor filtrado: {profesor or 'todos'}; "
        f"Periodo filtrado: {periodo or 'todos'}."
    )

    # Llamada batch al LLM
    resumenes_por_cluster = summarize_clusters_batch(clusters, contexto)

    report: List[dict] = []

    for cid, info in clusters.items():
        meta = resumenes_por_cluster.get(cid, {})

        comentarios_cluster = info["comentarios"]
        n_total = len(comentarios_cluster)

        comentarios_destacados = info.get(
            "comentarios_destacados",
            comentarios_cluster[:3],  # fallback
        )

        report.append(
            {
                "cluster_id": cid,
                "n_comentarios": n_total,
                "titulo": meta.get("titulo", f"Tema {cid}"),
                "resumen": meta.get("resumen", ""),
                "recomendaciones": meta.get("recomendaciones", []),
                "comentarios": comentarios_cluster,
                "comentarios_destacados": comentarios_destacados,
            }
        )

    return report


# ============================================================
# Exportación de reportes
# ============================================================

def export_report_to_excel(
    reporte: List[dict],
    curso: Optional[str] = None,
    profesor: Optional[str] = None,
    periodo: Optional[str] = None,
    metadata_columns: Optional[List[str]] = None,
) -> bytes:

    rows = []

    for bloque in reporte:
        recomendaciones = bloque.get("recomendaciones", [])
        destacados = bloque.get("comentarios_destacados", [])

        # Convertir recomendaciones a columnas dinámicas
        rec_dict = {}
        for i, r in enumerate(recomendaciones, start=1):
            rec_dict[f"recomendacion_{i}"] = r

        # Combinar destacados en una sola columna separada por comas
        destacados_str = ", ".join(destacados)

        row = {
            "cluster_id": bloque.get("cluster_id"),
            "titulo": bloque.get("titulo", ""),
            "n_comentarios": bloque.get("n_comentarios", 0),
            "resumen": bloque.get("resumen", ""),
            "comentarios_destacados": destacados_str,
        }

        # Agregar recomendaciones como columnas
        row.update(rec_dict)

        rows.append(row)

    df_clusters = pd.DataFrame(rows)

    # Información de contexto (filtros usados)
    contexto = {
        "curso": curso or "todos",
        "profesor": profesor or "todos",
        "periodo": periodo or "todos",
    }

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_clusters.to_excel(writer, index=False, sheet_name="clusters")

        # Hoja 2: contexto / filtros
        df_ctx = pd.DataFrame(
            [
                {"Parametro": "Curso", "Valor": contexto["curso"]},
                {"Parametro": "Profesor", "Valor": contexto["profesor"]},
                {"Parametro": "Periodo", "Valor": contexto["periodo"]},
            ]
        )
        df_ctx.to_excel(writer, index=False, sheet_name="Contexto")

    output.seek(0)
    return output.getvalue()


def export_report_to_word(
    reporte: List[dict],
    curso: Optional[str] = None,
    profesor: Optional[str] = None,
    periodo: Optional[str] = None,
    metadata_columns: Optional[List[str]] = None,
) -> bytes:
    """
    Genera un archivo Word en memoria a partir del reporte.
    Incluye un resumen por cluster con título, síntesis, recomendaciones y
    comentarios destacados.
    """
    if metadata_columns is None:
        metadata_columns = []

    doc = Document()

    # Título general
    doc.add_heading(
        "Reporte de análisis de retroalimentación estudiantil", level=1
    )

    # Contexto
    p_ctx = doc.add_paragraph()
    p_ctx.add_run("Filtros aplicados:\n").bold = True
    doc.add_paragraph(f"Curso: {curso or 'todos'}")
    doc.add_paragraph(f"Profesor: {profesor or 'todos'}")
    doc.add_paragraph(f"Periodo académico: {periodo or 'todos'}")

    doc.add_paragraph()  # Salto

    for bloque in reporte:
        titulo = bloque.get("titulo", f"Tema {bloque.get('cluster_id')}")
        n = bloque.get("n_comentarios", 0)

        # Título del cluster
        doc.add_heading(f"{titulo} ({n} comentarios similares)", level=2)

        # Resumen
        doc.add_paragraph("Síntesis del problema detectado:").bold = True
        doc.add_paragraph(bloque.get("resumen", "") or "-")

        # Recomendaciones
        recomendaciones = bloque.get("recomendaciones", [])
        if recomendaciones:
            doc.add_paragraph("Recomendaciones detalladas:").bold = True
            for rec in recomendaciones:
                doc.add_paragraph(rec, style="List Bullet")

        # Comentarios destacados
        destacados = bloque.get("comentarios_destacados", [])
        if destacados:
            doc.add_paragraph(
                "Comentarios destacados (3 más representativos):"
            ).bold = True
            for c in destacados:
                doc.add_paragraph(c, style="List Bullet")

        doc.add_paragraph()  # Espacio entre clusters

    output = BytesIO()
    doc.save(output)
    output.seek(0)
    return output.getvalue()
