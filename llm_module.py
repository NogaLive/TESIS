# llm_module.py
import os
import json
import textwrap
from typing import Dict, Any

from dotenv import load_dotenv
from google import genai

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-2.5-flash"

if not GEMINI_API_KEY:
    raise RuntimeError("Falta GEMINI_API_KEY en el archivo .env")

client = genai.Client(api_key=GEMINI_API_KEY)


def summarize_clusters_batch(
    clusters: Dict[int, Dict[str, Any]],
    contexto: str = "",
) -> Dict[int, Dict[str, Any]]:
    """
    Envía TODOS los clusters en una sola llamada a Gemini y devuelve
    un dict:
    {
      cluster_id: {
        "titulo": "...",
        "resumen": "...",
        "recomendaciones": [ "reco detallada 1", "reco detallada 2", ... ]
      },
      ...
    }
    """

    bloques = []
    for cid, info in clusters.items():
        comentarios = info["comentarios"][:40]  # muestra representativa
        lista = "\n".join(f"- {c}" for c in comentarios)
        bloque = f"CLUSTER {cid}:\n{lista}"
        bloques.append(bloque)

    clusters_text = "\n\n".join(bloques)

    prompt = f"""
    Actúa como analista educativo peruano experto y consultor en mejora de la docencia universitaria peruana.
    Contexto general: {contexto}

    A continuación tienes varios clusters de comentarios de estudiantes.
    Cada cluster está identificado como "CLUSTER N:" seguido de una lista
    de comentarios con viñetas.

    PARA CADA CLUSTER genera:

    - "cluster_id": el número N del cluster.
    - "titulo": un título breve (máx. 15 palabras) que describa el tema principal.
    - "resumen": una síntesis de 3 a 5 oraciones sobre el problema o necesidad detectada.

    - "recomendaciones": una lista de 3 a 5 recomendaciones DETALLADAS.
      Cada recomendación debe:
        * Tener al menos 3–5 oraciones.
        * Incluir el objetivo pedagógico.
        * Describir una METODOLOGÍA o estrategia concreta (por ejemplo:
          tutorías, clases invertidas, rúbricas, talleres, instrumentos de evaluación, etc.).
        * Indicar acciones paso a paso para implementarla.
        * Mencionar al menos uno o dos indicadores de seguimiento o criterios
          para evaluar si la solución funcionó (por ejemplo: tasas de aprobación,
          asistencia, encuestas, resultados en evaluaciones específicas).

    IMPORTANTE:
    - Devuelve la respuesta EXCLUSIVAMENTE como un JSON válido.
    - No incluyas texto adicional antes o después del JSON.
    - La estructura debe ser exactamente:

    [
      {{
        "cluster_id": 0,
        "titulo": "Título del tema",
        "resumen": "Texto del resumen...",
        "recomendaciones": [
          "Recomendación detallada 1 ...",
          "Recomendación detallada 2 ..."
        ]
      }},
      ...
    ]

    Clusters a analizar:

    {clusters_text}
    """

    prompt = textwrap.dedent(prompt).strip()

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )

    raw_text = getattr(response, "text", "").strip()

    try:
        start = raw_text.find("[")
        end = raw_text.rfind("]")
        json_text = raw_text[start : end + 1]
        data = json.loads(json_text)
    except Exception:
        return {}

    result: Dict[int, Dict[str, Any]] = {}

    if isinstance(data, list):
        for item in data:
            try:
                cid = int(item.get("cluster_id"))
            except Exception:
                continue
            result[cid] = {
                "titulo": item.get("titulo", f"Tema {cid}"),
                "resumen": item.get("resumen", ""),
                "recomendaciones": item.get("recomendaciones", []),
            }

    return result
