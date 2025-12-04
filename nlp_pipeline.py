# nlp_pipeline.py
import re
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

import nltk
from nltk.corpus import stopwords

# Asegurarnos de que las stopwords estén disponibles
try:
    _spanish_stops = set(stopwords.words("spanish"))
except LookupError:
    nltk.download("stopwords")
    _spanish_stops = set(stopwords.words("spanish"))

# Modelo de embeddings multilingüe (incluye español)
_model = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")


def clean_text(text: str) -> str:
    """
    Limpia un comentario en español:
    - pasa a minúsculas
    - elimina signos de puntuación
    - remueve stopwords
    """
    if not isinstance(text, str):
        return ""

    # Minúsculas
    text = text.lower()

    # Quitar caracteres no alfanuméricos (pero conservar tildes y ñ)
    text = re.sub(r"[^\w\sáéíóúñ]", " ", text)

    # Tokenizar por espacios
    tokens = text.split()

    # Eliminar stopwords y palabras muy cortas
    tokens = [t for t in tokens if t not in _spanish_stops and len(t) > 2]

    return " ".join(tokens)


def preprocess_texts(texts: List[str]) -> List[str]:
    """
    Aplica clean_text a una lista de comentarios.
    """
    return [clean_text(t) for t in texts]


def get_embeddings(texts: List[str]) -> np.ndarray:
    """
    Devuelve una matriz (n_comentarios x dim_embedding)
    a partir de una lista de textos ya limpios o sin limpiar.
    """
    return _model.encode(texts)
