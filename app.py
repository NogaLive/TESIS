# app.py
import time
import streamlit as st
import pandas as pd

from nlp_pipeline import preprocess_texts, get_embeddings
from clustering_module import cluster_comments
from report_module import build_report, export_report_to_excel, export_report_to_word

st.set_page_config(
    page_title="Sistema de IA para Análisis de Retroalimentación Cualitativa",
    layout="wide"
)

st.title("Sistema de IA para Análisis de Retroalimentación Cualitativa")

st.markdown(
    "Sube un archivo con comentarios estudiantiles, configura las columnas a utilizar "
    "y genera reportes temáticos automáticos."
)

# =============================
# 1. Carga de archivo
# =============================
uploaded_file = st.file_uploader(
    "📁 Sube un archivo CSV o Excel con comentarios",
    type=["csv", "xlsx"],
    help="El archivo puede contener múltiples columnas (comentario, curso, profesor, periodo, etc.)."
)

if uploaded_file is None:
    st.info("Para comenzar, sube un archivo de comentarios.")
    st.stop()

# Leer archivo
if uploaded_file.name.endswith(".csv"):
    try:
        df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding="latin-1")
else:
    df = pd.read_excel(uploaded_file)

if df.empty:
    st.error("El archivo cargado no contiene datos.")
    st.stop()

st.subheader("Vista previa del archivo cargado")
st.dataframe(df.head())

cols = df.columns.tolist()
if not cols:
    st.error("No se detectaron columnas en el archivo.")
    st.stop()


# =============================
# Helpers para adivinar columnas
# =============================

def guess_required_index(cols, keywords):
    for i, c in enumerate(cols):
        name = c.lower()
        if any(k in name for k in keywords):
            return i
    return 0


def guess_optional_index(cols, keywords):
    for i, c in enumerate(cols):
        name = c.lower()
        if any(k in name for k in keywords):
            return i + 1  # +1 porque el índice 0 será NO_COL
    return 0


def infer_hierarchy_order(df, filter_cols):
    """
    Infieren un orden jerárquico de columnas basado en su relación padre-hijo:
    - Una columna A es 'padre' de B si cada valor de B se asocia siempre
      al mismo valor de A (B -> A), y A tiene menos o igual cantidad de categorías.
    - Devuelve las columnas ordenadas de más general (padre) a más específica (hijo).
    """
    if not filter_cols:
        return []

    nunique = {c: df[c].nunique(dropna=True) for c in filter_cols}

    parents = {c: set() for c in filter_cols}
    children = {c: set() for c in filter_cols}

    for parent in filter_cols:
        for child in filter_cols:
            if parent == child:
                continue

            sub = df[[parent, child]].dropna().drop_duplicates()
            if sub.empty:
                continue

            counts = sub.groupby(child)[parent].nunique()

            if (counts <= 1).all() and nunique[parent] <= nunique[child]:
                parents[child].add(parent)
                children[parent].add(child)

    in_deg = {c: len(parents[c]) for c in filter_cols}
    order = []

    available = [c for c in filter_cols if in_deg[c] == 0]
    available.sort(key=lambda c: nunique[c])

    while available:
        col = available.pop(0)
        order.append(col)
        for ch in children[col]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                available.append(ch)
                available.sort(key=lambda c: nunique[c])

    remaining = [c for c in filter_cols if c not in order]
    remaining.sort(key=lambda c: nunique[c])

    return order + remaining


def get_filter_value_from_state(col_name: str | None):
    """
    Lee de st.session_state el valor seleccionado para una columna de filtro
    y lo convierte en None si está en '(Todos)' o si la columna no existe.
    """
    if col_name is None:
        return None
    key = f"filter_{col_name}"
    val = st.session_state.get(key, "(Todos)")
    if val == "(Todos)":
        return None
    return val


# =============================
# 2. Configuración de columnas
# =============================

st.subheader("Configuración de columnas para el análisis")

# Comentarios (obligatoria)
default_comment_idx = guess_required_index(cols, ["coment", "comment"])
col_comment = st.selectbox(
    "Columna de comentarios (obligatoria)",
    options=cols,
    index=default_comment_idx,
    help="Selecciona la columna que contiene los comentarios de los estudiantes."
)

NO_COL = "— No usar —"

# Curso (opcional)
default_curso_idx = guess_optional_index(cols, ["curso", "course"])
col_curso = st.selectbox(
    "Columna de curso (opcional)",
    options=[NO_COL] + cols,
    index=default_curso_idx,
    help="Puedes seleccionar un identificador de curso o nombre de curso."
)

# Profesor (opcional)
default_profesor_idx = guess_optional_index(cols, ["profesor", "docente", "teacher"])
col_profesor = st.selectbox(
    "Columna de profesor (opcional)",
    options=[NO_COL] + cols,
    index=default_profesor_idx,
    help="Selecciona la columna que identifica al profesor (ID o nombre)."
)

# Periodo (opcional)
default_periodo_idx = guess_optional_index(cols, ["periodo", "term", "semestre"])
col_periodo = st.selectbox(
    "Columna de periodo académico (opcional)",
    options=[NO_COL] + cols,
    index=default_periodo_idx,
    help="Por ejemplo: 2024-1, 2024-2, etc."
)

# Resolver None
col_curso = None if col_curso == NO_COL else col_curso
col_profesor = None if col_profesor == NO_COL else col_profesor
col_periodo = None if col_periodo == NO_COL else col_periodo

# Columnas adicionales de metadatos
already_used = {col_comment}
for c in (col_curso, col_profesor, col_periodo):
    if c is not None:
        already_used.add(c)

metadata_candidates = [c for c in cols if c not in already_used]

metadata_cols = st.multiselect(
    "Columnas adicionales de contexto (metadatos) para incluir en reportes y filtros (opcional)",
    options=metadata_candidates,
    help=(
        "Ejemplos: programa_academico, facultad, sede, modalidad, tipo_curso, "
        "ciclo_nivel, fecha_respuesta, etc."
    )
)

n_clusters = st.slider(
    "Número de clusters (temas) a generar",
    min_value=3,
    max_value=30,
    value=10
)

# =============================
# 3. Distribución de los datos
# =============================

st.subheader("Distribución de los datos")

tab_specs = []

# Base: curso / profesor / periodo
if col_curso is not None:
    tab_specs.append(("Por curso", col_curso))

if col_profesor is not None:
    tab_specs.append(("Por profesor", col_profesor))

if col_periodo is not None:
    tab_specs.append(("Por periodo", col_periodo))

# Extra: columnas de metadatos seleccionadas
if metadata_cols:
    for meta_col in metadata_cols:
        tab_specs.append((f"Por {meta_col}", meta_col))

if tab_specs:
    tabs = st.tabs([label for (label, _) in tab_specs])

    for tab, (label, col_name) in zip(tabs, tab_specs):
        with tab:
            if col_name == col_curso:
                st.markdown("**Distribución de comentarios por curso**")
            elif col_name == col_profesor:
                st.markdown("**Distribución de comentarios por profesor**")
            elif col_name == col_periodo:
                st.markdown("**Distribución de comentarios por periodo**")
            else:
                st.markdown(f"**Distribución de comentarios por {col_name}**")

            tmp = df[col_name].value_counts().reset_index()
            tmp.columns = [col_name, "n_comentarios"]
            st.dataframe(tmp)
else:
    st.info(
        "Si seleccionas columnas para curso, profesor, periodo o metadatos adicionales, "
        "aquí se mostrará la distribución de comentarios por cada una."
    )

# =============================
# 4. Filtros opcionales
# =============================

st.subheader("Filtros opcionales para el análisis")

# 4.0 Construir lista de columnas que tendrán filtro
filter_columns = []
filter_labels = {}

# Metadatos primero (en el orden que eligió el usuario)
for col in metadata_cols:
    filter_columns.append(col)
    filter_labels[col] = col

# Luego columnas principales
if col_curso is not None:
    filter_columns.append(col_curso)
    filter_labels[col_curso] = "curso"

if col_profesor is not None:
    filter_columns.append(col_profesor)
    filter_labels[col_profesor] = "profesor"

if col_periodo is not None:
    filter_columns.append(col_periodo)
    filter_labels[col_periodo] = "periodo académico"

if not filter_columns:
    df_filtered = df.copy()
    st.markdown(
        f"**Comentarios en el subconjunto seleccionado:** {len(df_filtered)} "
        f"(de un total de {len(df)})"
    )
else:
    # 4.1 Orden jerárquico basado en los datos
    ordered_cols = infer_hierarchy_order(df, filter_columns)

    # 4.2 Reconstruir selecciones actuales desde session_state
    selected_filters = {}
    for col in ordered_cols:
        key = f"filter_{col}"
        val = st.session_state.get(key, "(Todos)")
        if val != "(Todos)":
            selected_filters[col] = val

    # 4.3 Dibujar los filtros (todos interactúan entre sí)
    with st.expander("Selecciona filtros (todos interactúan entre sí)", expanded=False):
        for col in ordered_cols:
            df_for_options = df.copy()

            for other_col, other_val in selected_filters.items():
                if other_col == col:
                    continue
                df_for_options = df_for_options[df_for_options[other_col] == other_val]

            opciones = ["(Todos)"] + sorted(df_for_options[col].dropna().unique().tolist())

            key = f"filter_{col}"
            current_val = st.session_state.get(key, "(Todos)")
            if current_val not in opciones:
                current_val = "(Todos)"

            sel = st.selectbox(
                f"Filtrar por {filter_labels.get(col, col)}",
                options=opciones,
                index=opciones.index(current_val),
                key=key
            )

            if sel == "(Todos)":
                if col in selected_filters:
                    del selected_filters[col]
            else:
                selected_filters[col] = sel

    # 4.4 Aplicar TODOS los filtros seleccionados al dataframe principal
    df_filtered = df.copy()
    for col, val in selected_filters.items():
        df_filtered = df_filtered[df_filtered[col] == val]

    st.markdown(
        f"**Comentarios en el subconjunto seleccionado:** {len(df_filtered)} "
        f"(de un total de {len(df)})"
    )

# =============================
# 5. Ejecución del análisis
# =============================

# Recuperar contexto de filtros principales desde session_state
curso_sel = get_filter_value_from_state(col_curso)
profesor_sel = get_filter_value_from_state(col_profesor)
periodo_sel = get_filter_value_from_state(col_periodo)

comentarios = df_filtered[col_comment].dropna().astype(str).tolist()

if st.button("🚀 Ejecutar análisis"):
    if len(comentarios) == 0:
        st.warning("No hay comentarios en el subconjunto seleccionado.")
    else:
        with st.spinner("Procesando comentarios (PLN + embeddings + clustering + LLM)..."):
            t0 = time.perf_counter()

            textos_limpios = preprocess_texts(comentarios)
            embeddings = get_embeddings(textos_limpios)
            clusters = cluster_comments(
                embeddings,
                comentarios,
                n_clusters=n_clusters
            )
            reporte = build_report(
                clusters,
                curso=curso_sel,
                profesor=profesor_sel,
                periodo=periodo_sel,
            )

            t1 = time.perf_counter()
            elapsed = t1 - t0

        st.session_state["reporte"] = reporte
        st.session_state["clusters"] = clusters
        st.session_state["contexto"] = {
            "curso": curso_sel,
            "profesor": profesor_sel,
            "periodo": periodo_sel,
            "metadata_cols": metadata_cols,
        }

        st.success(f"Análisis completado en {elapsed:0.2f} segundos.")

# =============================
# 6. Mostrar reporte si existe
# =============================

if "reporte" in st.session_state:
    reporte = st.session_state["reporte"]
    clusters = st.session_state["clusters"]

    st.subheader("Reporte por temas (clusters)")

    for bloque in reporte:
        titulo = bloque.get("titulo", f"Tema {bloque['cluster_id']}")
        n = bloque["n_comentarios"]
        header = f"{titulo} ({n} comentarios similares)"

        with st.expander(header, expanded=False):
            st.markdown(f"**Número total de comentarios en este tema:** {n}")

            st.markdown("### Síntesis del problema detectado")
            st.write(bloque.get("resumen", ""))

            recomendaciones = bloque.get("recomendaciones", [])
            if recomendaciones:
                st.markdown("### Recomendaciones detalladas")
                for i, rec in enumerate(recomendaciones, start=1):
                    st.markdown(f"**Recomendación {i}:**")
                    st.write(rec)

            st.markdown("### Comentarios destacados (3 más representativos)")
            for c in bloque.get("comentarios_destacados", []):
                st.markdown(f"- {c}")

    # =============================
    # 7. Exportación de reportes
    # =============================
    st.subheader("Exportar reporte")

    contexto = st.session_state.get("contexto", {})
    curso_ctx = contexto.get("curso")
    profesor_ctx = contexto.get("profesor")
    periodo_ctx = contexto.get("periodo")
    metadata_ctx = contexto.get("metadata_cols", metadata_cols)

    excel_bytes = export_report_to_excel(
        reporte,
        curso=curso_ctx,
        profesor=profesor_ctx,
        periodo=periodo_ctx,
        metadata_columns=metadata_ctx
    )

    word_bytes = export_report_to_word(
        reporte,
        curso=curso_ctx,
        profesor=profesor_ctx,
        periodo=periodo_ctx,
        metadata_columns=metadata_ctx
    )

    col_exp1, col_exp2 = st.columns(2)
    with col_exp1:
        st.download_button(
            label="⬇️ Descargar reporte en Excel",
            data=excel_bytes,
            file_name="reporte_feedback.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.document"
        )
    with col_exp2:
        st.download_button(
            label="⬇️ Descargar reporte en Word",
            data=word_bytes,
            file_name="reporte_feedback.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )