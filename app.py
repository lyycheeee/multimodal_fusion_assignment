"""
app.py
Streamlit application for the image retrieval system.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from search_engine import IndexNotBuiltError, SearchEngine


@st.cache_resource(show_spinner=False)
def get_engine() -> SearchEngine:
    """Create and cache the retrieval engine."""
    return SearchEngine()


def render_results(results: list[dict[str, object]]) -> None:
    """Render retrieval results as a simple grid."""
    columns = st.columns(3)
    for index, result in enumerate(results):
        column = columns[index % len(columns)]
        with column:
            st.image(result["path"], use_container_width=True)
            st.caption(
                f"Rank {result['rank']} | {result['filename']} | "
                f"score={float(result['score']):.4f}"
            )


def text_search_view(engine: SearchEngine, top_k: int) -> None:
    """Render the text-search UI."""
    query = st.text_input("Describe the image you want to find")
    if st.button("Search", type="primary", use_container_width=True):
        if not query.strip():
            st.warning("Please enter a non-empty text query.")
            return
        with st.spinner("Searching images..."):
            results = engine.search_by_text(query, top_k=top_k)
        render_results(results)


def image_search_view(engine: SearchEngine, top_k: int) -> None:
    """Render the image-search UI."""
    uploaded_file = st.file_uploader(
        "Upload a query image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Query image", width=280)

    if st.button("Search", type="primary", use_container_width=True):
        if uploaded_file is None:
            st.warning("Please upload an image before searching.")
            return

        suffix = Path(uploaded_file.name).suffix or ".png"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            temp_path = temp_file.name

        with st.spinner("Searching images..."):
            results = engine.search_by_image(temp_path, top_k=top_k)
        render_results(results)


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(page_title="Image Retrieval System", layout="wide")
    st.title("Image Retrieval System")
    st.write(
        "CLIP-based demo for text-to-image and image-to-image retrieval "
        "on the cleaned course-project subset."
    )

    st.sidebar.header("Search Options")
    mode = st.sidebar.radio("Retrieval mode", ["Text Search", "Image Search"])
    top_k = st.sidebar.slider("Top-K", min_value=1, max_value=20, value=5, step=1)

    try:
        engine = get_engine()
    except IndexNotBuiltError:
        st.warning("Index files are missing. Please run `python build_index.py` first.")
        return

    if mode == "Text Search":
        text_search_view(engine, top_k)
    else:
        image_search_view(engine, top_k)


if __name__ == "__main__":
    main()
