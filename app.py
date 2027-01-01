"""The Streamlit page. Start it with: uv run streamlit run app.py"""

from pathlib import Path

import streamlit as st
from langchain_chroma import Chroma

from papertrail.ask import ask
from papertrail.config import load_config
from papertrail.embeddings import load_embeddings
from papertrail.index import index_papers, open_index

config = load_config(Path(__file__).parent / "config.toml")
config.markdown_folder.mkdir(parents=True, exist_ok=True)


@st.cache_resource(show_spinner="Loading the embedding model...")
def get_index() -> Chroma:
    """Load the model and open the index once, not on every page refresh."""
    return open_index(config.index_folder, load_embeddings(config))


st.set_page_config(page_title="PaperTrail")
st.title("PaperTrail")
index = get_index()

with st.sidebar:
    st.caption(f"Papers folder: {config.markdown_folder}")
    if st.button("Index papers"):
        with st.spinner("Indexing..."):
            counts = index_papers(
                config.markdown_folder,
                index,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )
        if not counts:
            st.warning("No .md files found in the papers folder. The index was not changed.")
        for paper, count in counts.items():
            st.success(f"{paper}: {count} chunks")

question = st.text_input("Question").strip()
if question:
    answer = ask(question, index, top_k=config.top_k)
    if not answer.sources:
        st.info("The index is empty. Add a paper to the papers folder and index it.")
    for rank, source in enumerate(answer.sources, start=1):
        with st.container(border=True):
            st.caption(f"{rank}. {source.paper} · distance {source.distance:.3f}")
            st.markdown(source.text)
