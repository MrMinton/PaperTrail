"""Index: turn a folder of Markdown papers into a searchable index on disk."""

from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter


def open_index(folder: Path, embeddings: Embeddings) -> Chroma:
    """Open the index stored in `folder`, creating an empty one if needed."""
    client = chromadb.PersistentClient(
        path=str(folder), settings=ChromaSettings(anonymized_telemetry=False)
    )
    return Chroma(
        collection_name="papers",
        embedding_function=embeddings,
        client=client,
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def index_papers(
    papers_folder: Path, index: Chroma, *, chunk_size: int, chunk_overlap: int
) -> dict[str, int]:
    """Make the index match the .md files in the folder. Returns chunks per paper.

    A folder with no papers leaves the index alone, so a mistyped path can't empty it.
    """
    splitter = RecursiveCharacterTextSplitter.from_language(
        Language.MARKDOWN, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    counts: dict[str, int] = {}
    for path in sorted(papers_folder.glob("*.md")):
        paper = path.stem
        chunks = splitter.split_text(path.read_text(encoding="utf-8"))
        ids = [f"{paper}:{number}" for number in range(len(chunks))]
        old_ids = index.get(where={"paper": paper}, include=[])["ids"]
        if chunks:
            index.add_texts(chunks, metadatas=[{"paper": paper} for _ in chunks], ids=ids)
        # Matching ids were overwritten above; drop what is left of a longer old version.
        if leftover := sorted(set(old_ids) - set(ids)):
            index.delete(leftover)
        counts[paper] = len(chunks)
    if counts:
        removed = index.get(where={"paper": {"$nin": list(counts)}}, include=[])["ids"]
        if removed:
            index.delete(removed)
    return counts
