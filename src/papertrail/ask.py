"""Ask: find the chunks closest in meaning to a question."""

from dataclasses import dataclass

from langchain_chroma import Chroma


@dataclass(frozen=True)
class Source:
    """A chunk found for a question."""

    paper: str
    text: str
    distance: float  # cosine distance: 0 means the same meaning, larger is further


@dataclass(frozen=True)
class Answer:
    """What Ask returns. For now this is only the source chunks, closest first."""

    sources: list[Source]


def ask(question: str, index: Chroma, *, top_k: int) -> Answer:
    """Embed the question and return the `top_k` closest chunks."""
    results = index.similarity_search_with_score(question, k=top_k)
    return Answer(
        sources=[
            Source(chunk.metadata["paper"], chunk.page_content, distance)
            for chunk, distance in results
        ]
    )
