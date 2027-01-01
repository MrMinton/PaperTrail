"""Tests for Ask: index a made-up paper, ask a question, check the source chunks."""

from pathlib import Path

import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from papertrail.ask import ask
from papertrail.index import index_papers, open_index

MOSS_PAPER = """\
<!-- page 1 -->
# Moss Clocks

Moss spreads over a stone at a steady rate of two millimetres a year.

## Equipment

Each camera took one photograph every hour and ran from a small battery.

<!-- page 2 -->
## Funding

The work was paid for by a grant from the invented Pebble Trust.
"""


class FakeEmbeddings(Embeddings):
    """Scores text on three topics, so different words for one topic match."""

    TOPICS = (
        ("moss", "spreads", "plant", "grow"),
        ("camera", "photograph", "battery", "pictures"),
        ("grant", "paid", "money", "sponsor"),
    )

    def embed_query(self, text: str) -> list[float]:
        text = text.lower()
        return [0.01 + sum(text.count(word) for word in topic) for topic in self.TOPICS]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


@pytest.fixture
def papers(tmp_path: Path) -> Path:
    folder = tmp_path / "markdown"
    folder.mkdir()
    (folder / "moss-clocks.md").write_text(MOSS_PAPER, encoding="utf-8")
    return folder


def index_folder(papers: Path, index: Chroma) -> None:
    index_papers(papers, index, chunk_size=120, chunk_overlap=0)


def test_closest_chunk_comes_first_even_when_worded_differently(tmp_path, papers):
    index = open_index(tmp_path / "index", FakeEmbeddings())
    index_folder(papers, index)

    answer = ask("Who gave the money?", index, top_k=2)

    assert len(answer.sources) == 2
    assert "Pebble Trust" in answer.sources[0].text
    assert answer.sources[0].paper == "moss-clocks"


def test_indexing_again_replaces_a_papers_old_chunks(tmp_path, papers):
    index = open_index(tmp_path / "index", FakeEmbeddings())
    index_folder(papers, index)

    (papers / "moss-clocks.md").write_text("Moss is paid in pebbles.", encoding="utf-8")
    index_folder(papers, index)

    sources = ask("How does moss grow?", index, top_k=10).sources
    assert [source.text for source in sources] == ["Moss is paid in pebbles."]


def test_reopened_index_answers_without_embedding_papers_again(tmp_path, papers):
    class QuestionsOnly(FakeEmbeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise AssertionError("papers were embedded again")

    first = open_index(tmp_path / "index", FakeEmbeddings())
    index_folder(papers, first)

    reopened = open_index(tmp_path / "index", QuestionsOnly())

    assert "Each camera" in ask("Which pictures?", reopened, top_k=1).sources[0].text


def test_empty_index_gives_no_sources(tmp_path):
    index = open_index(tmp_path / "index", FakeEmbeddings())

    assert ask("How does moss grow?", index, top_k=3).sources == []


def test_renamed_paper_is_found_only_under_its_new_name(tmp_path, papers):
    index = open_index(tmp_path / "index", FakeEmbeddings())
    index_folder(papers, index)

    (papers / "moss-clocks.md").rename(papers / "moss-2020.md")
    index_folder(papers, index)

    sources = ask("How does moss grow?", index, top_k=20).sources
    assert {source.paper for source in sources} == {"moss-2020"}


def test_indexing_an_empty_folder_keeps_the_existing_index(tmp_path, papers):
    index = open_index(tmp_path / "index", FakeEmbeddings())
    index_folder(papers, index)

    (tmp_path / "wrong-folder").mkdir()
    index_folder(tmp_path / "wrong-folder", index)

    assert ask("How does moss grow?", index, top_k=1).sources[0].paper == "moss-clocks"
