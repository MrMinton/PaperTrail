"""Settings read from config.toml."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    markdown_folder: Path
    index_folder: Path
    embedding_model: str
    embedding_device: str
    embedding_batch_size: int
    chunk_size: int
    chunk_overlap: int
    top_k: int


def load_config(path: Path) -> Config:
    """Read `path`. Folders in it are relative to the file itself."""
    values = tomllib.loads(path.read_text(encoding="utf-8"))
    root = path.resolve().parent
    return Config(
        markdown_folder=root / values["paths"]["markdown"],
        index_folder=root / values["paths"]["index"],
        embedding_model=values["embedding"]["model"],
        embedding_device=values["embedding"]["device"],
        embedding_batch_size=values["embedding"]["batch_size"],
        chunk_size=values["chunking"]["size"],
        chunk_overlap=values["chunking"]["overlap"],
        top_k=values["retrieval"]["top_k"],
    )
