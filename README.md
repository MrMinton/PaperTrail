# PaperTrail

Ask questions about a set of research papers. So far it finds the chunks of text closest in meaning to a question. Written, cited answers come later.

## Setup

You need Windows or Linux, an NVIDIA GPU with a recent driver, and [uv](https://docs.astral.sh/uv/) 0.12 or newer.

```
git clone https://github.com/MrMinton/PaperTrail.git
cd PaperTrail
uv sync
```

`uv sync` installs the exact versions in `uv.lock`, including Python 3.13 if you don't have it. PyTorch with GPU support is a download of several GB.

## Use

1. Run `uv run streamlit run app.py`. The first run downloads the embedding model (about 1.2 GB) and creates the `data/markdown/` folder.
2. Put a paper in `data/markdown/` as one Markdown file. The file name becomes the paper's name. To try the app without one, copy in the made-up paper, `examples/moss-clocks.md`.
3. Press **Index papers**, then type a question.

The index is saved in `data/index/`, so you only need to index again after adding, changing or removing a paper. Model names and search settings are in `config.toml`.

Papers, their transcriptions, the index and API keys are ignored by git.

## Tests

```
uv run pytest
uv run pyright
```

The tests use a made-up paper and a fake embedding model, so they need no GPU, network or API keys.
