"""The real embedding model, run locally. Tests use a fake instead."""

from langchain_huggingface import HuggingFaceEmbeddings

from papertrail.config import Config


def load_embeddings(config: Config) -> HuggingFaceEmbeddings:
    """Load the model named in the config. The first run downloads it."""
    batch = {"batch_size": config.embedding_batch_size}
    return HuggingFaceEmbeddings(
        model_name=config.embedding_model,
        model_kwargs={
            "device": config.embedding_device,
            # "auto" keeps the half precision the model is published in, to save GPU memory.
            "model_kwargs": {"dtype": "auto"},
        },
        encode_kwargs=batch,
        # Qwen3 expects an instruction before questions, but not before documents.
        # "query" is the name of the one that ships with the model.
        query_encode_kwargs={**batch, "prompt_name": "query"},
    )
