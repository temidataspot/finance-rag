"""Embedding models behind one small interface, so swapping or comparing models is one class."""

from functools import lru_cache
from typing import Protocol

import numpy as np
from sentence_transformers import SentenceTransformer

BGE_SMALL_MODEL_ID = "BAAI/bge-small-en-v1.5"
# Recommended on the bge model card for retrieval queries (not for the documents themselves).
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    model_id: str
    dimensions: int
    max_input_tokens: int

    def embed_documents(self, document_texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query_text: str) -> np.ndarray: ...

    def count_model_tokens(self, text: str) -> int: ...


class BgeSmallEmbedder:
    model_id = BGE_SMALL_MODEL_ID
    dimensions = 384

    def __init__(self, batch_size: int = 32):
        self._sentence_model = SentenceTransformer(BGE_SMALL_MODEL_ID, device="cpu")
        self._batch_size = batch_size
        model_max_seq_length = self._sentence_model.max_seq_length
        if model_max_seq_length is None:
            raise ValueError(f"{BGE_SMALL_MODEL_ID} reports no max_seq_length")
        self.max_input_tokens = int(model_max_seq_length)

    def embed_documents(self, document_texts: list[str]) -> np.ndarray:
        return self._sentence_model.encode(
            document_texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def embed_query(self, query_text: str) -> np.ndarray:
        return self._sentence_model.encode(
            [BGE_QUERY_INSTRUCTION + query_text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]

    def count_model_tokens(self, text: str) -> int:
        """Tokens as the model sees them; anything beyond max_input_tokens is ignored."""
        return len(
            self._sentence_model.tokenizer.encode(text, add_special_tokens=True, verbose=False)
        )


@lru_cache
def get_embedder(model_id: str = BGE_SMALL_MODEL_ID) -> Embedder:
    """Load each model once per process."""
    if model_id == BGE_SMALL_MODEL_ID:
        return BgeSmallEmbedder()
    raise ValueError(f"Unknown embedding model: {model_id}")
