from __future__ import annotations

import logging
import uuid
from typing import Any, List

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Build and query an in-memory Chroma vector store."""

    def __init__(self, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.embedding_model_name = embedding_model_name
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def create_store(self, documents: List[Document]) -> Chroma:
        """Create a fresh in-memory vector store for the current run."""
        if not documents:
            raise ValueError("No documents were provided for vector indexing")

        collection_name = f"github_repo_explainer_{uuid.uuid4().hex}"
        client = chromadb.Client(
            Settings(
                is_persistent=False,
                anonymized_telemetry=False,
            )
        )

        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            client=client,
        )

        logger.info("Indexing %d chunks in Chroma", len(documents))
        vector_store.add_documents(documents)
        return vector_store

    @staticmethod
    def create_retriever(vector_store: Chroma, k: int = 6) -> Any:
        """Create MMR retriever for diverse repository context."""
        fetch_k = max(20, k * 4)
        return vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": k,
                "fetch_k": fetch_k,
                "lambda_mult": 0.35,
            },
        )
