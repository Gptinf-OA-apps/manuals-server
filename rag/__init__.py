"""
RAG (Retrieval Augmented Generation) pipeline for manual search and Q&A
"""
from .pipeline import RAGPipeline
from .embeddings import EmbeddingManager
from .vectorstore import VectorStoreManager
from .metadata_store import MetadataStore

__all__ = ["RAGPipeline", "EmbeddingManager", "VectorStoreManager", "MetadataStore"]

# Conditionally export Qdrant manager
try:
    from .qdrant_vectorstore import QdrantVectorStoreManager
    __all__.append("QdrantVectorStoreManager")
except ImportError:
    pass

