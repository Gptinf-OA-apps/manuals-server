"""
Embedding management for RAG pipeline
"""
import logging
from typing import List

from sentence_transformers import SentenceTransformer

from config import config

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """Manages text embeddings using sentence transformers."""
    
    def __init__(self, model_name: str = None):
        """
        Initialize embedding manager.
        
        Args:
            model_name: HuggingFace model name (defaults to config)
        """
        self.model_name = model_name or config.rag.embedding_model
        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        logger.info("Embedding model loaded successfully")
    
    def embed_text(self, text: str) -> List[float]:
        """
        Embed a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            List of embedding values
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Embed multiple texts in batches.
        
        Args:
            texts: List of texts to embed
            batch_size: Batch size for encoding
            
        Returns:
            List of embeddings
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        return embeddings.tolist()
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings."""
        return self.model.get_sentence_embedding_dimension()

