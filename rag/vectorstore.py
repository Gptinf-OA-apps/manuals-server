"""
Vector store management using FAISS or Qdrant
"""
import logging
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np

from config import config

logger = logging.getLogger(__name__)

# Try to import FAISS (optional if using Qdrant)
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("FAISS not available. Install with: pip install faiss-cpu")


class VectorStoreManager:
    """Manages FAISS vector store for document retrieval."""
    
    def __init__(self, dimension: int = None):
        """
        Initialize vector store manager.
        
        Args:
            dimension: Embedding dimension (required for new stores)
        """
        self.dimension = dimension
        if FAISS_AVAILABLE:
            self.index: Optional[faiss.Index] = None
        else:
            self.index = None
        self.documents: List[Dict] = []
        self.metadata: List[Dict] = []
    
    def create_index(self):
        """Create a new FAISS index."""
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS is not installed. Install with: pip install faiss-cpu")
        
        if not self.dimension:
            raise ValueError("Dimension must be set to create index")
        
        logger.info(f"Creating FAISS index with dimension {self.dimension}")
        # Using IndexFlatL2 for exact search (good for small to medium datasets)
        self.index = faiss.IndexFlatL2(self.dimension)
        logger.info("FAISS index created")
    
    def add_vectors(
        self,
        vectors: np.ndarray,
        documents: List[Dict],
        metadata: List[Dict]
    ):
        """
        Add vectors to the index.
        
        Args:
            vectors: Numpy array of vectors (N x dimension)
            documents: List of document dictionaries
            metadata: List of metadata dictionaries
        """
        if self.index is None:
            raise ValueError("Index not created. Call create_index() first")
        
        if len(vectors) != len(documents) or len(vectors) != len(metadata):
            raise ValueError("Vectors, documents, and metadata must have same length")
        
        logger.info(f"Adding {len(vectors)} vectors to index")
        
        # Ensure vectors are float32
        vectors = vectors.astype('float32')
        
        # Add to FAISS index
        self.index.add(vectors)
        
        # Store documents and metadata
        self.documents.extend(documents)
        self.metadata.extend(metadata)
        
        logger.info(f"Total vectors in index: {self.index.ntotal}")
    
    def search(
        self,
        query_vector: np.ndarray,
        k: int = 5
    ) -> List[Tuple[Dict, Dict, float]]:
        """
        Search for similar vectors.
        
        Args:
            query_vector: Query vector (1D array)
            k: Number of results to return
            
        Returns:
            List of tuples (document, metadata, distance)
        """
        if self.index is None or self.index.ntotal == 0:
            logger.warning("Index is empty")
            return []
        
        # Ensure query vector is 2D and float32
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        query_vector = query_vector.astype('float32')
        
        # Search
        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(query_vector, k)
        
        # Prepare results
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1:  # -1 means no result
                doc = self.documents[idx]
                meta = self.metadata[idx]
                distance = float(distances[0][i])
                results.append((doc, meta, distance))
        
        return results
    
    def save(self, directory: Path):
        """
        Save index and metadata to disk.
        
        Args:
            directory: Directory to save to
        """
        if self.index is None:
            raise ValueError("No index to save")
        
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving vector store to {directory}")
        
        # Save FAISS index
        index_path = directory / "index.faiss"
        faiss.write_index(self.index, str(index_path))
        
        # Save documents and metadata
        data_path = directory / "data.pkl"
        with open(data_path, 'wb') as f:
            pickle.dump({
                'documents': self.documents,
                'metadata': self.metadata,
                'dimension': self.dimension
            }, f)
        
        logger.info("Vector store saved successfully")
    
    def load(self, directory: Path):
        """
        Load index and metadata from disk.
        
        Args:
            directory: Directory to load from
        """
        directory = Path(directory)
        
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        logger.info(f"Loading vector store from {directory}")
        
        # Load FAISS index
        index_path = directory / "index.faiss"
        if not index_path.exists():
            raise FileNotFoundError(f"Index file not found: {index_path}")
        
        self.index = faiss.read_index(str(index_path))
        
        # Load documents and metadata
        data_path = directory / "data.pkl"
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
            self.documents = data['documents']
            self.metadata = data['metadata']
            self.dimension = data['dimension']
        
        logger.info(f"Loaded {self.index.ntotal} vectors from store")
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store."""
        return {
            'total_vectors': self.index.ntotal if self.index else 0,
            'dimension': self.dimension,
            'total_documents': len(self.documents),
            'total_metadata': len(self.metadata)
        }

