"""
Vector store management using Qdrant Cloud
"""
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from uuid import uuid4

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

from config import config

logger = logging.getLogger(__name__)


class QdrantVectorStoreManager:
    """Manages Qdrant Cloud vector store for document retrieval."""
    
    def __init__(
        self,
        dimension: int = None,
        collection_name: str = None,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        """
        Initialize Qdrant vector store manager.
        
        Args:
            dimension: Embedding dimension (required for new stores)
            collection_name: Name of the Qdrant collection
            url: Qdrant Cloud URL (defaults to config)
            api_key: Qdrant Cloud API key (defaults to config)
        """
        self.dimension = dimension
        self.collection_name = collection_name or config.rag.qdrant_collection_name
        
        # Get Qdrant credentials from config
        qdrant_url = url or config.rag.qdrant_url
        qdrant_api_key = api_key or config.rag.qdrant_api_key
        
        if not qdrant_url or not qdrant_api_key:
            raise ValueError(
                "Qdrant URL and API key must be provided. "
                "Set QDRANT_URL and QDRANT_API_KEY environment variables or in config."
            )
        
        # Initialize Qdrant client
        logger.info(f"Connecting to Qdrant Cloud at {qdrant_url}")
        self.client = QdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key,
        )
        logger.info("Connected to Qdrant Cloud successfully")
    
    def create_index(self):
        """Create a new Qdrant collection."""
        if not self.dimension:
            raise ValueError("Dimension must be set to create index")
        
        logger.info(f"Creating Qdrant collection '{self.collection_name}' with dimension {self.dimension}")
        
        # Check if collection already exists
        collections = self.client.get_collections().collections
        collection_names = [col.name for col in collections]
        
        if self.collection_name in collection_names:
            logger.info(f"Collection '{self.collection_name}' already exists")
            return
        
        # Create collection
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.dimension,
                distance=Distance.COSINE,  # Using cosine similarity
            ),
        )
        logger.info(f"Qdrant collection '{self.collection_name}' created successfully")
    
    def add_vectors(
        self,
        vectors: np.ndarray,
        documents: List[Dict],
        metadata: List[Dict]
    ):
        """
        Add vectors to the Qdrant collection.
        
        Args:
            vectors: Numpy array of vectors (N x dimension)
            documents: List of document dictionaries
            metadata: List of metadata dictionaries
        """
        if len(vectors) != len(documents) or len(vectors) != len(metadata):
            raise ValueError("Vectors, documents, and metadata must have same length")
        
        logger.info(f"Adding {len(vectors)} vectors to Qdrant collection")
        
        # Ensure vectors are float32
        vectors = vectors.astype('float32')
        
        # Prepare points for Qdrant
        points = []
        for i, (vector, doc, meta) in enumerate(zip(vectors, documents, metadata)):
            # Combine document content and metadata for storage
            payload = {
                'content': doc.get('content', ''),
                **meta  # Flatten metadata into payload
            }
            
            point = PointStruct(
                id=str(uuid4()),
                vector=vector.tolist(),
                payload=payload
            )
            points.append(point)
        
        # Upload points in batches
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
            logger.info(f"Uploaded batch {i // batch_size + 1}/{(len(points) + batch_size - 1) // batch_size}")
        
        # Get collection info
        collection_info = self.client.get_collection(self.collection_name)
        logger.info(f"Total vectors in collection: {collection_info.points_count}")
    
    def search(
        self,
        query_vector: np.ndarray,
        k: int = 5
    ) -> List[Tuple[Dict, Dict, float]]:
        """
        Search for similar vectors in Qdrant.
        
        Args:
            query_vector: Query vector (1D array)
            k: Number of results to return
            
        Returns:
            List of tuples (document, metadata, distance)
        """
        # Ensure query vector is 1D and float32
        if query_vector.ndim > 1:
            query_vector = query_vector.flatten()
        query_vector = query_vector.astype('float32')
        
        # Search in Qdrant
        search_results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector.tolist(),
            limit=k
        ).points
        
        # Format results
        results = []
        for result in search_results:
            payload = result.payload
            content = payload.get('content', '')
            
            # Extract metadata (everything except content)
            metadata = {k: v for k, v in payload.items() if k != 'content'}
            
            # Qdrant returns score (higher is better), convert to distance-like metric
            # Score is similarity, so distance = 1 - score
            distance = 1.0 - result.score
            
            doc = {'content': content}
            results.append((doc, metadata, distance))
        
        return results
    
    def save(self, directory: Path = None):
        """
        Save is not needed for Qdrant Cloud - data is stored in the cloud.
        This method exists for API compatibility.
        
        Args:
            directory: Ignored for Qdrant Cloud
        """
        logger.info("Qdrant Cloud stores data remotely - no local save needed")
        collection_info = self.client.get_collection(self.collection_name)
        logger.info(f"Collection '{self.collection_name}' has {collection_info.points_count} vectors")
    
    def load(self, directory: Path = None):
        """
        Load is not needed for Qdrant Cloud - data is already in the cloud.
        This method exists for API compatibility and verifies the collection exists.
        If the collection doesn't exist, it creates an empty one.
        
        Args:
            directory: Ignored for Qdrant Cloud
        """
        logger.info(f"Verifying Qdrant collection '{self.collection_name}' exists")
        
        try:
            collection_info = self.client.get_collection(self.collection_name)
            logger.info(f"Collection '{self.collection_name}' loaded with {collection_info.points_count} vectors")
        except Exception:
            # Collection doesn't exist, create it
            logger.warning(f"Collection '{self.collection_name}' not found. Creating empty collection.")
            if not self.dimension:
                raise ValueError(
                    "Cannot create collection without dimension. "
                    "This should not happen - dimension is set during initialization."
                )
            self.create_index()
            logger.info(f"Empty collection '{self.collection_name}' created successfully")
    
    def get_stats(self) -> Dict:
        """Get statistics about the Qdrant collection."""
        try:
            collection_info = self.client.get_collection(self.collection_name)
            return {
                'total_vectors': collection_info.points_count,
                'dimension': self.dimension,
                'total_documents': collection_info.points_count,  # Approximate
                'total_metadata': collection_info.points_count,  # Approximate
                'collection_name': self.collection_name,
                'backend': 'qdrant_cloud'
            }
        except Exception as e:
            logger.warning(f"Could not get collection stats: {e}")
            return {
                'total_vectors': 0,
                'dimension': self.dimension,
                'total_documents': 0,
                'total_metadata': 0,
                'collection_name': self.collection_name,
                'backend': 'qdrant_cloud'
            }

