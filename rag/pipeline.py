"""
Main RAG pipeline for processing manuals and enabling semantic search
"""
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
from tqdm import tqdm

from config import config
from models import Manual
from .embeddings import EmbeddingManager
from .metadata_store import MetadataStore

logger = logging.getLogger(__name__)

# Import vector store based on backend
if config.rag.vectorstore_backend == "qdrant":
    from .qdrant_vectorstore import QdrantVectorStoreManager as VectorStoreManager
else:
    from .vectorstore import VectorStoreManager


class RAGPipeline:
    """Complete RAG pipeline for manual search."""
    
    def __init__(self, use_metadata_store: bool = True):
        """
        Initialize RAG pipeline.
        
        Args:
            use_metadata_store: Whether to use metadata store for fast lookups
        """
        self.embedding_manager = EmbeddingManager()
        
        # Initialize vector store (backend selection handled by import)
        self.vector_store = VectorStoreManager(
            dimension=self.embedding_manager.get_embedding_dimension()
        )
        
        # Initialize metadata store for fast lookups
        self.use_metadata_store = use_metadata_store
        if use_metadata_store:
            self.metadata_store = MetadataStore()
        else:
            self.metadata_store = None
        
        self.chunk_size = config.rag.chunk_size
        self.chunk_overlap = config.rag.chunk_overlap
    
    def load_manuals(self, jsonl_path: Path) -> List[Manual]:
        """
        Load manuals from JSONL file.
        
        Args:
            jsonl_path: Path to JSONL file
            
        Returns:
            List of Manual objects
        """
        logger.info(f"Loading manuals from {jsonl_path}")
        manuals = []
        
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                manual = Manual.from_dict(data)
                manuals.append(manual)
        
        logger.info(f"Loaded {len(manuals)} manuals")
        return manuals
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        words = text.split()
        chunks = []
        
        # Calculate words per chunk (approximate)
        words_per_chunk = self.chunk_size // 4  # Rough estimate: 4 chars per word
        overlap_words = self.chunk_overlap // 4
        
        i = 0
        while i < len(words):
            chunk_words = words[i:i + words_per_chunk]
            chunk = ' '.join(chunk_words)
            
            if len(chunk) > 0:
                chunks.append(chunk)
            
            i += words_per_chunk - overlap_words
            
            if i >= len(words):
                break
        
        return chunks
    
    def process_manual(self, manual: Manual) -> List[Dict]:
        """
        Process a single manual into chunks with metadata.
        
        Args:
            manual: Manual object
            
        Returns:
            List of document dictionaries
        """
        documents = []
        
        # Process main content
        if manual.full_text:
            chunks = self.chunk_text(manual.full_text)
            for i, chunk in enumerate(chunks):
                documents.append({
                    'content': chunk,
                    'metadata': {
                        'brand': manual.brand,
                        'title': manual.title,
                        'url': manual.url,
                        'type': 'instruction',
                        'chunk_id': i
                    }
                })
        
        # Process sections
        for section in manual.sections:
            section_text = f"{section.heading}\n{section.content}"
            chunks = self.chunk_text(section_text)
            for i, chunk in enumerate(chunks):
                documents.append({
                    'content': chunk,
                    'metadata': {
                        'brand': manual.brand,
                        'title': manual.title,
                        'url': manual.url,
                        'type': 'section',
                        'section_heading': section.heading,
                        'chunk_id': i
                    }
                })
        
        # Process specifications
        if manual.specifications:
            specs_text = "Specifications:\n" + '\n'.join([
                f"{k}: {v}" for k, v in manual.specifications.items()
            ])
            documents.append({
                'content': specs_text,
                'metadata': {
                    'brand': manual.brand,
                    'title': manual.title,
                    'url': manual.url,
                    'type': 'specifications'
                }
            })
        
        # Process FAQs
        for faq in manual.faqs:
            faq_text = f"Q: {faq.question}\nA: {faq.answer}"
            documents.append({
                'content': faq_text,
                'metadata': {
                    'brand': manual.brand,
                    'title': manual.title,
                    'url': manual.url,
                    'type': 'faq',
                    'question': faq.question
                }
            })
        
        return documents
    
    def build_vectorstore(self, manuals: List[Manual]):
        """
        Build vector store and metadata store from manuals.
        
        Args:
            manuals: List of Manual objects
        """
        logger.info("Processing manuals into documents")
        
        # Build metadata store if enabled
        if self.use_metadata_store and self.metadata_store:
            logger.info("Building metadata store")
            for manual in tqdm(manuals, desc="Adding to metadata store"):
                # Convert Manual object to dict if needed
                if hasattr(manual, 'model_dump'):
                    manual_dict = manual.model_dump()
                elif hasattr(manual, 'dict'):
                    manual_dict = manual.dict()
                else:
                    manual_dict = manual.__dict__
                
                self.metadata_store.add_manual(manual_dict)
            logger.info(f"Metadata store built with {len(manuals)} devices")
        
        all_documents = []
        for manual in tqdm(manuals, desc="Processing manuals for vector store"):
            docs = self.process_manual(manual)
            all_documents.extend(docs)
        
        logger.info(f"Created {len(all_documents)} document chunks")
        
        # Extract content and metadata
        contents = [doc['content'] for doc in all_documents]
        metadatas = [doc['metadata'] for doc in all_documents]
        
        # Generate embeddings
        logger.info("Generating embeddings")
        embeddings = self.embedding_manager.embed_texts(contents)
        embeddings_array = np.array(embeddings, dtype='float32')
        
        # Create and populate vector store
        logger.info("Building vector store")
        self.vector_store.create_index()
        self.vector_store.add_vectors(
            embeddings_array,
            all_documents,
            metadatas
        )
        
        logger.info("Vector store built successfully")
    
    def save_vectorstore(self, directory: Optional[Path] = None):
        """
        Save vector store to disk.
        
        Args:
            directory: Directory to save to (defaults to config)
        """
        directory = directory or config.storage.vectorstore_dir
        self.vector_store.save(directory)
    
    def load_vectorstore(self, directory: Optional[Path] = None):
        """
        Load vector store from disk.
        
        Args:
            directory: Directory to load from (defaults to config)
        """
        directory = directory or config.storage.vectorstore_dir
        self.vector_store.load(directory)
    
    def search(self, query: str, k: int = None) -> List[Dict]:
        """
        Search for relevant documents.
        
        Args:
            query: Search query
            k: Number of results (defaults to config)
            
        Returns:
            List of result dictionaries with content, metadata, and score
        """
        k = k or config.rag.top_k_results
        
        # Generate query embedding
        query_embedding = self.embedding_manager.embed_text(query)
        query_vector = np.array(query_embedding, dtype='float32')
        
        # Search vector store
        results = self.vector_store.search(query_vector, k=k)
        
        # Format results
        formatted_results = []
        for doc, meta, distance in results:
            # Convert L2 distance to similarity score (inverse)
            # Lower distance = higher similarity
            similarity = 1 / (1 + distance)
            
            formatted_results.append({
                'content': doc['content'],
                'metadata': meta,
                'similarity_score': similarity,
                'distance': distance
            })
        
        return formatted_results
    
    def get_stats(self) -> Dict:
        """Get pipeline statistics."""
        stats = {
            'embedding_model': self.embedding_manager.model_name,
            'embedding_dimension': self.embedding_manager.get_embedding_dimension(),
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
            **self.vector_store.get_stats()
        }
        
        # Add metadata store stats if available
        if self.use_metadata_store and self.metadata_store:
            stats['metadata_store'] = self.metadata_store.get_stats()
        
        return stats

