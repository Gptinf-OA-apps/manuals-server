"""
Lazy/On-Demand RAG - Only embed when needed, don't persist
"""
import logging
from typing import List, Dict, Any
import numpy as np
from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)


class LazyRAG:
    """
    On-demand RAG that embeds content only when needed.
    No persistent vector store - everything is ephemeral per request.
    """
    
    def __init__(self, embedding_model: str = "text-embedding-3-small", chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize lazy RAG.
        
        Args:
            embedding_model: OpenAI embedding model to use
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        logger.info(f"✓ LazyRAG initialized (model: {embedding_model}, no persistent storage)")
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            
            # Try to break at sentence boundary
            if end < len(text):
                last_period = chunk.rfind('.')
                last_newline = chunk.rfind('\n')
                break_point = max(last_period, last_newline)
                
                if break_point > self.chunk_size * 0.5:  # Only break if we're past halfway
                    chunk = chunk[:break_point + 1]
                    end = start + break_point + 1
            
            chunks.append(chunk.strip())
            start = end - self.chunk_overlap
        
        return chunks
    
    def search_in_text(self, text: str, query: str, k: int = 5, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Search within a text using on-demand embeddings.
        This is the core lazy RAG function - embeds on-the-fly, doesn't persist.
        
        Args:
            text: Full text to search in (e.g., a manual)
            query: Search query
            k: Number of results to return
            metadata: Optional metadata to attach to results
            
        Returns:
            List of search results with content and similarity scores
        """
        logger.info(f"🔍 [LazyRAG] Starting on-demand search")
        logger.info(f"   └─ Text length: {len(text):,} characters")
        logger.info(f"   └─ Query: '{query}'")
        
        try:
            # Step 1: Chunk the text
            chunks = self.chunk_text(text)
            logger.info(f"   └─ Split into {len(chunks)} chunks")
            
            if not chunks:
                logger.warning(f"   └─ ❌ No chunks created")
                return []
            
            # Step 2: Embed query (1 API call)
            logger.info(f"   └─ Embedding query...")
            query_embedding = self.embeddings.embed_query(query)
            query_vector = np.array(query_embedding)
            
            # Step 3: Embed all chunks (1 batch API call)
            logger.info(f"   └─ Embedding {len(chunks)} chunks...")
            chunk_embeddings = self.embeddings.embed_documents(chunks)
            chunk_vectors = np.array(chunk_embeddings)
            
            logger.info(f"   └─ ✓ Embeddings created (dimension: {len(query_embedding)})")
            
            # Step 4: Calculate cosine similarity
            # Normalize vectors
            query_norm = query_vector / np.linalg.norm(query_vector)
            chunk_norms = chunk_vectors / np.linalg.norm(chunk_vectors, axis=1, keepdims=True)
            
            # Compute similarities
            similarities = np.dot(chunk_norms, query_norm)
            
            # Step 5: Get top-k results
            top_k_indices = np.argsort(similarities)[-k:][::-1]
            
            logger.info(f"   └─ ✓ Found top {k} matches")
            
            # Format results
            results = []
            for idx in top_k_indices:
                score = float(similarities[idx])
                chunk_content = chunks[idx]
                
                result = {
                    'content': chunk_content,
                    'similarity_score': score,
                    'metadata': metadata or {}
                }
                results.append(result)
                
                logger.info(f"      ├─ Match: score={score:.3f}, length={len(chunk_content)} chars")
            
            logger.info(f"   └─ ✅ LazyRAG search complete (ephemeral, not saved)")
            return results
            
        except Exception as e:
            logger.error(f"   └─ ❌ Error in lazy RAG search: {e}")
            raise
    
    def search_in_sections(self, sections: List[Dict[str, str]], query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Search within structured sections (like manual sections with headings).
        
        Args:
            sections: List of sections, each with 'heading' and 'content'
            query: Search query
            k: Number of results to return
            
        Returns:
            List of search results with section info
        """
        logger.info(f"🔍 [LazyRAG] Searching in {len(sections)} sections")
        
        try:
            # Combine sections into searchable text with markers
            section_texts = []
            section_metadata = []
            
            for i, section in enumerate(sections):
                heading = section.get('heading', f'Section {i+1}')
                content = section.get('content', '')
                
                # Create searchable text with heading context
                section_text = f"{heading}\n\n{content}"
                section_texts.append(section_text)
                section_metadata.append({
                    'section_number': i + 1,
                    'heading': heading,
                    'type': 'section'
                })
            
            # Embed query
            query_embedding = self.embeddings.embed_query(query)
            query_vector = np.array(query_embedding)
            
            # Embed all sections
            logger.info(f"   └─ Embedding {len(section_texts)} sections...")
            section_embeddings = self.embeddings.embed_documents(section_texts)
            section_vectors = np.array(section_embeddings)
            
            # Calculate similarities
            query_norm = query_vector / np.linalg.norm(query_vector)
            section_norms = section_vectors / np.linalg.norm(section_vectors, axis=1, keepdims=True)
            similarities = np.dot(section_norms, query_norm)
            
            # Get top-k
            top_k_indices = np.argsort(similarities)[-k:][::-1]
            
            results = []
            for idx in top_k_indices:
                score = float(similarities[idx])
                
                result = {
                    'content': sections[idx].get('content', ''),
                    'similarity_score': score,
                    'metadata': section_metadata[idx]
                }
                results.append(result)
            
            logger.info(f"   └─ ✅ Found {len(results)} relevant sections")
            return results
            
        except Exception as e:
            logger.error(f"   └─ ❌ Error in section search: {e}")
            raise
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the lazy RAG."""
        return {
            'type': 'lazy_rag',
            'embedding_model': self.embedding_model,
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
            'persistent_storage': False,
            'note': 'Embeddings created on-demand, not persisted'
        }

