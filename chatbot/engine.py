"""
Chatbot engine for answering questions using RAG
"""
import logging
from typing import List, Optional
from pathlib import Path

from openai import OpenAI

from config import config
from models import ChatQuery, ChatResponse, ChatSource
from rag import RAGPipeline
from .prompts import PromptTemplate

logger = logging.getLogger(__name__)


class ChatbotEngine:
    """Main chatbot engine combining RAG and LLM."""
    
    def __init__(
        self,
        vectorstore_path: Optional[Path] = None,
        api_key: Optional[str] = None
    ):
        """
        Initialize chatbot engine.
        
        Args:
            vectorstore_path: Path to vector store (defaults to config)
            api_key: OpenAI API key (defaults to config)
        """
        self.api_key = api_key or config.openai_api_key
        if not self.api_key:
            raise ValueError("OpenAI API key must be provided or set in config")
        
        # Initialize OpenAI client
        self.client = OpenAI(api_key=self.api_key)
        
        # Initialize RAG pipeline
        logger.info("Initializing RAG pipeline")
        self.rag_pipeline = RAGPipeline()
        
        # Load vector store
        if config.rag.vectorstore_backend == "qdrant":
            logger.info(f"Loading Qdrant collection '{config.rag.qdrant_collection_name}'")
        else:
            vectorstore_path = vectorstore_path or config.storage.vectorstore_dir
            logger.info(f"Loading vector store from {vectorstore_path}")
        
        try:
            # For Qdrant, path is ignored; for FAISS, it's used
            self.rag_pipeline.load_vectorstore(vectorstore_path)
            # Get stats
            stats = self.rag_pipeline.get_stats()
            logger.info(f"Loaded vector store with {stats['total_vectors']} vectors")
        except FileNotFoundError as e:
            logger.error(str(e))
            raise
        
        self.prompt_template = PromptTemplate()
    
    def answer(
        self,
        question: str,
        max_results: int = None,
        stream: bool = False
    ) -> ChatResponse:
        """
        Answer a question using RAG.
        
        Args:
            question: User's question
            max_results: Number of context documents to retrieve
            stream: Whether to stream the response (not implemented)
            
        Returns:
            ChatResponse object
        """
        logger.info(f"Processing question: {question}")
        
        # Retrieve relevant documents
        max_results = max_results or config.rag.top_k_results
        search_results = self.rag_pipeline.search(question, k=max_results)
        
        logger.info(f"Retrieved {len(search_results)} relevant documents")
        
        # Build prompt
        messages = self.prompt_template.build_messages(question, search_results)
        
        # Call LLM
        logger.info("Calling LLM")
        try:
            response = self.client.chat.completions.create(
                model=config.rag.llm_model,
                messages=messages,
                temperature=config.rag.llm_temperature,
                max_tokens=1000
            )
            
            answer = response.choices[0].message.content
            logger.info("LLM response received")
            
        except Exception as e:
            logger.error(f"Error calling LLM: {e}")
            answer = f"Sorry, I encountered an error while processing your question: {str(e)}"
        
        # Format sources
        sources = []
        for result in search_results:
            metadata = result.get('metadata', {})
            sources.append(ChatSource(
                brand=metadata.get('brand'),
                title=metadata.get('title'),
                url=metadata.get('url'),
                content_snippet=result['content'][:200] + "...",
                relevance_score=result.get('similarity_score')
            ))
        
        return ChatResponse(
            answer=answer,
            sources=sources,
            query=question
        )
    
    def answer_batch(self, questions: List[str]) -> List[ChatResponse]:
        """
        Answer multiple questions.
        
        Args:
            questions: List of questions
            
        Returns:
            List of ChatResponse objects
        """
        responses = []
        for question in questions:
            response = self.answer(question)
            responses.append(response)
        return responses
    
    def get_stats(self) -> dict:
        """Get chatbot statistics."""
        return {
            'llm_model': config.rag.llm_model,
            'rag_stats': self.rag_pipeline.get_stats()
        }

