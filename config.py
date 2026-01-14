"""
Configuration management for the Manuals Plus scraper and chatbot.
"""
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()


class ScrapingConfig(BaseModel):
    """Configuration for web scraping."""
    
    base_url: str = "https://manuals.plus"
    delay: float = Field(default=2.0, description="Delay between requests in seconds")
    concurrent_requests: int = Field(default=2, description="Max concurrent requests")
    user_agent: str = Field(
        default="Mozilla/5.0 (compatible; ManualsChatbot/1.0)",
        description="User agent string"
    )
    respect_robots_txt: bool = True
    timeout: int = 30


class RAGConfig(BaseModel):
    """Configuration for RAG pipeline."""
    
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace embedding model"
    )
    chunk_size: int = Field(default=500, description="Text chunk size")
    chunk_overlap: int = Field(default=50, description="Chunk overlap size")
    top_k_results: int = Field(default=5, description="Number of results to retrieve")
    llm_model: str = Field(default="gpt-4o-mini", description="OpenAI model name")
    llm_temperature: float = Field(default=0.0, description="LLM temperature")
    vectorstore_backend: str = Field(
        default="faiss",
        description="Vector store backend: 'faiss' or 'qdrant'"
    )
    qdrant_url: Optional[str] = Field(
        default=None,
        description="Qdrant Cloud URL"
    )
    qdrant_api_key: Optional[str] = Field(
        default=None,
        description="Qdrant Cloud API key"
    )
    qdrant_collection_name: str = Field(
        default="manuals",
        description="Qdrant collection name"
    )
    use_agent: bool = Field(
        default=True,
        description="Use agent-based approach instead of direct RAG"
    )


class StorageConfig(BaseModel):
    """Configuration for data storage."""
    
    data_dir: Path = Field(default=Path("./data"), description="Main data directory")
    vectorstore_dir: Path = Field(
        default=Path("./data/vectorstore"),
        description="Vector store directory"
    )
    scraped_data_path: Path = Field(
        default=Path("./data/manuals.jsonl"),
        description="Path to scraped data file"
    )
    metadata_db: Path = Field(
        default=Path("./storage/metadata/manuals.db"),
        description="Path to metadata SQLite database"
    )
    
    def ensure_directories(self):
        """Create directories if they don't exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_db.parent.mkdir(parents=True, exist_ok=True)


class LoggingConfig(BaseModel):
    """Configuration for logging."""
    
    level: str = Field(default="INFO", description="Logging level")
    log_file: Optional[Path] = Field(
        default=Path("./logs/app.log"),
        description="Log file path"
    )
    
    def ensure_log_directory(self):
        """Create log directory if it doesn't exist."""
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)


class AppConfig(BaseModel):
    """Main application configuration."""
    
    scraping: ScrapingConfig = Field(default_factory=ScrapingConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    openai_api_key: Optional[str] = None
    llmlayer_api_key: Optional[str] = None
    
    @classmethod
    def from_env(cls) -> "AppConfig":
        """Load configuration from environment variables."""
        config = cls(
            scraping=ScrapingConfig(
                delay=float(os.getenv("SCRAPING_DELAY", "2.0")),
                concurrent_requests=int(os.getenv("CONCURRENT_REQUESTS", "2")),
                user_agent=os.getenv("USER_AGENT", "Mozilla/5.0 (compatible; ManualsChatbot/1.0)")
            ),
            rag=RAGConfig(
                embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
                chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
                chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
                top_k_results=int(os.getenv("TOP_K_RESULTS", "5")),
                vectorstore_backend=os.getenv("VECTORSTORE_BACKEND", "faiss"),
                qdrant_url=os.getenv("QDRANT_URL"),
                qdrant_api_key=os.getenv("QDRANT_API_KEY"),
                qdrant_collection_name=os.getenv("QDRANT_COLLECTION_NAME", "manuals"),
                use_agent=os.getenv("USE_AGENT", "true").lower() == "true"
            ),
            storage=StorageConfig(
                data_dir=Path(os.getenv("DATA_DIR", "./data")),
                vectorstore_dir=Path(os.getenv("VECTORSTORE_DIR", "./data/vectorstore")),
                scraped_data_path=Path(os.getenv("SCRAPED_DATA_PATH", "./data/manuals.jsonl")),
                metadata_db=Path(os.getenv("STORAGE_METADATA_DB", "./storage/metadata/manuals.db"))
            ),
            logging=LoggingConfig(
                level=os.getenv("LOG_LEVEL", "INFO"),
                log_file=Path(os.getenv("LOG_FILE", "./logs/app.log"))
            ),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            llmlayer_api_key=os.getenv("LLMLAYER_API_KEY")
        )
        
        # Ensure directories exist
        config.storage.ensure_directories()
        config.logging.ensure_log_directory()
        
        return config


# Global configuration instance
config = AppConfig.from_env()

