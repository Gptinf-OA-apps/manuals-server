"""
FastAPI REST API for Manuals.Plus Scraper and Chatbot
"""
import logging
from pathlib import Path
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import config
from utils import setup_logging, validate_environment
from scrapers import SimpleManualsScraper
from rag import RAGPipeline
from rag.metadata_store import MetadataStore
from chatbot import ChatbotEngine
from chatbot.agent_engine import AgentChatbotEngine
from models import ChatResponse as ChatResponseModel, Manual

logger = logging.getLogger(__name__)

# Global instances
chatbot_engine: Optional[ChatbotEngine] = None
agent_engine: Optional[AgentChatbotEngine] = None
scraper: Optional[SimpleManualsScraper] = None
rag_pipeline: Optional[RAGPipeline] = None


def build_metadata_store_from_jsonl():
    """Build metadata store directly from scraped JSONL file (no RAG needed)."""
    import json
    
    jsonl_path = config.storage.scraped_data_path
    if not jsonl_path.exists():
        logger.warning(f"JSONL file not found: {jsonl_path}")
        return False
    
    try:
        logger.info("Building metadata store from scraped manuals...")
        
        # Initialize metadata store
        metadata_store = MetadataStore(str(config.storage.metadata_db))
        
        # Read JSONL file line by line
        manuals_count = 0
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    # Parse JSON line
                    manual_data = json.loads(line)
                    
                    # Convert to Manual object to ensure proper structure
                    manual = Manual.from_dict(manual_data)
                    
                    # Add to metadata store (it expects a dict)
                    manual_dict = manual.to_dict()
                    metadata_store.add_manual(manual_dict)
                    manuals_count += 1
                    
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping invalid JSON on line {line_num}: {e}")
                    continue
                except Exception as e:
                    logger.warning(f"Error processing manual on line {line_num}: {e}")
                    continue
        
        if manuals_count == 0:
            logger.warning("No valid manuals found in JSONL file")
            return False
        
        logger.info(f"✓ Metadata store built with {manuals_count} devices")
        return True
        
    except Exception as e:
        logger.error(f"Error building metadata store: {e}", exc_info=True)
        return False


def try_initialize_agent_engine():
    """Try to initialize agent engine if metadata store exists."""
    global agent_engine
    
    # First, try to build metadata store if it doesn't exist but JSONL does
    if not config.storage.metadata_db.exists():
        logger.info("Metadata store not found, attempting to build from JSONL...")
        if build_metadata_store_from_jsonl():
            logger.info("✓ Metadata store built successfully")
        else:
            logger.warning("Could not build metadata store from JSONL")
            return
    
    if config.storage.metadata_db.exists() and agent_engine is None:
        try:
            validate_environment()
            logger.info("🚀 Initializing agent-based chatbot with LazyRAG")
            logger.info("   └─ No pre-built vector store needed!")
            logger.info("   └─ Embeddings created on-demand when needed")
            agent_engine = AgentChatbotEngine()
            logger.info("✓ Agent chatbot engine initialized with LazyRAG")
        except Exception as e:
            logger.warning(f"Could not initialize agent engine: {e}")
            logger.warning("Agent endpoints will be unavailable.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    setup_logging()
    logger.info("Starting Manuals.Plus API")
    
    global chatbot_engine, agent_engine, scraper, rag_pipeline
    
    # Initialize scraper with parallel workers
    scraper = SimpleManualsScraper(
        max_workers=5,
        output_file=str(config.storage.scraped_data_path),
        incremental_save=True
    )
    logger.info("Scraper initialized (5 parallel workers, incremental save)")
    
    # Initialize RAG pipeline (for optional build-index endpoint)
    rag_pipeline = RAGPipeline()
    logger.info("RAG pipeline initialized (for optional index building)")
    
    # Try to load agent chatbot if metadata store exists
    if config.storage.metadata_db.exists():
        try:
            validate_environment()
            
            logger.info("🚀 Initializing agent-based chatbot with LazyRAG")
            logger.info("   └─ No pre-built vector store needed!")
            logger.info("   └─ Embeddings created on-demand when needed")
            agent_engine = AgentChatbotEngine()
            logger.info("✓ Agent chatbot engine initialized with LazyRAG")
                
        except Exception as e:
            logger.warning(f"Could not initialize chatbot: {e}")
            logger.warning("Chatbot endpoints will be unavailable. Make sure metadata store exists.")
    else:
        logger.warning("⚠️  Metadata store not found. Scrape manuals first to build metadata store.")
        logger.warning("   Chatbot will be unavailable until you scrape some manuals.")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Manuals.Plus API")


app = FastAPI(
    title="Manuals.Plus Scraper & Chatbot API",
    description="""
    ## 🤖 AI-Powered Device Manuals Assistant
    
    This API provides intelligent scraping and question-answering capabilities for device manuals from Manuals.Plus.
    
    ### Features
    - **🔍 Smart Scraping**: Scrape device manuals from various categories
    - **💬 AI Chat**: Ask questions about devices and get intelligent answers
    - **⚡ LazyRAG**: On-demand embeddings - no pre-built index needed!
    - **📊 Statistics**: Monitor system health and performance
    
    ### Quick Start
    1. **Scrape manuals**: Use `/scrape` or `/scrape-all` endpoints (builds metadata automatically)
    2. **Ask questions**: Use `/chat` endpoint immediately - embeddings created on-demand!
    3. **Optional**: Use `/build-index` for traditional pre-built vector store (not required)
    
    ### Authentication
    Requires `OPENAI_API_KEY` environment variable for AI features.
    Optional `LLMLAYER_API_KEY` for faster scraping.
    
    ### Rate Limits
    - Scraping: Limited by source website
    - Chat: Limited by OpenAI API tier
    """,
    version="2.0.0",
    lifespan=lifespan,
    contact={
        "name": "API Support",
        "url": "https://github.com/yourusername/manuals",
    },
    license_info={
        "name": "MIT",
    },
    openapi_tags=[
        {
            "name": "General",
            "description": "Health checks and system information"
        },
        {
            "name": "Scraping",
            "description": "Scrape device manuals from Manuals.Plus"
        },
        {
            "name": "RAG",
            "description": "Build and manage vector store index"
        },
        {
            "name": "Chat",
            "description": "AI-powered question answering"
        },
        {
            "name": "Search",
            "description": "Semantic search in manual database"
        },
        {
            "name": "Agent Tools",
            "description": "AI agent tools available for intelligent question answering"
        },
    ]
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Request/Response Models ====================

class ScrapeRequest(BaseModel):
    """Request model for scraping a single category."""
    category: str = Field(
        ..., 
        description="Category to scrape",
        examples=["home", "electronics", "appliances", "tools"]
    )
    max_pages: Optional[int] = Field(
        None, 
        ge=1,
        description="Maximum number of pages to scrape (default: all)"
    )
    max_manuals: Optional[int] = Field(
        None,
        ge=1,
        description="Maximum number of manuals to scrape (default: all)"
    )
    use_llmlayer: bool = Field(
        False,
        description="Use LLMLayer API for faster scraping (requires API key)"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "category": "electronics",
                "max_pages": 5,
                "max_manuals": 50,
                "use_llmlayer": False
            }
        }


class ScrapeAllRequest(BaseModel):
    """Request model for scraping all categories."""
    categories: Optional[List[str]] = Field(
        None,
        description="List of categories to scrape (default: all available)"
    )
    max_manuals_per_category: Optional[int] = Field(
        None,
        ge=1,
        description="Maximum manuals per category"
    )
    delay_between_categories: int = Field(
        10,
        ge=0,
        le=60,
        description="Delay in seconds between categories"
    )
    use_llmlayer: bool = Field(
        False,
        description="Use LLMLayer API for faster scraping"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "categories": ["home"],
                "max_manuals_per_category": 10,
                "delay_between_categories": 10,
                "use_llmlayer": True
            }
        }


class ScrapeResponse(BaseModel):
    """Response model for scraping operations."""
    status: str = Field(..., description="Operation status")
    message: str = Field(..., description="Human-readable message")
    manuals_scraped: int = Field(..., description="Number of manuals scraped")
    output_file: str = Field(..., description="Path to output file")
    categories_processed: Optional[int] = Field(None, description="Number of categories processed")
    failed_categories: Optional[List[str]] = Field(None, description="List of failed categories")

    class Config:
        json_schema_extra = {
            "example": {
                "status": "success",
                "message": "Successfully scraped 150 manuals",
                "manuals_scraped": 150,
                "output_file": "/app/data/manuals.jsonl",
                "categories_processed": 3,
                "failed_categories": []
            }
        }


class ScrapingStatusResponse(BaseModel):
    """Response model for scraping status."""
    is_scraping: bool = Field(..., description="Whether scraping is in progress")
    current_category: Optional[str] = Field(None, description="Currently scraping category")
    manuals_scraped: int = Field(..., description="Total manuals scraped so far")
    estimated_time_remaining: Optional[int] = Field(None, description="Estimated seconds remaining")


class BuildIndexRequest(BaseModel):
    """Request model for building index."""
    input_file: Optional[str] = Field(None, description="Path to input JSONL file")


class BuildIndexResponse(BaseModel):
    """Response model for building index."""
    status: str
    message: str
    total_manuals: int
    total_vectors: int
    embedding_dimension: int


class ChatRequest(BaseModel):
    """Request model for chat."""
    question: str = Field(..., description="Question about device manuals")
    max_results: Optional[int] = Field(5, ge=1, le=20, description="Number of context documents")
    include_sources: bool = Field(True, description="Include source documents in response")


class ChatSource(BaseModel):
    """Source document in chat response."""
    brand: Optional[str] = None
    title: Optional[str] = None
    url: Optional[str] = None
    content_snippet: str
    relevance_score: Optional[float] = None


class ChatResponse(BaseModel):
    """Response model for chat."""
    answer: str
    query: str
    sources: List[ChatSource] = []


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    chatbot_available: bool
    scraper_available: bool
    vector_store_exists: bool
    vector_count: Optional[int] = None


class StatsResponse(BaseModel):
    """Statistics response."""
    vector_store_stats: dict
    embedding_model: str
    llm_model: str


class AgentToolParameter(BaseModel):
    """Parameter definition for an agent tool."""
    name: str = Field(..., description="Parameter name")
    type: str = Field(..., description="Parameter type")
    description: str = Field(..., description="Parameter description")
    required: bool = Field(True, description="Whether parameter is required")


class AgentTool(BaseModel):
    """Agent tool definition."""
    name: str = Field(..., description="Tool name")
    description: str = Field(..., description="Tool description")
    parameters: List[AgentToolParameter] = Field(default_factory=list, description="Tool parameters")


class AgentToolsResponse(BaseModel):
    """Response model for agent tools list."""
    engine_type: str = Field(..., description="Type of chatbot engine")
    total_tools: int = Field(..., description="Total number of tools")
    tools: List[AgentTool] = Field(..., description="List of available agent tools")


class SearchDevicesRequest(BaseModel):
    """Request model for searching devices."""
    query: str = Field(..., description="Brand or model name to search for", examples=["Samsung", "iPhone"])


class GetDeviceManualRequest(BaseModel):
    """Request model for getting device manual."""
    brand: str = Field(..., description="Device brand name", examples=["Samsung"])
    model: str = Field(..., description="Device model name", examples=["Galaxy S21"])


class SearchManualContentRequest(BaseModel):
    """Request model for searching manual content."""
    brand: str = Field(..., description="Device brand name", examples=["Samsung"])
    model: str = Field(..., description="Device model name", examples=["Galaxy S21"])
    question: str = Field(..., description="Specific question to search for in the manual", examples=["How to set up the device?"])


class ToolResponse(BaseModel):
    """Response model for tool execution."""
    result: str = Field(..., description="Tool execution result")
    success: bool = Field(..., description="Whether the tool executed successfully")


# ==================== API Endpoints ====================

@app.get("/", tags=["General"])
async def root():
    """
    ### API Root
    
    Welcome to the Manuals.Plus API! This endpoint provides an overview of available endpoints.
    
    **📚 Documentation**: Visit `/docs` for interactive Swagger UI
    
    **🚀 Quick Start**:
    1. POST `/scrape` - Scrape manuals
    2. POST `/build-index` - Build vector store
    3. POST `/chat` - Ask questions
    """
    return {
        "name": "Manuals.Plus Scraper & Chatbot API",
        "version": "2.0.0",
        "description": "AI-powered API for scraping device manuals and answering questions",
        "documentation": "/docs",
        "health_check": "/health",
        "endpoints": {
            "scraping": {
                "scrape_category": "POST /scrape",
                "scrape_all": "POST /scrape-all",
                "list_categories": "GET /categories"
            },
            "rag": {
                "build_index": "POST /build-index"
            },
            "ai": {
                "chat": "POST /chat",
                "search": "GET /search",
                "agent_tools": "GET /agent-tools",
                "list_brands": "GET /agent-tools/list-brands",
                "search_devices": "POST /agent-tools/search-devices",
                "get_manual": "POST /agent-tools/get-manual",
                "search_manual": "POST /agent-tools/search-manual",
                "get_specifications": "POST /agent-tools/get-specifications",
                "get_faqs": "POST /agent-tools/get-faqs"
            },
            "system": {
                "health": "GET /health",
                "stats": "GET /stats"
            }
        },
        "github": "https://github.com/yourusername/manuals"
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """
    ### Health check endpoint
    
    Returns the current status of all system components.
    
    **Checks**:
    - API server status
    - Chatbot availability (LazyRAG)
    - Scraper availability  
    - Metadata store existence
    - Device count
    """
    metadata_exists = config.storage.metadata_db.exists()
    device_count = None
    
    # Check agent engine
    if agent_engine:
        try:
            stats = agent_engine.get_stats()
            device_count = stats.get('metadata_store_stats', {}).get('total_devices', 0)
        except Exception:
            pass
    
    return HealthResponse(
        status="healthy",
        chatbot_available=agent_engine is not None,
        scraper_available=scraper is not None,
        vector_store_exists=metadata_exists,  # Now refers to metadata store
        vector_count=device_count  # Now refers to device count
    )


@app.get("/stats", response_model=StatsResponse, tags=["General"])
async def get_stats():
    """
    ### Get system statistics
    
    Returns detailed statistics about the vector store and AI models.
    
    **Includes**:
    - Total vectors in database
    - Embedding dimensions
    - Number of manuals indexed
    - AI model versions
    - Metadata store statistics
    """
    # Try to initialize agent engine if metadata store exists but engine is not initialized
    try_initialize_agent_engine()
    
    active_engine = agent_engine or chatbot_engine
    if not active_engine:
        raise HTTPException(
            status_code=503,
            detail="Chatbot not initialized. Please scrape manuals first to build metadata store."
        )
    
    stats = active_engine.get_stats()
    
    # Handle different stat formats (agent vs standard engine)
    rag_stats = stats.get('rag_stats') or stats.get('lazy_rag_stats', {})
    
    return StatsResponse(
        vector_store_stats=rag_stats,
        embedding_model=config.rag.embedding_model,
        llm_model=config.rag.llm_model
    )


@app.post("/scrape", response_model=ScrapeResponse, tags=["Scraping"])
async def scrape_category(request: ScrapeRequest):
    """
    ### Scrape manuals from a specific category
    
    Scrapes device manuals from a single category on Manuals.Plus and saves them to a JSONL file.
    
    **Available categories**: home, electronics, appliances, tools, automotive, kitchen, audio, 
    video, computer, phone, tv, samsung, lg, bosch, sony, apple, philips, hp, logitech, jbl, 
    ikea, honeywell, vevor
    
    **Note**: Scraping can take several minutes depending on the number of manuals.
    Use `max_manuals` to limit the scraping for testing.
    
    **LLMLayer**: Set `use_llmlayer=true` for faster scraping (requires `LLMLAYER_API_KEY`).
    """
    if not scraper:
        raise HTTPException(status_code=503, detail="Scraper not initialized")
    
    category_url = f"{config.scraping.base_url}/category/{request.category}"
    output_path = config.storage.scraped_data_path
    
    try:
        logger.info(f"Starting scraping for category: {request.category}")
        
        # Choose scraper based on request
        if request.use_llmlayer:
            try:
                from scrapers.llmlayer_scraper import LLMLayerScraper
                
                # Check if API key is available
                if not config.llmlayer_api_key:
                    raise ValueError("LLMLAYER_API_KEY not configured")
                
                llm_scraper = LLMLayerScraper(
                    api_key=config.llmlayer_api_key,
                    output_file=str(output_path),
                    incremental_save=True
                )
                manuals = llm_scraper.scrape_category(
                    category_url,
                    max_pages=request.max_pages,
                    max_manuals=request.max_manuals
                )
            except Exception as e:
                logger.warning(f"LLMLayer scraping failed: {e}. Falling back to standard scraper.")
                manuals = scraper.scrape_category(
                    category_url,
                    max_pages=request.max_pages,
                    max_manuals=request.max_manuals
                )
        else:
            manuals = scraper.scrape_category(
                category_url,
                max_pages=request.max_pages,
                max_manuals=request.max_manuals
            )
        
        logger.info(f"Scraped {len(manuals)} manuals successfully")
        
        # Try to initialize agent engine if metadata store was created/updated
        try_initialize_agent_engine()
        
        return ScrapeResponse(
            status="success",
            message=f"Successfully scraped {len(manuals)} manuals from category '{request.category}'",
            manuals_scraped=len(manuals),
            output_file=str(output_path)
        )
        
    except Exception as e:
        logger.error(f"Error during scraping: {e}")
        raise HTTPException(status_code=500, detail=f"Scraping failed: {str(e)}")


@app.post("/scrape-all", response_model=ScrapeResponse, tags=["Scraping"])
async def scrape_all_categories(request: ScrapeAllRequest):
    """
    ### Scrape manuals from multiple categories
    
    Scrapes device manuals from multiple categories (or all available categories) on Manuals.Plus.
    
    **Warning**: This operation can take a very long time (hours) if scraping all categories
    without limits. It's recommended to:
    - Set `max_manuals_per_category` for testing
    - Use `delay_between_categories` to avoid rate limiting
    - Use `use_llmlayer=true` for faster scraping
    
    **Progress**: Check `/scrape-status` endpoint to monitor progress.
    """
    if not scraper:
        raise HTTPException(status_code=503, detail="Scraper not initialized")
    
    # Default categories if none provided
    all_categories = [
        "home", "electronics", "appliances", "tools", "automotive", "kitchen",
        "audio", "video", "computer", "phone", "tv", "samsung", "lg", "bosch",
        "sony", "apple", "philips", "hp", "logitech", "jbl", "ikea", 
        "honeywell", "vevor"
    ]
    
    categories_to_scrape = request.categories or all_categories
    output_path = config.storage.scraped_data_path
    
    total_manuals = 0
    failed_categories = []
    
    try:
        import time
        
        logger.info(f"Starting bulk scraping for {len(categories_to_scrape)} categories")
        
        for i, category in enumerate(categories_to_scrape, 1):
            try:
                logger.info(f"[{i}/{len(categories_to_scrape)}] Scraping category: {category}")
                
                category_url = f"{config.scraping.base_url}/category/{category}"
                
                # Choose scraper
                if request.use_llmlayer:
                    try:
                        from scrapers.llmlayer_scraper import LLMLayerScraper
                        
                        # Check if API key is available
                        if not config.llmlayer_api_key:
                            raise ValueError("LLMLAYER_API_KEY not configured")
                        
                        llm_scraper = LLMLayerScraper(
                            api_key=config.llmlayer_api_key,
                            output_file=str(output_path),
                            incremental_save=True
                        )
                        manuals = llm_scraper.scrape_category(
                            category_url,
                            max_manuals=request.max_manuals_per_category
                        )
                    except Exception as e:
                        logger.warning(f"LLMLayer failed for {category}: {e}. Using standard scraper.")
                        manuals = scraper.scrape_category(
                            category_url,
                            max_manuals=request.max_manuals_per_category
                        )
                else:
                    manuals = scraper.scrape_category(
                        category_url,
                        max_manuals=request.max_manuals_per_category
                    )
                
                total_manuals += len(manuals)
                logger.info(f"✓ Scraped {len(manuals)} manuals from {category}")
                
                # Delay between categories
                if i < len(categories_to_scrape) and request.delay_between_categories > 0:
                    logger.info(f"Waiting {request.delay_between_categories}s before next category...")
                    time.sleep(request.delay_between_categories)
                    
            except Exception as e:
                logger.error(f"✗ Failed to scrape category {category}: {e}")
                failed_categories.append(category)
                continue
        
        logger.info(f"Bulk scraping complete. Total manuals: {total_manuals}")
        
        # Try to initialize agent engine if metadata store was created/updated
        try_initialize_agent_engine()
        
        return ScrapeResponse(
            status="success" if not failed_categories else "partial_success",
            message=f"Scraped {total_manuals} manuals from {len(categories_to_scrape)} categories",
            manuals_scraped=total_manuals,
            output_file=str(output_path),
            categories_processed=len(categories_to_scrape) - len(failed_categories),
            failed_categories=failed_categories if failed_categories else None
        )
        
    except Exception as e:
        logger.error(f"Error during bulk scraping: {e}")
        raise HTTPException(status_code=500, detail=f"Bulk scraping failed: {str(e)}")


@app.get("/categories", tags=["Scraping"])
async def list_categories():
    """
    ### List all available scraping categories
    
    Returns a list of all categories available for scraping on Manuals.Plus.
    """
    categories = [
        {"name": "home", "description": "Home appliances and devices"},
        {"name": "electronics", "description": "General electronics"},
        {"name": "appliances", "description": "Kitchen and home appliances"},
        {"name": "tools", "description": "Power tools and equipment"},
        {"name": "automotive", "description": "Car and vehicle accessories"},
        {"name": "kitchen", "description": "Kitchen appliances"},
        {"name": "audio", "description": "Audio equipment"},
        {"name": "video", "description": "Video equipment"},
        {"name": "computer", "description": "Computer hardware"},
        {"name": "phone", "description": "Mobile phones and accessories"},
        {"name": "tv", "description": "Televisions"},
        {"name": "samsung", "description": "Samsung products"},
        {"name": "lg", "description": "LG products"},
        {"name": "bosch", "description": "Bosch products"},
        {"name": "sony", "description": "Sony products"},
        {"name": "apple", "description": "Apple products"},
        {"name": "philips", "description": "Philips products"},
        {"name": "hp", "description": "HP products"},
        {"name": "logitech", "description": "Logitech products"},
        {"name": "jbl", "description": "JBL audio products"},
        {"name": "ikea", "description": "IKEA furniture and products"},
        {"name": "honeywell", "description": "Honeywell products"},
        {"name": "vevor", "description": "VEVOR products"}
    ]
    
    return {
        "total_categories": len(categories),
        "categories": categories
    }


@app.post("/build-index", response_model=BuildIndexResponse, tags=["RAG"])
async def build_index(request: BuildIndexRequest = BuildIndexRequest()):
    """
    ### Build traditional vector store index (OPTIONAL)
    
    **⚠️ Note**: This endpoint is OPTIONAL with LazyRAG!
    - The agent uses **on-demand embeddings** - no pre-built index needed
    - Metadata store is built automatically during scraping
    - This endpoint is only useful if you want a traditional pre-built vector store
    
    **When to use this**:
    - If you want to use the old `/search` endpoint
    - If you prefer pre-computed embeddings for all manuals
    - For backwards compatibility with non-agent mode
    
    **Process**:
    1. Loads manuals from JSONL file
    2. Chunks text into manageable pieces
    3. Generates embeddings using OpenAI (expensive!)
    4. Stores vectors in FAISS or Qdrant
    5. Builds metadata database for fast lookups
    
    **Time**: Takes 1-5 minutes depending on number of manuals.
    
    **Cost**: Uses OpenAI API for embeddings (~$0.0001 per 1K tokens).
    
    **With LazyRAG**: Embeddings are created on-demand only when needed, saving time and money!
    """
    global chatbot_engine
    
    if not rag_pipeline:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    input_path = Path(request.input_file) if request.input_file else config.storage.scraped_data_path
    
    if not input_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Input file not found: {input_path}. Please scrape manuals first."
        )
    
    try:
        logger.info("Building vector store index")
        
        # Load manuals
        manuals = rag_pipeline.load_manuals(input_path)
        
        # Build vector store
        rag_pipeline.build_vectorstore(manuals)
        
        # Save vector store
        rag_pipeline.save_vectorstore()
        
        # Get stats
        stats = rag_pipeline.get_stats()
        
        # Re-initialize chatbot with new vector store
        try:
            validate_environment()
            if config.rag.use_agent:
                agent_engine = AgentChatbotEngine()
                logger.info("Agent chatbot engine re-initialized with new vector store")
            else:
                chatbot_engine = ChatbotEngine()
                logger.info("Standard chatbot engine re-initialized with new vector store")
        except Exception as e:
            logger.warning(f"Could not initialize chatbot: {e}")
        
        logger.info("Vector store built successfully")
        
        return BuildIndexResponse(
            status="success",
            message="Vector store built successfully",
            total_manuals=len(manuals),
            total_vectors=stats['total_vectors'],
            embedding_dimension=stats['embedding_dimension']
        )
        
    except Exception as e:
        logger.error(f"Error building index: {e}")
        raise HTTPException(status_code=500, detail=f"Index building failed: {str(e)}")


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """
    ### Ask questions about device manuals
    
    Get AI-powered answers to questions about device setup, troubleshooting, specifications, and more.
    
    **How it works**:
    1. Analyzes your question to determine intent
    2. Uses AI agent to intelligently select appropriate tools (see `/agent-tools` for available tools)
    3. Retrieves device specifications, FAQs, manual content, or searches devices
    4. Generates a comprehensive answer with GPT-4 using retrieved information
    
    **Example questions**:
    - "How do I set up my Samsung TV?"
    - "What are the specifications of the Logitech MX Master 4?"
    - "How to troubleshoot JBL speaker connection issues?"
    - "Compare LG and Samsung refrigerator features"
    - "What Samsung devices do you have?"
    - "Show me devices from Logitech"
    
    **Agent Tools**: The agent has access to 6 intelligent tools:
    - `list_available_brands` - Lists all brands and sample devices
    - `search_devices` - Finds devices by brand/model name
    - `get_device_manual_content` - Retrieves full manual text
    - `search_manual_content` - Semantic search within a device's manual
    - `get_device_specifications` - Gets technical specs
    - `get_device_faqs` - Retrieves FAQ section
    
    See `/agent-tools` endpoint for detailed tool documentation.
    
    **Agent mode**: When enabled (default), uses intelligent tool selection for better answers.
    """
    # Try to initialize agent engine if metadata store exists but engine is not initialized
    try_initialize_agent_engine()
    
    active_engine = agent_engine or chatbot_engine
    if not active_engine:
        raise HTTPException(
            status_code=503,
            detail="Chatbot not available. Please scrape manuals first to build metadata store and ensure OpenAI API key is configured."
        )
    
    try:
        logger.info(f"Processing question: {request.question}")
        
        # Get answer from chatbot (agent or standard)
        if agent_engine:
            # Agent doesn't use max_results parameter directly
            response = agent_engine.answer(request.question)
        else:
            response = chatbot_engine.answer(
            request.question,
            max_results=request.max_results
        )
        
        # Format response
        sources = []
        if request.include_sources:
            for source in response.sources:
                sources.append(ChatSource(
                    brand=source.brand,
                    title=source.title,
                    url=source.url,
                    content_snippet=source.content_snippet,
                    relevance_score=source.relevance_score
                ))
        
        return ChatResponse(
            answer=response.answer,
            query=response.query,
            sources=sources
        )
        
    except Exception as e:
        logger.error(f"Error processing chat request: {e}")
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")


@app.get("/search", tags=["Search"])
async def search_manuals(
    query: str = Query(..., description="Search query", examples=["Samsung TV setup"]),
    limit: int = Query(5, ge=1, le=20, description="Number of results to return")
):
    """
    ### Semantic search in manual database
    
    Search for relevant manual sections using vector similarity without generating an AI answer.
    Useful for finding specific information or debugging the RAG system.
    
    **Returns**: Raw manual excerpts ranked by semantic similarity to your query.
    
    **Use cases**:
    - Find specific manual sections
    - Debug RAG retrieval
    - Get multiple perspectives on a topic
    - Extract raw data for custom processing
    """
    active_engine = agent_engine or chatbot_engine
    if not active_engine:
        raise HTTPException(
            status_code=503,
            detail="Search not available. Please build index first."
        )
    
    try:
        # Use RAG pipeline directly for search
        results = active_engine.rag_pipeline.search(query, k=limit)
        
        return {
            "query": query,
            "results": [
                {
                    "content": result['content'],
                    "brand": result['metadata'].get('brand'),
                    "title": result['metadata'].get('title'),
                    "url": result['metadata'].get('url'),
                    "type": result['metadata'].get('type'),
                    "similarity_score": result['similarity_score']
                }
                for result in results
            ]
        }
        
    except Exception as e:
        logger.error(f"Error during search: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.get("/agent-tools", response_model=AgentToolsResponse, tags=["Agent Tools"])
async def get_agent_tools():
    """
    ### List all available AI agent tools
    
    Returns a comprehensive list of all tools available to the AI agent when answering questions.
    The agent intelligently selects and uses these tools based on the user's question.
    
    **Agent Tools Available**:
    
    1. **list_available_brands** - Get a list of all available brands and sample devices
    2. **search_devices** - Search for devices by brand or model name
    3. **get_device_manual_content** - Get the full manual content for a specific device
    4. **search_manual_content** - Search within a specific device's manual for answers
    5. **get_device_specifications** - Get technical specifications for a device
    6. **get_device_faqs** - Get frequently asked questions for a device
    
    **How Agent Tools Work**:
    - The agent automatically selects the appropriate tool(s) based on your question
    - Tools use fast metadata store queries (no embeddings needed for simple lookups)
    - Long manuals use LazyRAG for on-demand semantic search
    - All tools work together to provide comprehensive answers
    
    **Example**: When you ask "What Samsung devices do you have?", the agent uses:
    - `list_available_brands()` or `search_devices("Samsung")` to find devices
    """
    # Try to initialize agent engine if metadata store exists but engine is not initialized
    try_initialize_agent_engine()
    
    if not agent_engine:
        raise HTTPException(
            status_code=503,
            detail="Agent engine not available. Please ensure metadata store exists and OpenAI API key is configured."
        )
    
    try:
        stats = agent_engine.get_stats()
        engine_type = stats.get('engine_type', 'unknown')
        tools_list = stats.get('tools', [])
        
        # Map tool names to their descriptions and parameters
        tool_descriptions = {
            'list_available_brands': {
                'description': 'Get a list of all available brands and a sample of devices. Use this when the user asks what devices/brands/categories are available, or wants to see examples of what you can help with.',
                'parameters': []
            },
            'search_devices': {
                'description': 'Search for devices by brand or model name. Use this when the user wants to find a specific device or see devices from a particular brand.',
                'parameters': [
                    {'name': 'query', 'type': 'string', 'description': 'Brand or model name to search for', 'required': True}
                ]
            },
            'get_device_manual_content': {
                'description': 'Get the full manual content for a specific device. Use this when you need setup instructions, usage guide, or detailed information about a specific device.',
                'parameters': [
                    {'name': 'brand', 'type': 'string', 'description': 'Device brand name', 'required': True},
                    {'name': 'model', 'type': 'string', 'description': 'Device model name', 'required': True}
                ]
            },
            'search_manual_content': {
                'description': 'Search within a specific device\'s manual for answers to a question. Use this for long manuals when you need specific information like setup steps, troubleshooting, or specific features.',
                'parameters': [
                    {'name': 'brand', 'type': 'string', 'description': 'Device brand name', 'required': True},
                    {'name': 'model', 'type': 'string', 'description': 'Device model name', 'required': True},
                    {'name': 'question', 'type': 'string', 'description': 'Specific question to search for in the manual', 'required': True}
                ]
            },
            'get_device_specifications': {
                'description': 'Get technical specifications for a specific device. Use this when the user asks about specs, features, dimensions, power requirements, etc.',
                'parameters': [
                    {'name': 'brand', 'type': 'string', 'description': 'Device brand name', 'required': True},
                    {'name': 'model', 'type': 'string', 'description': 'Device model name', 'required': True}
                ]
            },
            'get_device_faqs': {
                'description': 'Get frequently asked questions for a specific device. Use this when the user has common questions that might be answered in the FAQ section.',
                'parameters': [
                    {'name': 'brand', 'type': 'string', 'description': 'Device brand name', 'required': True},
                    {'name': 'model', 'type': 'string', 'description': 'Device model name', 'required': True}
                ]
            }
        }
        
        # Build tool list with descriptions
        agent_tools = []
        for tool_name in tools_list:
            tool_info = tool_descriptions.get(tool_name, {
                'description': f'Tool: {tool_name}',
                'parameters': []
            })
            
            parameters = [
                AgentToolParameter(
                    name=param['name'],
                    type=param['type'],
                    description=param['description'],
                    required=param.get('required', True)
                )
                for param in tool_info['parameters']
            ]
            
            agent_tools.append(AgentTool(
                name=tool_name,
                description=tool_info['description'],
                parameters=parameters
            ))
        
        return AgentToolsResponse(
            engine_type=engine_type,
            total_tools=len(agent_tools),
            tools=agent_tools
        )
        
    except Exception as e:
        logger.error(f"Error getting agent tools: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get agent tools: {str(e)}")


@app.get("/agent-tools/list-brands", response_model=ToolResponse, tags=["Agent Tools"])
async def list_available_brands():
    """
    ### List all available brands and sample devices
    
    Get a list of all available brands and a sample of devices from the database.
    Use this to see what brands and devices are available in the system.
    
    **Returns**: Formatted list of brands with device counts and sample devices.
    """
    # Try to initialize agent engine if metadata store exists but engine is not initialized
    try_initialize_agent_engine()
    
    if not agent_engine:
        raise HTTPException(
            status_code=503,
            detail="Agent engine not available. Please ensure metadata store exists."
        )
    
    try:
        metadata_store = agent_engine.metadata_store
        
        # Get all brands
        cursor = metadata_store.conn.cursor()
        cursor.execute("""
            SELECT brand, COUNT(*) as device_count 
            FROM devices 
            GROUP BY brand 
            ORDER BY device_count DESC 
            LIMIT 20
        """)
        brands = cursor.fetchall()
        
        # Get a sample of devices (diverse brands)
        cursor.execute("""
            SELECT brand, title, url 
            FROM devices 
            ORDER BY RANDOM() 
            LIMIT 10
        """)
        sample_devices = cursor.fetchall()
        
        # Format output
        output = [f"I have manuals for {len(brands)} brands with hundreds of devices. Here are some examples:\n"]
        output.append("\n📦 Top Brands:")
        for brand in brands[:10]:
            output.append(f"  • {brand['brand']} ({brand['device_count']} devices)")
        
        output.append("\n\n📱 Sample Devices:")
        for device in sample_devices:
            output.append(f"  • {device['brand']} - {device['title']}")
        
        output.append("\n\nYou can ask me about any specific brand or device!")
        
        return ToolResponse(
            result="\n".join(output),
            success=True
        )
        
    except Exception as e:
        logger.error(f"Error in list_available_brands: {e}")
        return ToolResponse(
            result=f"Error listing brands: {str(e)}",
            success=False
        )


@app.post("/agent-tools/search-devices", response_model=ToolResponse, tags=["Agent Tools"])
async def search_devices(request: SearchDevicesRequest):
    """
    ### Search for devices by brand or model name
    
    Search for devices in the database by brand or model name.
    Returns matching devices with their URLs and available content types.
    
    **Parameters**:
    - `query`: Brand or model name to search for (e.g., "Samsung", "iPhone")
    
    **Returns**: List of matching devices with details.
    """
    # Try to initialize agent engine if metadata store exists but engine is not initialized
    try_initialize_agent_engine()
    
    if not agent_engine:
        raise HTTPException(
            status_code=503,
            detail="Agent engine not available. Please ensure metadata store exists."
        )
    
    try:
        metadata_store = agent_engine.metadata_store
        
        # Try brand search first
        brand_results = metadata_store.search_by_brand(request.query)
        title_results = metadata_store.search_by_title(request.query)
        
        # Combine and deduplicate results
        all_results = {(r['brand'], r['title']): r for r in brand_results + title_results}
        
        if not all_results:
            return ToolResponse(
                result=f"No devices found matching '{request.query}'. Try a different search term or ask for a list of all available brands.",
                success=False
            )
        
        # Format output
        formatted_output = [f"Found {len(all_results)} device(s) matching '{request.query}':\n"]
        for i, ((brand, title), device) in enumerate(all_results.items(), 1):
            formatted_output.append(
                f"{i}. {brand} - {title}\n"
                f"   URL: {device['url']}\n"
                f"   Has specifications: {'Yes' if device['has_specs'] else 'No'}\n"
                f"   Has FAQs: {'Yes' if device['has_faqs'] else 'No'}"
            )
        
        return ToolResponse(
            result="\n".join(formatted_output),
            success=True
        )
        
    except Exception as e:
        logger.error(f"Error in search_devices: {e}")
        return ToolResponse(
            result=f"Error searching devices: {str(e)}",
            success=False
        )


@app.post("/agent-tools/get-manual", response_model=ToolResponse, tags=["Agent Tools"])
async def get_device_manual(request: GetDeviceManualRequest):
    """
    ### Get the full manual content for a specific device
    
    Retrieve the complete manual content for a device. For short manuals (<5000 chars),
    returns the full text. For longer manuals, suggests using the search-manual endpoint
    with a specific question.
    
    **Parameters**:
    - `brand`: Device brand name (e.g., "Samsung")
    - `model`: Device model name (e.g., "Galaxy S21")
    
    **Returns**: Full manual content (if short) or recommendation to use search endpoint.
    """
    # Try to initialize agent engine if metadata store exists but engine is not initialized
    try_initialize_agent_engine()
    
    if not agent_engine:
        raise HTTPException(
            status_code=503,
            detail="Agent engine not available. Please ensure metadata store exists."
        )
    
    try:
        metadata_store = agent_engine.metadata_store
        RAG_THRESHOLD = 5000
        
        # Get device from metadata store
        device = metadata_store.get_device(request.brand, request.model)
        
        if not device:
            return ToolResponse(
                result=f"No manual found for {request.brand} {request.model}. Try searching for devices first to find the exact name.",
                success=False
            )
        
        text_length = device['text_length']
        device_id = device['id']
        device_title = device['title']
        
        # If manual is short, return full text directly
        if text_length < RAG_THRESHOLD:
            full_text = device['full_text']
            
            # Also get specs and FAQs
            specs = metadata_store.get_specifications(device_id)
            faqs = metadata_store.get_faqs(device_id)
            
            output = [f"Manual for {request.brand} {request.model}:\n"]
            output.append(full_text)
            
            if specs:
                output.append("\n\nSpecifications:")
                for key, value in specs.items():
                    output.append(f"- {key}: {value}")
            
            if faqs:
                output.append("\n\nFrequently Asked Questions:")
                for faq in faqs:
                    output.append(f"Q: {faq['question']}")
                    output.append(f"A: {faq['answer']}")
            
            return ToolResponse(
                result="\n".join(output),
                success=True
            )
        else:
            # Manual is long, suggest using search endpoint
            return ToolResponse(
                result=f"Manual for {request.brand} {request.model} is quite long ({text_length} characters). Please use the /agent-tools/search-manual endpoint with a specific question (e.g., 'how to set up', 'troubleshooting', etc.) to get targeted information.",
                success=True
            )
        
    except Exception as e:
        logger.error(f"Error in get_device_manual: {e}")
        return ToolResponse(
            result=f"Error getting manual content: {str(e)}",
            success=False
        )


@app.post("/agent-tools/search-manual", response_model=ToolResponse, tags=["Agent Tools"])
async def search_manual_content(request: SearchManualContentRequest):
    """
    ### Search within a specific device's manual for answers
    
    Perform semantic search within a device's manual to find answers to specific questions.
    Uses LazyRAG for on-demand embedding and semantic search.
    
    **Parameters**:
    - `brand`: Device brand name (e.g., "Samsung")
    - `model`: Device model name (e.g., "Galaxy S21")
    - `question`: Specific question to search for (e.g., "How to set up the device?")
    
    **Returns**: Relevant manual sections matching the question, ranked by relevance.
    """
    # Try to initialize agent engine if metadata store exists but engine is not initialized
    try_initialize_agent_engine()
    
    if not agent_engine:
        raise HTTPException(
            status_code=503,
            detail="Agent engine not available. Please ensure metadata store exists and OpenAI API key is configured."
        )
    
    try:
        metadata_store = agent_engine.metadata_store
        lazy_rag = agent_engine.lazy_rag
        
        # Get device from metadata store
        device = metadata_store.get_device(request.brand, request.model)
        if not device:
            return ToolResponse(
                result=f"No manual found for {request.brand} {request.model}.",
                success=False
            )
        
        device_id = device['id']
        device_title = device['title']
        device_url = device['url']
        full_text = device['full_text']
        
        # Get sections for structured search
        sections = metadata_store.get_sections(device_id)
        
        # Use LazyRAG to search on-demand
        if sections and len(sections) > 1:
            # Search in structured sections
            results = lazy_rag.search_in_sections(sections, request.question, k=5)
        else:
            # Search in full text
            metadata = {
                'brand': request.brand,
                'title': device_title,
                'url': device_url,
                'type': 'manual'
            }
            results = lazy_rag.search_in_text(full_text, request.question, k=5, metadata=metadata)
        
        if not results:
            return ToolResponse(
                result=f"No relevant information found about '{request.question}' for {request.brand} {request.model}.",
                success=False
            )
        
        # Format results
        formatted_output = [f"Relevant information about '{request.question}' for {request.brand} {request.model}:\n"]
        
        for i, result in enumerate(results, 1):
            content = result.get('content', '')
            score = result.get('similarity_score', 0)
            result_metadata = result.get('metadata', {})
            
            section_info = ""
            if 'heading' in result_metadata:
                section_info = f"Section: {result_metadata['heading']}\n"
            
            formatted_output.append(
                f"\n--- Result {i} (relevance: {score:.3f}) ---\n"
                f"{section_info}"
                f"{content}\n"
            )
        
        return ToolResponse(
            result="\n".join(formatted_output),
            success=True
        )
        
    except Exception as e:
        logger.error(f"Error in search_manual_content: {e}")
        return ToolResponse(
            result=f"Error searching manual content: {str(e)}",
            success=False
        )


@app.post("/agent-tools/get-specifications", response_model=ToolResponse, tags=["Agent Tools"])
async def get_device_specifications(request: GetDeviceManualRequest):
    """
    ### Get technical specifications for a specific device
    
    Retrieve technical specifications for a device, including features, dimensions,
    power requirements, and other technical details.
    
    **Parameters**:
    - `brand`: Device brand name (e.g., "Samsung")
    - `model`: Device model name (e.g., "Galaxy S21")
    
    **Returns**: Technical specifications formatted as key-value pairs.
    """
    # Try to initialize agent engine if metadata store exists but engine is not initialized
    try_initialize_agent_engine()
    
    if not agent_engine:
        raise HTTPException(
            status_code=503,
            detail="Agent engine not available. Please ensure metadata store exists."
        )
    
    try:
        metadata_store = agent_engine.metadata_store
        
        # Get device from metadata store
        device = metadata_store.get_device(request.brand, request.model)
        
        if not device:
            return ToolResponse(
                result=f"No device found for {request.brand} {request.model}. Try searching for devices first.",
                success=False
            )
        
        device_id = device['id']
        specs = metadata_store.get_specifications(device_id)
        
        if not specs:
            return ToolResponse(
                result=f"No specifications available for {request.brand} {request.model}.",
                success=False
            )
        
        # Format output
        output = [f"Technical Specifications for {request.brand} {request.model}:\n"]
        for key, value in specs.items():
            output.append(f"• {key}: {value}")
        
        output.append(f"\nSource: {device['url']}")
        
        return ToolResponse(
            result="\n".join(output),
            success=True
        )
        
    except Exception as e:
        logger.error(f"Error in get_device_specifications: {e}")
        return ToolResponse(
            result=f"Error getting specifications: {str(e)}",
            success=False
        )


@app.post("/agent-tools/get-faqs", response_model=ToolResponse, tags=["Agent Tools"])
async def get_device_faqs(request: GetDeviceManualRequest):
    """
    ### Get frequently asked questions for a specific device
    
    Retrieve the FAQ section for a device, containing common questions and answers
    about the device.
    
    **Parameters**:
    - `brand`: Device brand name (e.g., "Samsung")
    - `model`: Device model name (e.g., "Galaxy S21")
    
    **Returns**: List of frequently asked questions with answers.
    """
    # Try to initialize agent engine if metadata store exists but engine is not initialized
    try_initialize_agent_engine()
    
    if not agent_engine:
        raise HTTPException(
            status_code=503,
            detail="Agent engine not available. Please ensure metadata store exists."
        )
    
    try:
        metadata_store = agent_engine.metadata_store
        
        device = metadata_store.get_device(request.brand, request.model)
        
        if not device:
            return ToolResponse(
                result=f"No device found for {request.brand} {request.model}.",
                success=False
            )
        
        device_id = device['id']
        faqs = metadata_store.get_faqs(device_id)
        
        if not faqs:
            return ToolResponse(
                result=f"No FAQs available for {request.brand} {request.model}.",
                success=False
            )
        
        # Format output
        output = [f"Frequently Asked Questions for {request.brand} {request.model}:\n"]
        for i, faq in enumerate(faqs, 1):
            output.append(f"\nQ{i}: {faq['question']}")
            output.append(f"A{i}: {faq['answer']}")
        
        return ToolResponse(
            result="\n".join(output),
            success=True
        )
        
    except Exception as e:
        logger.error(f"Error in get_device_faqs: {e}")
        return ToolResponse(
            result=f"Error getting FAQs: {str(e)}",
            success=False
        )


# ==================== Run Server ====================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

