# Manuals.Plus Scraper & AI Chatbot

A comprehensive, production-ready application for scraping device manuals from [manuals.plus](https://manuals.plus) and building an AI-powered chatbot using RAG (Retrieval Augmented Generation) to answer questions about devices.

## Features

- **Web Scraping**: Two scraping implementations (Scrapy and BeautifulSoup)
- **Smart Data Extraction**: Extracts manuals, specifications, FAQs, and safety information
- **⚡ LazyRAG**: On-demand embeddings - no pre-built index needed!
- **AI Chatbot**: GPT-powered chatbot that answers questions about device manuals
- **🆕 Agent-Based Intelligence**: Smart agent that decides when to search vs. respond directly
- **📊 Metadata Store**: Fast SQLite queries for instant device lookups
- **Production Ready**: Proper logging, error handling, and configuration management
- **Scalable Architecture**: Modular design for easy extension and maintenance

## Project Structure

```
manuals/
├── config.py                  # Configuration management
├── models.py                  # Data models (Pydantic)
├── utils.py                   # Utility functions
├── main.py                    # CLI entry point
├── scrapers/
│   ├── __init__.py
│   ├── simple_scraper.py      # BeautifulSoup scraper
│   └── scrapy_spider.py       # Scrapy spider
├── rag/
│   ├── __init__.py
│   ├── embeddings.py          # Embedding management
│   ├── vectorstore.py         # FAISS vector store
│   └── pipeline.py            # RAG pipeline
├── chatbot/
│   ├── __init__.py
│   ├── prompts.py             # Prompt templates
│   ├── engine.py              # Standard chatbot engine
│   ├── agent_engine.py        # 🆕 Agent-based chatbot engine
│   └── agent_tools.py         # 🆕 LangChain tools for agent
├── requirements.txt           # Python dependencies
├── .gitignore
└── README.md
```

## Installation

### 🐳 Docker (Recommended)

The easiest way to run the application:

```bash
# Quick start (5 minutes)
cp env.example .env
# Edit .env and add your OPENAI_API_KEY
docker-compose up -d
```

**See [DOCKER_QUICKSTART.md](DOCKER_QUICKSTART.md) for complete guide.**

### 📦 Manual Installation

#### Prerequisites

- Python 3.8 or higher
- pip package manager
- OpenAI API key

### Setup

1. **Clone or navigate to the project directory:**

```bash
cd /Users/denystsebulya/Desktop/manuals
```

2. **Create a virtual environment:**

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**

```bash
pip install -r requirements.txt
```

4. **Configure environment:**

Create a `.env` file in the project root:

```env
# OpenAI API Configuration
OPENAI_API_KEY=your_openai_api_key_here

# Agent Configuration (optional)
USE_AGENT=true  # Enable intelligent agent-based chatbot (default: true)

# Scraping Configuration (optional)
SCRAPING_DELAY=2
CONCURRENT_REQUESTS=2

# Storage Paths (optional)
DATA_DIR=./data
VECTORSTORE_DIR=./data/vectorstore
```

## Usage

The application provides **two interfaces**:

1. **FastAPI REST API** (recommended for production) - See [API_GUIDE.md](API_GUIDE.md)
2. **Command Line Interface** - Direct terminal usage

> **🆕 Agent Mode**: By default, the chatbot uses an intelligent agent that decides when to search the manual database. This provides more natural conversations and better handles greetings, clarifications, and ambiguous queries. See [AGENT_IMPLEMENTATION.md](AGENT_IMPLEMENTATION.md) for details.

### FastAPI REST API

Start the API server:

```bash
python api.py
```

Or with uvicorn:

```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Access interactive documentation at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

**Quick API Example:**

```bash
# Scrape manuals
curl -X POST "http://localhost:8000/scrape" \
  -H "Content-Type: application/json" \
  -d '{"category": "home", "max_pages": 3}'

# Build index
curl -X POST "http://localhost:8000/build-index"

# Ask a question
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I clean my dishwasher filter?"}'
```

For complete API documentation, see **[API_GUIDE.md](API_GUIDE.md)**.

### Command Line Interface

The application provides three main commands: `scrape`, `build-index`, and `chat`.

### 1. Scrape Manuals

Scrape device manuals from a specific category:

```bash
python main.py scrape --category home --max-pages 3 --max-manuals 50
```

**Options:**
- `--category`: Category name (e.g., "home", "navigation", "television")
- `--max-pages`: Maximum number of pages to scrape (optional)
- `--max-manuals`: Maximum number of manuals to scrape (optional)
- `--output`: Output file path (default: `./data/manuals.jsonl`)

**Examples:**

```bash
# Scrape home appliances
python main.py scrape --category home --max-pages 5

# Scrape navigation devices
python main.py scrape --category navigation --max-manuals 100

# Custom output path
python main.py scrape --category television --output my_manuals.jsonl
```

### 2. Build Vector Store Index

Process scraped manuals and build a searchable vector store:

```bash
python main.py build-index
```

**Options:**
- `--input`: Input JSONL file (default: `./data/manuals.jsonl`)
- `--output`: Output directory for vector store (default: `./data/vectorstore`)

**Examples:**

```bash
# Build index from default location
python main.py build-index

# Custom input/output
python main.py build-index --input my_manuals.jsonl --output my_vectorstore
```

### 3. Chat with AI Assistant

Ask questions about device manuals:

```bash
python main.py chat
```

**Interactive Mode:**

```bash
python main.py chat

# Then type questions:
You: How do I set my LG AC to cooling mode?
Assistant: To set your LG air conditioner to cooling mode...
```

**Single Question Mode:**

```bash
python main.py chat --question "How do I troubleshoot error E1 on my washer?"
```

**Show Sources:**

```bash
python main.py chat --question "What temperature should I set?" --show-sources
```

**Options:**
- `--question`: Ask a single question (non-interactive mode)
- `--show-sources`: Display source documents with answers
- `--vectorstore`: Path to vector store directory (optional)

## Complete Workflow Example

Here's a complete example from scraping to chatting:

```bash
# Step 1: Scrape home appliance manuals
python main.py scrape --category home --max-pages 5 --max-manuals 100

# Step 2: Build the vector store index
python main.py build-index

# Step 3: Start chatting
python main.py chat

# Or ask a specific question
python main.py chat --question "How do I clean my dishwasher filter?" --show-sources
```

## Advanced Usage

### Using Scrapy Spider Directly

For more advanced scraping with Scrapy:

```bash
# Create scrapy.cfg in project root
scrapy crawl manualsplus -o manuals.jsonl
```

### Custom Configuration

Modify `config.py` or use environment variables to customize:

- **Embedding model**: Change `EMBEDDING_MODEL` for different embedding models
- **LLM model**: Change `llm_model` in RAGConfig for different OpenAI models
- **Chunk size**: Adjust `CHUNK_SIZE` and `CHUNK_OVERLAP` for different text chunking
- **Search results**: Change `TOP_K_RESULTS` to retrieve more/fewer context documents

### Programmatic API

Use the components programmatically in your own code:

```python
from scrapers import SimpleManualsScraper
from rag import RAGPipeline
from chatbot import AgentChatbotEngine  # or ChatbotEngine for classic RAG

# Scrape manuals
scraper = SimpleManualsScraper()
manuals = scraper.scrape_category(
    "https://manuals.plus/category/home",
    max_pages=3
)
scraper.save_manuals(manuals, "manuals.jsonl")

# Build index
pipeline = RAGPipeline()
manuals = pipeline.load_manuals("manuals.jsonl")
pipeline.build_vectorstore(manuals)
pipeline.save_vectorstore("./vectorstore")

# Chat with Agent (recommended)
agent = AgentChatbotEngine(vectorstore_path="./vectorstore")
response = agent.answer("How do I reset my device?")
print(response.answer)

# Or use classic RAG
# chatbot = ChatbotEngine(vectorstore_path="./vectorstore")
# response = chatbot.answer("How do I reset my device?")
```

### Testing the Agent

Test the agent implementation with various query types:

```bash
python test_agent.py
```

This will test:
- Greetings (should NOT use tools)
- Ambiguous queries (should ask for clarification)
- Specific device questions (SHOULD use tools)
- Troubleshooting queries
- Specifications queries
- Brand searches

## Architecture

### Scraping Layer

- **SimpleManualsScraper**: Sequential scraper using BeautifulSoup and Requests
  - Rate limiting and respectful crawling
  - Robust error handling
  - Extracts: title, brand, content, specs, FAQs, PDFs
  
- **ManualsPlusSpider**: Parallel scraper using Scrapy
  - Efficient crawling with automatic link following
  - Respects robots.txt
  - Built-in retry mechanisms

### RAG Pipeline

1. **Text Processing**: Chunks manuals into overlapping segments
2. **Embeddings**: Uses sentence-transformers for semantic embeddings
3. **Vector Store**: FAISS for efficient similarity search
4. **Retrieval**: Returns top-K most relevant chunks for queries

### Chatbot Layer

1. **Query Processing**: Embeds user question
2. **Context Retrieval**: Finds relevant manual excerpts
3. **Prompt Engineering**: Formats context and question
4. **LLM Generation**: Uses GPT to generate answers
5. **Source Attribution**: Returns sources with answers

## Configuration Reference

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key (required) | - |
| `USE_AGENT` | Use agent-based chatbot | true |
| `SCRAPING_DELAY` | Delay between requests (seconds) | 2.0 |
| `CONCURRENT_REQUESTS` | Max concurrent requests | 2 |
| `EMBEDDING_MODEL` | HuggingFace embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| `CHUNK_SIZE` | Text chunk size (chars) | 500 |
| `CHUNK_OVERLAP` | Chunk overlap (chars) | 50 |
| `TOP_K_RESULTS` | Number of search results | 5 |
| `DATA_DIR` | Data directory | ./data |
| `LOG_LEVEL` | Logging level | INFO |

### Data Models

The application uses Pydantic models for data validation:

- **Manual**: Complete manual document with metadata
- **ContentSection**: Manual section with heading and content
- **FAQ**: Question-answer pair
- **ChatQuery**: User query
- **ChatResponse**: AI response with sources

## Troubleshooting

### Common Issues

**1. Import Error: No module named 'config'**
```bash
# Make sure you're in the project directory and have activated the virtual environment
source venv/bin/activate
```

**2. OpenAI API Error**
```bash
# Check your API key is set correctly
export OPENAI_API_KEY=your_key_here
```

**3. Vector store not found**
```bash
# Make sure to build the index first
python main.py build-index
```

**4. Scraping blocked or slow**
```bash
# Increase delay in .env
SCRAPING_DELAY=5
```

## Best Practices

### Ethical Scraping

- Respect robots.txt (enabled by default)
- Use appropriate delays (2-5 seconds recommended)
- Limit concurrent requests (1-2 recommended)
- Monitor for rate limiting or CAPTCHAs
- Only scrape publicly available data
- Manuals.plus allows scraping per their policy

### Performance Optimization

- **Scraping**: Use Scrapy for large-scale scraping
- **Embeddings**: Use GPU if available (install `faiss-gpu`)
- **Storage**: Consider PostgreSQL + pgvector for production
- **Caching**: Cache LLM responses for common questions

### Production Deployment

- Set up proper logging and monitoring
- Use environment variables for secrets
- Implement rate limiting on API endpoints
- Set up database backups for vector store
- Consider using cloud vector databases (Pinecone, Weaviate)

## License

This project is for educational purposes. Ensure you comply with manuals.plus terms of service and robots.txt.

## Contributing

Contributions are welcome! Please ensure code follows PEP 8 and includes appropriate tests.

## Support

For issues or questions, please check existing issues or create a new one.

---

**Built with:**
- Python
- Scrapy & BeautifulSoup
- LangChain
- OpenAI GPT
- FAISS
- Sentence Transformers

