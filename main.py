"""
Main entry point for the Manuals.Plus scraper and chatbot
"""
import argparse
import logging
from pathlib import Path

from config import config
from utils import setup_logging, validate_environment, print_banner
from scrapers import SimpleManualsScraper
from rag import RAGPipeline
from chatbot import ChatbotEngine

logger = logging.getLogger(__name__)


def scrape_command(args):
    """Execute scraping command."""
    logger.info("Starting scraping operation")
    
    # Initialize scraper with language filtering enabled by default
    filter_english = not args.no_filter if hasattr(args, 'no_filter') else True
    max_workers = args.workers if hasattr(args, 'workers') else 5
    skip_existing = not args.no_skip if hasattr(args, 'no_skip') else True
    
    scraper = SimpleManualsScraper(
        filter_english=filter_english,
        english_confidence=0.7,
        max_workers=max_workers,
        skip_existing=skip_existing
    )
    
    # Load existing URLs if skip_existing is enabled
    output_path = args.output or config.storage.scraped_data_path
    if skip_existing:
        existing_count = scraper.load_existing_urls(str(output_path))
        if existing_count > 0:
            logger.info(f"Will skip {existing_count} already-scraped manuals")
    
    if args.category:
        # Scrape specific category
        category_url = f"{config.scraping.base_url}/category/{args.category}"
        manuals = scraper.scrape_category(
            category_url,
            max_pages=args.max_pages,
            max_manuals=args.max_manuals
        )
    else:
        logger.error("Please specify --category")
        return
    
    # Save results
    output_path = args.output or config.storage.scraped_data_path
    scraper.save_manuals(manuals, output_path)
    
    logger.info(f"Scraping complete. Saved {len(manuals)} manuals to {output_path}")


def build_index_command(args):
    """Execute build index command."""
    logger.info("Building vector store index")
    
    # Load manuals
    input_path = args.input or config.storage.scraped_data_path
    
    if not Path(input_path).exists():
        logger.error(f"Input file not found: {input_path}")
        return
    
    # Initialize RAG pipeline
    pipeline = RAGPipeline()
    manuals = pipeline.load_manuals(Path(input_path))
    
    # Build vector store
    pipeline.build_vectorstore(manuals)
    
    # Save vector store
    output_dir = args.output or config.storage.vectorstore_dir
    pipeline.save_vectorstore(Path(output_dir))
    
    # Print stats
    stats = pipeline.get_stats()
    logger.info("Index built successfully")
    logger.info(f"Total vectors: {stats['total_vectors']}")
    logger.info(f"Embedding dimension: {stats['embedding_dimension']}")


def chat_command(args):
    """Execute chat command."""
    logger.info("Starting chatbot")
    
    # Initialize chatbot
    vectorstore_path = args.vectorstore or config.storage.vectorstore_dir
    
    if not Path(vectorstore_path).exists():
        logger.error(f"Vector store not found: {vectorstore_path}")
        logger.error("Please run 'build-index' command first")
        return
    
    chatbot = ChatbotEngine(vectorstore_path=Path(vectorstore_path))
    
    # Print stats
    stats = chatbot.get_stats()
    logger.info(f"Chatbot initialized with {stats['rag_stats']['total_vectors']} vectors")
    
    if args.question:
        # Single question mode
        response = chatbot.answer(args.question)
        print("\n" + "="*60)
        print(f"Question: {response.query}")
        print("="*60)
        print(f"\nAnswer:\n{response.answer}\n")
        
        if args.show_sources and response.sources:
            print("\nSources:")
            for i, source in enumerate(response.sources, 1):
                print(f"\n{i}. {source.brand} - {source.title}")
                print(f"   URL: {source.url}")
                print(f"   Relevance: {source.relevance_score:.3f}")
                print(f"   Snippet: {source.content_snippet}")
    else:
        # Interactive mode
        print("\n" + "="*60)
        print("Interactive Chat Mode")
        print("="*60)
        print("Ask questions about device manuals. Type 'quit' to exit.\n")
        
        while True:
            try:
                question = input("You: ").strip()
                
                if not question:
                    continue
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                response = chatbot.answer(question)
                print(f"\nAssistant: {response.answer}\n")
                
                if args.show_sources and response.sources:
                    print(f"(Based on {len(response.sources)} manual excerpts)")
                    
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                logger.error(f"Error: {e}")
                print(f"\nError: {e}\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Manuals.Plus Scraper and AI Chatbot",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    # Scrape command
    scrape_parser = subparsers.add_parser('scrape', help='Scrape manuals from website')
    scrape_parser.add_argument(
        '--category',
        type=str,
        help='Category to scrape (e.g., "home", "navigation")'
    )
    scrape_parser.add_argument(
        '--max-pages',
        type=int,
        help='Maximum number of pages to scrape'
    )
    scrape_parser.add_argument(
        '--max-manuals',
        type=int,
        help='Maximum number of manuals to scrape'
    )
    scrape_parser.add_argument(
        '--output',
        type=str,
        help='Output file path (default: data/manuals.jsonl)'
    )
    scrape_parser.add_argument(
        '--no-filter',
        action='store_true',
        help='Disable English language filtering (keep all languages)'
    )
    scrape_parser.add_argument(
        '--workers',
        type=int,
        default=5,
        help='Number of parallel workers for scraping (default: 5, use 1 for sequential)'
    )
    scrape_parser.add_argument(
        '--no-skip',
        action='store_true',
        help='Re-scrape all manuals (do not skip existing URLs)'
    )
    
    # Build index command
    build_parser = subparsers.add_parser('build-index', help='Build vector store index')
    build_parser.add_argument(
        '--input',
        type=str,
        help='Input JSONL file (default: data/manuals.jsonl)'
    )
    build_parser.add_argument(
        '--output',
        type=str,
        help='Output directory for vector store (default: data/vectorstore)'
    )
    
    # Chat command
    chat_parser = subparsers.add_parser('chat', help='Start chatbot')
    chat_parser.add_argument(
        '--question',
        type=str,
        help='Ask a single question (non-interactive mode)'
    )
    chat_parser.add_argument(
        '--vectorstore',
        type=str,
        help='Path to vector store directory'
    )
    chat_parser.add_argument(
        '--show-sources',
        action='store_true',
        help='Show source documents for answers'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging()
    
    # Print banner
    print_banner()
    
    # Validate environment for chat command
    if args.command == 'chat':
        try:
            validate_environment()
        except EnvironmentError as e:
            logger.error(str(e))
            return
    
    # Execute command
    if args.command == 'scrape':
        scrape_command(args)
    elif args.command == 'build-index':
        build_index_command(args)
    elif args.command == 'chat':
        chat_command(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()

