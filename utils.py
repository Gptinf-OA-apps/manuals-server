"""
Utility functions for the application
"""
import logging
import sys
from pathlib import Path
from typing import Optional
import colorlog

from config import config


def setup_logging(
    level: Optional[str] = None,
    log_file: Optional[Path] = None,
    use_colors: bool = True
):
    """
    Setup logging configuration with colors.
    
    Args:
        level: Logging level (defaults to config)
        log_file: Path to log file (defaults to config)
        use_colors: Use colored output for console (default: True)
    """
    level = level or config.logging.level
    log_file = log_file or config.logging.log_file
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))
    
    # Remove existing handlers
    root_logger.handlers = []
    
    # Console handler with colors
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))
    
    if use_colors:
        # Colored formatter for console
        color_formatter = colorlog.ColoredFormatter(
            '%(log_color)s%(asctime)s%(reset)s - '
            '%(name_log_color)s%(name)s%(reset)s - '
            '%(log_color)s%(levelname)-8s%(reset)s '
            '%(message_log_color)s%(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            log_colors={
                'DEBUG': 'cyan',
                'INFO': 'green',
                'WARNING': 'yellow',
                'ERROR': 'red',
                'CRITICAL': 'red,bg_white',
            },
            secondary_log_colors={
                'name': {
                    'api': 'blue',
                    'chatbot.agent_engine': 'magenta',
                    'chatbot.optimized_agent_tools': 'cyan',
                    'chatbot.agent_tools': 'cyan',
                    'rag.pipeline': 'yellow',
                    'rag.metadata_store': 'green',
                },
                'message': {
                    'DEBUG': 'white',
                    'INFO': 'white',
                    'WARNING': 'yellow',
                    'ERROR': 'red',
                    'CRITICAL': 'red',
                }
            }
        )
        console_handler.setFormatter(color_formatter)
    else:
        # Standard formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(formatter)
    
    root_logger.addHandler(console_handler)
    
    # Reduce noise from httpx and other verbose loggers
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('sentence_transformers').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    
    # File handler (no colors)
    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)
    
    logging.info("✓ Logging configured successfully with colors")


def validate_environment():
    """Validate that environment is properly configured."""
    errors = []
    
    # Check OpenAI API key
    if not config.openai_api_key:
        errors.append("OPENAI_API_KEY not set")
    
    # Check data directory
    if not config.storage.data_dir.exists():
        logging.warning(f"Data directory does not exist: {config.storage.data_dir}")
    
    if errors:
        raise EnvironmentError(
            "Environment validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        )
    
    logging.info("Environment validation passed")


def print_banner():
    """Print application banner."""
    banner = """
    ╔═══════════════════════════════════════════════════╗
    ║                                                   ║
    ║        Manuals.Plus Scraper & Chatbot            ║
    ║                                                   ║
    ║    AI-Powered Device Manual Assistant            ║
    ║                                                   ║
    ╚═══════════════════════════════════════════════════╝
    """
    print(banner)

