"""
Web scrapers for manuals.plus
"""
from .simple_scraper import SimpleManualsScraper

try:
    from .scrapy_spider import ManualsPlusSpider
    __all__ = ["SimpleManualsScraper", "ManualsPlusSpider"]
except ImportError:
    # scrapy not installed, only SimpleManualsScraper available
    __all__ = ["SimpleManualsScraper"]

