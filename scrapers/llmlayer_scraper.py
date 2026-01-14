"""
LLMLayer-based scraper for manuals.plus
Much faster than traditional scraping - uses LLMLayer's Scraper API
"""
import time
import json
import logging
import requests
from typing import Dict, List, Optional, Set
from urllib.parse import urljoin, urlparse
from pathlib import Path

import cloudscraper
from bs4 import BeautifulSoup
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import config
from models import Manual, ContentSection, FAQ, ScrapingResult

logger = logging.getLogger(__name__)


class LLMLayerScraper:
    """Fast scraper using LLMLayer API for content extraction."""
    
    def __init__(
        self,
        api_key: str,
        max_workers: int = 10,
        skip_existing: bool = True,
        timeout: int = 30,
        output_file: Optional[str] = None,
        incremental_save: bool = True
    ):
        """
        Initialize LLMLayer scraper.
        
        Args:
            api_key: LLMLayer API key
            max_workers: Number of parallel workers (default: 10)
            skip_existing: Skip URLs that have already been scraped
            timeout: Maximum seconds per manual
            output_file: Output file path for incremental saving
            incremental_save: Save manuals immediately after scraping (default: True)
        """
        self.api_key = api_key
        self.base_url = config.scraping.base_url
        self.max_workers = max_workers
        self.skip_existing = skip_existing
        self.timeout = timeout
        self.scraped_urls: Set[str] = set()
        self.output_file = output_file
        self.incremental_save = incremental_save
        
        # LLMLayer API endpoint (correct URL from SDK: /api/v2/scrape)
        self.llmlayer_url = "https://api.llmlayer.dev/api/v2/scrape"
        
        # Session for category page fetching with better browser emulation
        self.session = cloudscraper.create_scraper(
            browser={
                'browser': 'chrome',
                'platform': 'darwin',  # macOS
                'desktop': True
            },
            delay=10  # Add 10 second delay between requests
        )
        
        logger.info(f"✓ LLMLayer scraper initialized")
        logger.info(f"✓ Parallel scraping enabled ({max_workers} workers)")
        
        if skip_existing:
            logger.info(f"✓ Skip existing enabled")
        
        if timeout > 0:
            logger.info(f"✓ Timeout enabled ({timeout}s per manual)")
    
    def scrape_manual(self, url: str) -> ScrapingResult:
        """
        Scrape individual manual page using LLMLayer API.
        
        Args:
            url: URL of manual page
            
        Returns:
            ScrapingResult with manual data or error
        """
        # Skip if already scraped
        if self.skip_existing and url in self.scraped_urls:
            logger.debug(f"Skipping (already scraped): {url}")
            return ScrapingResult(success=False, url=url, error="Already scraped")
        
        logger.info(f"Scraping: {url}")
        
        try:
            # Call LLMLayer API
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "url": url,
                "formats": ["markdown", "html"],
                "includeImages": True,
                "includeLinks": True,
                "mainContentOnly": False  # Get full content for now
            }
            
            # Retry logic for rate limits
            max_retries = 3
            retry_delay = 60  # Wait 60 seconds when rate limited
            
            for attempt in range(max_retries):
                response = requests.post(
                    self.llmlayer_url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout
                )
                
                # Rate limit handling
                if response.status_code == 429:
                    if attempt < max_retries - 1:
                        logger.warning(f"⏳ Rate limited. Waiting {retry_delay}s before retry (attempt {attempt+1}/{max_retries})...")
                        time.sleep(retry_delay)
                        continue
                    else:
                        logger.error(f"❌ Rate limit exceeded after {max_retries} attempts")
                        return ScrapingResult(success=False, url=url, error="Rate limit exceeded")
                
                # Other errors
                if response.status_code != 200:
                    logger.error(f"LLMLayer API error {response.status_code}: {response.text}")
                    return ScrapingResult(success=False, url=url, error=f"API error: {response.status_code}")
                
                # Success
                break
            
            data = response.json()
            
            # Parse the content
            manual = self._parse_llmlayer_response(url, data)
            self.scraped_urls.add(url)
            
            # Save immediately if incremental save is enabled
            if self.incremental_save and self.output_file and manual:
                self.save_manual_immediately(manual, self.output_file)
            
            return ScrapingResult(success=True, url=url, manual=manual)
            
        except requests.Timeout:
            logger.warning(f"⏱️  Timeout ({self.timeout}s) scraping {url}")
            return ScrapingResult(success=False, url=url, error="Timeout")
        except Exception as e:
            logger.error(f"Error scraping {url}: {e}")
            return ScrapingResult(success=False, url=url, error=str(e))
    
    def _parse_llmlayer_response(self, url: str, data: dict) -> Manual:
        """
        Parse LLMLayer API response into Manual object.
        
        Args:
            url: Page URL
            data: LLMLayer API response
            
        Returns:
            Manual object
        """
        # Extract brand and product slug from URL
        path = urlparse(url).path.strip('/').split('/')
        brand = path[0] if len(path) > 0 else 'unknown'
        product_slug = path[1] if len(path) > 1 else ''
        
        # Get title from response
        title = data.get('title', '')
        
        # Get markdown content (already clean!)
        markdown_content = data.get('markdown', '')
        
        # Parse HTML for structured data
        html_content = data.get('html', '')
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Extract sections from markdown (simple approach)
        sections = self._extract_sections_from_markdown(markdown_content)
        
        # Extract specifications (from HTML)
        specifications = self._extract_specifications(soup)
        
        # Extract FAQs (from HTML)
        faqs = self._extract_faqs(soup)
        
        # Get full text from markdown
        full_text = markdown_content
        
        return Manual(
            url=url,
            brand=brand,
            product_slug=product_slug,
            title=title,
            full_text=full_text,
            sections=sections,
            specifications=specifications,
            faqs=faqs,
            pdf_url=None,  # TODO: extract from HTML if needed
            related_manuals=[]
        )
    
    def _extract_sections_from_markdown(self, markdown: str) -> List[ContentSection]:
        """Extract sections from markdown content."""
        sections = []
        
        # Split by headers (## or ###)
        lines = markdown.split('\n')
        current_heading = None
        current_content = []
        
        for line in lines:
            if line.startswith('## ') or line.startswith('### '):
                # Save previous section
                if current_heading and current_content:
                    sections.append(ContentSection(
                        heading=current_heading,
                        content='\n'.join(current_content).strip()
                    ))
                
                # Start new section
                current_heading = line.lstrip('#').strip()
                current_content = []
            else:
                if current_heading:
                    current_content.append(line)
        
        # Save last section
        if current_heading and current_content:
            sections.append(ContentSection(
                heading=current_heading,
                content='\n'.join(current_content).strip()
            ))
        
        return sections
    
    def _extract_specifications(self, soup: BeautifulSoup) -> Dict[str, str]:
        """Extract specifications from HTML."""
        specs = {}
        
        # Look for tables
        tables = soup.select('table')
        for table in tables:
            for row in table.select('tr'):
                cells = row.select('td')
                if len(cells) >= 2:
                    key = cells[0].get_text(strip=True)
                    value = cells[1].get_text(strip=True)
                    if key and value:
                        specs[key] = value
        
        return specs
    
    def _extract_faqs(self, soup: BeautifulSoup) -> List[FAQ]:
        """Extract FAQ items from HTML."""
        faqs = []
        
        # Look for FAQ section
        faq_heading = soup.find(['h2', 'h3', 'h4'], string=lambda s: s and 'faq' in s.lower())
        
        if faq_heading:
            # Get content after heading
            for sibling in faq_heading.find_next_siblings():
                if sibling.name in ['h2', 'h3', 'h4']:
                    break
                
                # Look for Q&A patterns
                text = sibling.get_text(strip=True)
                if text.startswith('Q:') or text.lower().startswith('question:'):
                    question = text
                    answer_elem = sibling.find_next_sibling()
                    if answer_elem:
                        answer = answer_elem.get_text(strip=True)
                        faqs.append(FAQ(question=question, answer=answer))
        
        return faqs
    
    def extract_manual_links(self, soup: BeautifulSoup) -> List[str]:
        """Extract manual links from category page."""
        links = []
        
        # Try multiple selectors to find manual links
        # 1. Links containing "-manual"
        for link in soup.select('a[href*="-manual"]'):
            href = link.get('href')
            if href and href not in self.scraped_urls:
                full_url = urljoin(self.base_url, href)
                if self._is_valid_manual_url(full_url):
                    if full_url not in links:
                        links.append(full_url)
        
        # 2. If no links found, try finding all links and filter
        if not links:
            logger.debug("No links found with '-manual' selector, trying all links...")
            all_links = soup.find_all('a', href=True)
            logger.debug(f"Found {len(all_links)} total links")
            for link in all_links:
                href = link.get('href', '')
                if '-manual' in href and href not in self.scraped_urls:
                    full_url = urljoin(self.base_url, href)
                    if self._is_valid_manual_url(full_url):
                        if full_url not in links:
                            links.append(full_url)
                            logger.debug(f"Found manual link: {full_url}")
        
        return links
    
    def _is_valid_manual_url(self, url: str) -> bool:
        """Check if URL matches manual page pattern."""
        path = urlparse(url).path.strip('/')
        parts = path.split('/')
        return len(parts) >= 2 and '-manual' in parts[-1]
    
    def get_page(self, url: str, max_retries: int = 3) -> Optional[BeautifulSoup]:
        """Fetch category page using cloudscraper with delays."""
        for attempt in range(max_retries):
            try:
                # Add delay before request to avoid rate limiting
                if attempt > 0:
                    wait_time = (2 ** attempt) * 5  # 5s, 10s, 20s
                    logger.info(f"Waiting {wait_time}s before retry {attempt+1}/{max_retries}...")
                    time.sleep(wait_time)
                
                # Use cloudscraper with realistic browser settings
                response = self.session.get(url, timeout=20)
                response.raise_for_status()
                
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Check if we got a real page (not Cloudflare challenge)
                if "Just a moment" in soup.get_text()[:500]:
                    raise Exception("Got Cloudflare challenge page")
                
                logger.debug(f"Successfully fetched category page: {len(response.content)} bytes")
                return soup
                    
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(f"Attempt {attempt+1}/{max_retries} failed for {url}: {e}")
                    continue
                logger.error(f"Failed to fetch {url} after {max_retries} attempts: {e}")
                return None
        return None
    
    def scrape_category(
        self,
        category_url: str,
        max_pages: Optional[int] = None,
        max_manuals: Optional[int] = None
    ) -> List[Manual]:
        """
        Scrape all manuals from a category.
        
        Args:
            category_url: URL of category page
            max_pages: Maximum number of pages to scrape
            max_manuals: Maximum number of manuals to scrape
            
        Returns:
            List of Manual objects
        """
        manuals = []
        page_num = 1
        
        logger.info(f"Starting category scrape: {category_url}")
        
        while True:
            # Check limits
            if max_pages and page_num > max_pages:
                break
            if max_manuals and len(manuals) >= max_manuals:
                break
            
            # Construct page URL
            url = category_url if page_num == 1 else f"{category_url}/page/{page_num}"
            
            logger.info(f"Scraping page {page_num}: {url}")
            
            # Add delay between page requests (except first page)
            if page_num > 1:
                delay = 3  # 3 seconds between pages
                logger.info(f"Waiting {delay}s before fetching next page...")
                time.sleep(delay)
            
            # Fetch category page
            soup = self.get_page(url)
            if not soup:
                break
            
            # Extract manual links
            manual_links = self.extract_manual_links(soup)
            
            if not manual_links:
                logger.info("No more manuals found")
                break
            
            logger.info(f"Found {len(manual_links)} manuals on page {page_num}")
            
            # Limit if needed
            if max_manuals:
                remaining = max_manuals - len(manuals)
                manual_links = manual_links[:remaining]
            
            # Scrape manuals in parallel
            page_manuals = self._scrape_manuals_parallel(manual_links, page_num)
            manuals.extend(page_manuals)
            
            page_num += 1
        
        logger.info(f"Scraped {len(manuals)} manuals total")
        return manuals
    
    def _scrape_manuals_parallel(self, manual_links: List[str], page_num: int) -> List[Manual]:
        """Scrape manuals in parallel."""
        manuals = []
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_url = {
                executor.submit(self.scrape_manual, url): url 
                for url in manual_links
            }
            
            with tqdm(total=len(manual_links), desc=f"Page {page_num}") as pbar:
                # Don't set timeout on as_completed - let individual futures handle their own timeouts
                # This prevents the entire iteration from timing out when rate limiting causes delays
                for future in as_completed(future_to_url):
                    url = future_to_url[future]
                    try:
                        # Individual future timeout (per manual) - allow extra time for rate limit retries
                        # Each manual can take up to timeout + (60s * 3 retries) = ~210s max
                        result = future.result(timeout=300)  # 5 minutes max per manual
                        
                        if result.success and result.manual:
                            manuals.append(result.manual)
                    except TimeoutError:
                        logger.warning(f"⏱️  Timeout scraping {url}")
                    except Exception as e:
                        logger.error(f"Error scraping {url}: {e}")
                    finally:
                        pbar.update(1)
        
        return manuals
    
    def load_existing_urls(self, jsonl_path: str) -> int:
        """Load existing URLs from JSONL file."""
        if not Path(jsonl_path).exists():
            logger.info(f"No existing file found at {jsonl_path}")
            return 0
        
        count = 0
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        if 'url' in data:
                            self.scraped_urls.add(data['url'])
                            count += 1
                    except json.JSONDecodeError:
                        continue
            
            logger.info(f"✓ Loaded {count} existing URLs (will skip these)")
            return count
        except Exception as e:
            logger.error(f"Error loading existing URLs: {e}")
            return 0
    
    def save_manual_immediately(self, manual: Manual, output_path: str):
        """
        Save a single manual immediately to JSONL file (append mode).
        
        Args:
            manual: Manual object to save
            output_path: Path to output file
        """
        with open(output_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(manual.to_dict(), ensure_ascii=False) + '\n')
        logger.debug(f"💾 Saved: {manual.title}")
    
    def save_manuals(self, manuals: List[Manual], output_path: str, append: bool = False):
        """Save manuals to JSONL file."""
        mode = 'a' if append else 'w'
        action = "Appending" if append else "Saving"
        
        logger.info(f"{action} {len(manuals)} manuals to {output_path}")
        
        with open(output_path, mode, encoding='utf-8') as f:
            for manual in manuals:
                f.write(json.dumps(manual.to_dict(), ensure_ascii=False) + '\n')
        
        logger.info("Save complete")

