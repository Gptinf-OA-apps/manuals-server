"""
Simple BeautifulSoup-based scraper for manuals.plus
Uses cloudscraper to bypass Cloudflare protection
Supports parallel scraping for better performance
"""
import time
import json
import logging
from typing import Dict, List, Optional, Set
from urllib.parse import urljoin, urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import cloudscraper
from bs4 import BeautifulSoup
from tqdm import tqdm

from config import config
from models import Manual, ContentSection, FAQ, ScrapingResult
from utils_language import filter_english_text, is_english_text

logger = logging.getLogger(__name__)


class SimpleManualsScraper:
    """Simple sequential scraper using BeautifulSoup and cloudscraper to bypass Cloudflare."""
    
    def __init__(self, filter_english: bool = True, english_confidence: float = 0.7, max_workers: int = 5, skip_existing: bool = True, timeout: int = 30, output_file: Optional[str] = None, incremental_save: bool = True):
        """
        Initialize scraper.
        
        Args:
            filter_english: Whether to filter non-English content during scraping
            english_confidence: Confidence threshold for English detection (0-1)
            max_workers: Number of parallel workers for scraping (default: 5)
            skip_existing: Skip URLs that have already been scraped (default: True)
            timeout: Maximum seconds per manual (default: 30, 0 = no timeout)
            output_file: Output file path for incremental saving
            incremental_save: Save manuals immediately after scraping (default: True)
        """
        self.base_url = config.scraping.base_url
        self.delay = config.scraping.delay
        self.filter_english = filter_english
        self.english_confidence = english_confidence
        self.max_workers = max_workers
        self.skip_existing = skip_existing
        self.timeout = timeout
        self.output_file = output_file
        self.incremental_save = incremental_save
        
        # Use cloudscraper to bypass Cloudflare protection
        self.session = cloudscraper.create_scraper(
            browser={
                'browser': 'chrome',
                'platform': 'darwin',
                'desktop': True
            }
        )
        
        self.scraped_urls: Set[str] = set()
        
        if filter_english:
            logger.info(f"✓ English filtering enabled (confidence: {english_confidence})")
        
        if max_workers > 1:
            logger.info(f"✓ Parallel scraping enabled ({max_workers} workers)")
        
        if skip_existing:
            logger.info(f"✓ Skip existing enabled (will load existing URLs)")
        
        if timeout > 0:
            logger.info(f"✓ Timeout enabled ({timeout}s per manual)")
    
    def get_page(self, url: str, max_retries: int = 3) -> Optional[BeautifulSoup]:
        """
        Fetch page with rate limiting, retry logic, and Cloudflare bypass.
        
        Args:
            url: URL to fetch
            max_retries: Maximum number of retry attempts
            
        Returns:
            BeautifulSoup object or None if failed
        """
        # Shorter delay for parallel scraping (workers naturally rate-limit)
        delay = self.delay if self.max_workers == 1 else self.delay / 2
        time.sleep(delay)
        
        for attempt in range(max_retries):
            try:
                response = self.session.get(
                    url, 
                    timeout=config.scraping.timeout,
                    allow_redirects=True
                )
                response.raise_for_status()
                return BeautifulSoup(response.content, 'html.parser')
                
            except Exception as e:
                logger.warning(f"Error fetching {url} (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    # Exponential backoff
                    wait_time = self.delay * (2 ** attempt)
                    logger.info(f"Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                    continue
                logger.error(f"Failed to fetch {url} after {max_retries} attempts")
                return None
        
        return None
    
    def extract_manual_links(self, soup: BeautifulSoup) -> List[str]:
        """
        Extract all manual links from a page.
        
        Args:
            soup: BeautifulSoup object
            
        Returns:
            List of manual URLs
        """
        links = []
        for link in soup.select('a[href*="-manual"]'):
            href = link.get('href')
            if href and href not in self.scraped_urls:
                full_url = urljoin(self.base_url, href)
                # Validate URL pattern
                if self._is_valid_manual_url(full_url):
                    links.append(full_url)
        return links
    
    def _is_valid_manual_url(self, url: str) -> bool:
        """Check if URL matches manual page pattern."""
        path = urlparse(url).path.strip('/')
        parts = path.split('/')
        
        # Should be: brand/product-manual
        if len(parts) == 2 and parts[1].endswith('-manual'):
            return True
        return False
    
    def scrape_manual(self, url: str) -> ScrapingResult:
        """
        Scrape individual manual page.
        
        Args:
            url: URL of manual page
            
        Returns:
            ScrapingResult with manual data or error
        """
        # Skip if already scraped
        if self.skip_existing and url in self.scraped_urls:
            logger.info(f"⏭️  Skipping (already scraped): {url}")
            return ScrapingResult(success=False, url=url, error="Already scraped")
        
        logger.info(f"Scraping: {url}")
        
        soup = self.get_page(url)
        if not soup:
            return ScrapingResult(success=False, url=url, error="Failed to fetch page")
        
        try:
            manual = self._parse_manual_page(url, soup)
            self.scraped_urls.add(url)
            
            # Save immediately if incremental save is enabled
            if self.incremental_save and self.output_file and manual:
                self.save_manual_immediately(manual, self.output_file)
            
            return ScrapingResult(success=True, url=url, manual=manual)
        except Exception as e:
            logger.error(f"Error parsing {url}: {e}")
            return ScrapingResult(success=False, url=url, error=str(e))
    
    def _parse_manual_page(self, url: str, soup: BeautifulSoup) -> Manual:
        """
        Parse manual page content.
        
        Args:
            url: Page URL
            soup: BeautifulSoup object
            
        Returns:
            Manual object
        """
        # Extract brand and product slug from URL
        path = urlparse(url).path.strip('/').split('/')
        brand = path[0] if len(path) > 0 else 'unknown'
        product_slug = path[1] if len(path) > 1 else ''
        
        # Extract title
        title_elem = soup.select_one('h1')
        title = title_elem.get_text(strip=True) if title_elem else soup.title.string if soup.title else ''
        
        # Get main content container
        entry_content = soup.select_one('.entry-content')
        if not entry_content:
            entry_content = soup.select_one('article')
        
        if not entry_content:
            raise ValueError("Could not find content container")
        
        # Extract sections
        sections = self._extract_sections(entry_content)
        
        # Extract full text
        paragraphs = [p.get_text(' ', strip=True) for p in entry_content.select('p')]
        full_text = ' '.join(paragraphs)
        
        # Filter English content if enabled
        if self.filter_english and full_text:
            filtered_text, stats = filter_english_text(full_text, self.english_confidence)
            if stats['removed_pct'] > 5:  # Only log if significant filtering
                logger.info(
                    f"   └─ 🌍 Filtered non-English content: {stats['removed_pct']:.1f}% removed "
                    f"({stats['sentences_removed']} sentences)"
                )
            full_text = filtered_text
        
        # Filter sections
        if self.filter_english and sections:
            filtered_sections = []
            for section in sections:
                if section.content:
                    filtered_content, _ = filter_english_text(section.content, self.english_confidence)
                    if filtered_content:  # Only keep if content remains
                        section.content = filtered_content
                        filtered_sections.append(section)
            sections = filtered_sections
        
        # Extract specifications
        specifications = self._extract_specifications(entry_content)
        
        # Extract FAQs
        faqs = self._extract_faqs(entry_content)
        
        # Extract PDF link
        pdf_link = entry_content.select_one('a[href$=".pdf"]')
        pdf_url = urljoin(self.base_url, pdf_link['href']) if pdf_link else None
        
        # Extract related manuals
        related_manuals = []
        related_section = soup.select('.related-manuals a, .related-posts a')
        for link in related_section:
            href = link.get('href')
            if href:
                related_manuals.append(urljoin(self.base_url, href))
        
        return Manual(
            url=url,
            brand=brand,
            product_slug=product_slug,
            title=title,
            full_text=full_text,
            sections=sections,
            specifications=specifications,
            faqs=faqs,
            pdf_url=pdf_url,
            related_manuals=related_manuals
        )
    
    def _extract_sections(self, content: BeautifulSoup) -> List[ContentSection]:
        """Extract content sections with headings."""
        sections = []
        
        for heading in content.select('h2, h3, h4'):
            heading_text = heading.get_text(strip=True)
            
            # Get all content until next heading
            section_content = []
            for sibling in heading.find_next_siblings():
                if sibling.name in ['h2', 'h3', 'h4']:
                    break
                
                if sibling.name == 'p':
                    text = sibling.get_text(' ', strip=True)
                    if text:
                        section_content.append(text)
                elif sibling.name in ['ul', 'ol']:
                    items = [li.get_text(' ', strip=True) for li in sibling.select('li')]
                    section_content.extend(items)
            
            if section_content:
                sections.append(ContentSection(
                    heading=heading_text,
                    content=' '.join(section_content)
                ))
        
        return sections
    
    def _extract_specifications(self, content: BeautifulSoup) -> Dict[str, str]:
        """Extract specifications from tables."""
        specs = {}
        
        tables = content.select('table')
        for table in tables:
            for row in table.select('tr'):
                cells = row.select('td')
                if len(cells) >= 2:
                    key = cells[0].get_text(strip=True)
                    value = cells[1].get_text(strip=True)
                    if key and value:
                        specs[key] = value
        
        return specs
    
    def _extract_faqs(self, content: BeautifulSoup) -> List[FAQ]:
        """Extract FAQ items."""
        faqs = []
        
        # Look for FAQ section
        faq_heading = content.find(['h2', 'h3', 'h4'], string=lambda s: s and 'faq' in s.lower())
        
        if faq_heading:
            current = faq_heading.find_next_sibling()
            while current and current.name not in ['h2', 'h3', 'h4']:
                # Look for question/answer patterns
                strong_elem = current.select_one('strong')
                if strong_elem:
                    question = strong_elem.get_text(strip=True)
                    answer_elem = strong_elem.find_next_sibling('p')
                    if answer_elem:
                        answer = answer_elem.get_text(strip=True)
                        faqs.append(FAQ(question=question, answer=answer))
                
                current = current.find_next_sibling()
        
        return faqs
    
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
            max_pages: Maximum number of pages to scrape (None for all)
            max_manuals: Maximum number of manuals to scrape (None for all)
            
        Returns:
            List of Manual objects
        """
        manuals = []
        page_num = 1
        skipped_count = 0
        total_found = 0
        
        logger.info(f"Starting category scrape: {category_url}")
        
        while True:
            # Check limits
            if max_pages and page_num > max_pages:
                break
            if max_manuals and len(manuals) >= max_manuals:
                break
            
            # Construct page URL
            if page_num == 1:
                url = category_url
            else:
                url = f"{category_url}/page/{page_num}"
            
            logger.info(f"Scraping page {page_num}: {url}")
            
            # Fetch category page
            soup = self.get_page(url)
            if not soup:
                logger.warning(f"Failed to fetch page {page_num}, stopping")
                break
            
            # Extract manual links
            manual_links = self.extract_manual_links(soup)
            
            if not manual_links:
                logger.info("No more manuals found, stopping")
                break
            
            total_found += len(manual_links)
            
            # Count how many will be skipped
            if self.skip_existing:
                skipped_on_page = sum(1 for url in manual_links if url in self.scraped_urls)
                skipped_count += skipped_on_page
                new_on_page = len(manual_links) - skipped_on_page
                logger.info(f"Found {len(manual_links)} manuals on page {page_num} ({new_on_page} new, {skipped_on_page} already scraped)")
            else:
                logger.info(f"Found {len(manual_links)} manuals on page {page_num}")
            
            # Limit manuals if needed
            if max_manuals:
                remaining = max_manuals - len(manuals)
                manual_links = manual_links[:remaining]
            
            # Scrape manuals (parallel or sequential)
            if self.max_workers > 1:
                # Parallel scraping
                page_manuals = self._scrape_manuals_parallel(manual_links, page_num)
            else:
                # Sequential scraping (original behavior)
                page_manuals = self._scrape_manuals_sequential(manual_links, page_num)
            
            manuals.extend(page_manuals)
            page_num += 1
        
        logger.info(f"✓ Category complete: {len(manuals)} new manuals scraped, {skipped_count} skipped (already exist)")
        return manuals
    
    def _scrape_manuals_sequential(self, manual_links: List[str], page_num: int) -> List[Manual]:
        """
        Scrape manuals sequentially (one at a time).
        
        Args:
            manual_links: List of manual URLs to scrape
            page_num: Current page number (for progress bar)
            
        Returns:
            List of successfully scraped Manual objects
        """
        manuals = []
        for manual_url in tqdm(manual_links, desc=f"Page {page_num}"):
            result = self.scrape_manual(manual_url)
            if result.success and result.manual:
                manuals.append(result.manual)
        return manuals
    
    def _scrape_manuals_parallel(self, manual_links: List[str], page_num: int) -> List[Manual]:
        """
        Scrape manuals in parallel using ThreadPoolExecutor.
        
        Args:
            manual_links: List of manual URLs to scrape
            page_num: Current page number (for progress bar)
            
        Returns:
            List of successfully scraped Manual objects
        """
        manuals = []
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_url = {
                executor.submit(self.scrape_manual, url): url 
                for url in manual_links
            }
            
            # Process completed tasks with progress bar
            with tqdm(total=len(manual_links), desc=f"Page {page_num}") as pbar:
                for future in as_completed(future_to_url, timeout=self.timeout if self.timeout > 0 else None):
                    url = future_to_url[future]
                    try:
                        # Apply timeout to individual future
                        if self.timeout > 0:
                            result = future.result(timeout=self.timeout)
                        else:
                            result = future.result()
                        
                        if result.success and result.manual:
                            manuals.append(result.manual)
                    except TimeoutError:
                        logger.warning(f"⏱️  Timeout ({self.timeout}s) scraping {url} - skipping")
                    except Exception as e:
                        logger.error(f"Error scraping {url}: {e}")
                    finally:
                        pbar.update(1)
        
        return manuals
    
    def load_existing_urls(self, jsonl_path: str) -> int:
        """
        Load existing URLs from JSONL file to skip re-scraping.
        
        Args:
            jsonl_path: Path to existing JSONL file
            
        Returns:
            Number of URLs loaded
        """
        from pathlib import Path
        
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
        """
        Save manuals to JSONL file.
        
        Args:
            manuals: List of Manual objects
            output_path: Path to output file
            append: If True, append to existing file instead of overwriting
        """
        mode = 'a' if append else 'w'
        action = "Appending" if append else "Saving"
        
        logger.info(f"{action} {len(manuals)} manuals to {output_path}")
        
        with open(output_path, mode, encoding='utf-8') as f:
            for manual in manuals:
                f.write(json.dumps(manual.to_dict(), ensure_ascii=False) + '\n')
        
        logger.info("Save complete")

