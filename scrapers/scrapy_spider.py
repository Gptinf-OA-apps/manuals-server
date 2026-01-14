"""
Scrapy spider for manuals.plus
"""
import json
from urllib.parse import urlparse
from typing import Generator

import scrapy
from scrapy.linkextractors import LinkExtractor
from scrapy.spiders import CrawlSpider, Rule
from scrapy.http import Response

from config import config
from models import Manual, ContentSection, FAQ


class ManualsPlusSpider(CrawlSpider):
    """Scrapy spider for crawling manuals.plus"""
    
    name = 'manualsplus'
    allowed_domains = ['manuals.plus']
    start_urls = ['https://manuals.plus/']
    
    custom_settings = {
        'DOWNLOAD_DELAY': config.scraping.delay,
        'CONCURRENT_REQUESTS_PER_DOMAIN': config.scraping.concurrent_requests,
        'ROBOTSTXT_OBEY': config.scraping.respect_robots_txt,
        'USER_AGENT': config.scraping.user_agent,
        'FEED_FORMAT': 'jsonl',
        'FEED_URI': str(config.storage.scraped_data_path),
        'FEED_EXPORT_ENCODING': 'utf-8',
        'LOG_LEVEL': 'INFO',
        'DEPTH_LIMIT': 5,
        'RETRY_TIMES': 3,
        'DOWNLOAD_TIMEOUT': config.scraping.timeout,
    }
    
    rules = (
        # Follow category pages and pagination
        Rule(
            LinkExtractor(
                allow=(r'/category/[^/]+/?$', r'/category/[^/]+/page/\d+/?$')
            ),
            follow=True
        ),
        
        # Follow brand pages (single segment after root)
        Rule(
            LinkExtractor(
                allow=(r'^/[a-z\-]+/?$',),
                deny=(
                    r'/(about|contact|upload|privacy|terms|faqs)',
                    r'/wp-',
                    r'/category',
                    r'/tag'
                )
            ),
            follow=True
        ),
        
        # Extract manual pages (brand/product-manual pattern)
        Rule(
            LinkExtractor(
                allow=(r'/[^/]+/[^/]+-manual/?$',)
            ),
            callback='parse_manual',
            follow=False
        ),
    )
    
    def parse_manual(self, response: Response) -> Generator[dict, None, None]:
        """
        Parse individual manual page.
        
        Args:
            response: Scrapy response object
            
        Yields:
            Dictionary with manual data
        """
        # Extract URL components
        path_parts = urlparse(response.url).path.strip('/').split('/')
        brand = path_parts[0] if len(path_parts) > 0 else 'unknown'
        product_slug = path_parts[1] if len(path_parts) > 1 else ''
        
        # Extract title
        title = response.css('h1::text').get()
        if not title:
            title = response.css('title::text').get()
        title = title.strip() if title else ''
        
        # Extract sections
        sections = self._extract_sections(response)
        
        # Extract full text from all paragraphs
        paragraphs = response.css('.entry-content p::text, article p::text').getall()
        full_text = ' '.join([p.strip() for p in paragraphs if p.strip()])
        
        # Extract specifications
        specifications = self._extract_specifications(response)
        
        # Extract FAQs
        faqs = self._extract_faqs(response)
        
        # Extract PDF link
        pdf_url = response.css('a[href*="/m/"][href$=".pdf"]::attr(href)').get()
        if pdf_url:
            pdf_url = response.urljoin(pdf_url)
        
        # Extract related manuals
        related_manuals = response.css('.related-manuals a::attr(href), .related-posts a::attr(href)').getall()
        related_manuals = [response.urljoin(url) for url in related_manuals]
        
        # Get scraped timestamp
        scraped_at = response.headers.get('Date', b'').decode('utf-8')
        
        # Create manual object
        manual = Manual(
            url=response.url,
            brand=brand,
            product_slug=product_slug,
            title=title,
            full_text=full_text,
            sections=sections,
            specifications=specifications,
            faqs=faqs,
            pdf_url=pdf_url,
            related_manuals=related_manuals,
            scraped_at=scraped_at
        )
        
        yield manual.to_dict()
    
    def _extract_sections(self, response: Response) -> list:
        """Extract content sections with headings."""
        sections = []
        
        # Find all headings
        headings = response.css('.entry-content h2, .entry-content h3, .entry-content h4, article h2, article h3, article h4')
        
        for heading in headings:
            heading_text = heading.css('::text').get()
            if not heading_text:
                continue
            
            heading_text = heading_text.strip()
            
            # Extract content after this heading
            content_parts = []
            
            # Get following siblings until next heading
            following = heading.xpath('./following-sibling::*')
            for elem in following:
                tag_name = elem.root.tag
                
                # Stop at next heading
                if tag_name in ['h2', 'h3', 'h4']:
                    break
                
                # Extract text from paragraphs
                if tag_name == 'p':
                    text = ' '.join(elem.css('::text').getall()).strip()
                    if text:
                        content_parts.append(text)
                
                # Extract list items
                elif tag_name in ['ul', 'ol']:
                    items = elem.css('li::text').getall()
                    content_parts.extend([item.strip() for item in items if item.strip()])
            
            if content_parts:
                sections.append({
                    'heading': heading_text,
                    'content': ' '.join(content_parts)
                })
        
        return sections
    
    def _extract_specifications(self, response: Response) -> dict:
        """Extract specifications from tables."""
        specs = {}
        
        tables = response.css('.entry-content table, article table')
        for table in tables:
            rows = table.css('tr')
            for row in rows:
                cells = row.css('td::text').getall()
                if len(cells) >= 2:
                    key = cells[0].strip()
                    value = cells[1].strip()
                    if key and value:
                        specs[key] = value
        
        return specs
    
    def _extract_faqs(self, response: Response) -> list:
        """Extract FAQ items."""
        faqs = []
        
        # Look for FAQ heading
        faq_heading = response.css('h2:contains("FAQ"), h3:contains("FAQ"), h4:contains("FAQ")').get()
        
        if faq_heading:
            # Try to find FAQ items after the heading
            faq_section = response.css('.faq-item, .faq')
            
            for item in faq_section:
                question = item.css('strong::text, .question::text').get()
                answer = item.css('p::text, .answer::text').get()
                
                if question and answer:
                    faqs.append({
                        'question': question.strip(),
                        'answer': answer.strip()
                    })
        
        return faqs

