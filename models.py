"""
Data models for manuals and scraped content.
"""
from typing import List, Dict, Optional
from datetime import datetime
from pydantic import BaseModel, Field, HttpUrl


class FAQ(BaseModel):
    """FAQ item model."""
    question: str
    answer: str


class ContentSection(BaseModel):
    """Content section with heading and content."""
    heading: str
    content: str


class Manual(BaseModel):
    """Manual document model."""
    
    url: str
    brand: str
    product_slug: str
    title: str
    category: Optional[str] = None
    full_text: str
    sections: List[ContentSection] = Field(default_factory=list)
    specifications: Dict[str, str] = Field(default_factory=dict)
    faqs: List[FAQ] = Field(default_factory=list)
    pdf_url: Optional[str] = None
    related_manuals: List[str] = Field(default_factory=list)
    scraped_at: Optional[str] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return self.model_dump()
    
    @classmethod
    def from_dict(cls, data: dict) -> "Manual":
        """Create from dictionary."""
        return cls(**data)


class ScrapingResult(BaseModel):
    """Result of a scraping operation."""
    
    success: bool
    url: str
    manual: Optional[Manual] = None
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)


class ChatQuery(BaseModel):
    """Chat query model."""
    
    question: str
    max_results: int = Field(default=5, ge=1, le=20)


class ChatSource(BaseModel):
    """Source document for chat response."""
    
    brand: Optional[str] = None
    title: Optional[str] = None
    url: Optional[str] = None
    content_snippet: str
    relevance_score: Optional[float] = None


class ChatResponse(BaseModel):
    """Chat response model."""
    
    answer: str
    sources: List[ChatSource] = Field(default_factory=list)
    query: str
    timestamp: datetime = Field(default_factory=datetime.now)

