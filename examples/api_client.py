"""
Example Python client for the Manuals.Plus API
"""
import requests
from typing import Optional, List, Dict


class ManualsAPIClient:
    """Client for interacting with Manuals.Plus API."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize API client.
        
        Args:
            base_url: Base URL of the API
        """
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
    
    def health_check(self) -> Dict:
        """Check API health."""
        response = self.session.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def get_stats(self) -> Dict:
        """Get system statistics."""
        response = self.session.get(f"{self.base_url}/stats")
        response.raise_for_status()
        return response.json()
    
    def scrape_manuals(
        self,
        category: str,
        max_pages: Optional[int] = None,
        max_manuals: Optional[int] = None
    ) -> Dict:
        """
        Scrape manuals from a category.
        
        Args:
            category: Category name (e.g., "home", "navigation")
            max_pages: Maximum number of pages
            max_manuals: Maximum number of manuals
            
        Returns:
            Scraping result
        """
        payload = {"category": category}
        if max_pages:
            payload["max_pages"] = max_pages
        if max_manuals:
            payload["max_manuals"] = max_manuals
        
        response = self.session.post(
            f"{self.base_url}/scrape",
            json=payload
        )
        response.raise_for_status()
        return response.json()
    
    def build_index(self, input_file: Optional[str] = None) -> Dict:
        """
        Build vector store index.
        
        Args:
            input_file: Path to input JSONL file
            
        Returns:
            Build result
        """
        payload = {}
        if input_file:
            payload["input_file"] = input_file
        
        response = self.session.post(
            f"{self.base_url}/build-index",
            json=payload
        )
        response.raise_for_status()
        return response.json()
    
    def ask_question(
        self,
        question: str,
        max_results: int = 5,
        include_sources: bool = True
    ) -> Dict:
        """
        Ask a question about device manuals.
        
        Args:
            question: Question to ask
            max_results: Number of context documents
            include_sources: Whether to include sources
            
        Returns:
            Chat response with answer and sources
        """
        response = self.session.post(
            f"{self.base_url}/chat",
            json={
                "question": question,
                "max_results": max_results,
                "include_sources": include_sources
            }
        )
        response.raise_for_status()
        return response.json()
    
    def search(self, query: str, limit: int = 5) -> Dict:
        """
        Search for relevant manual excerpts.
        
        Args:
            query: Search query
            limit: Number of results
            
        Returns:
            Search results
        """
        response = self.session.get(
            f"{self.base_url}/search",
            params={"query": query, "limit": limit}
        )
        response.raise_for_status()
        return response.json()


def main():
    """Example usage of the API client."""
    # Initialize client
    client = ManualsAPIClient("http://localhost:8000")
    
    # Check health
    print("=" * 60)
    print("Checking API health...")
    print("=" * 60)
    health = client.health_check()
    print(f"Status: {health['status']}")
    print(f"Chatbot available: {health['chatbot_available']}")
    print(f"Vector count: {health.get('vector_count', 'N/A')}")
    print()
    
    # Example 1: Scrape manuals (uncomment to run)
    # print("=" * 60)
    # print("Scraping manuals...")
    # print("=" * 60)
    # result = client.scrape_manuals("home", max_pages=2, max_manuals=20)
    # print(f"Scraped: {result['manuals_scraped']} manuals")
    # print()
    
    # Example 2: Build index (uncomment to run)
    # print("=" * 60)
    # print("Building index...")
    # print("=" * 60)
    # result = client.build_index()
    # print(f"Total vectors: {result['total_vectors']}")
    # print()
    
    # Example 3: Ask questions
    if health['chatbot_available']:
        print("=" * 60)
        print("Asking questions...")
        print("=" * 60)
        
        questions = [
            "How do I clean my dishwasher filter?",
            "What does error code E1 mean?",
            "How do I set the temperature?"
        ]
        
        for question in questions:
            print(f"\nQuestion: {question}")
            response = client.ask_question(question, max_results=3)
            print(f"Answer: {response['answer'][:200]}...")
            print(f"Sources: {len(response['sources'])} manual excerpts")
        print()
    
    # Example 4: Search
    if health['chatbot_available']:
        print("=" * 60)
        print("Searching manuals...")
        print("=" * 60)
        result = client.search("temperature settings", limit=5)
        print(f"Query: {result['query']}")
        print(f"Results: {len(result['results'])}")
        for i, item in enumerate(result['results'][:3], 1):
            print(f"\n{i}. {item['brand']} - {item['title']}")
            print(f"   Score: {item['similarity_score']:.3f}")
            print(f"   Content: {item['content'][:100]}...")
        print()


if __name__ == "__main__":
    main()

