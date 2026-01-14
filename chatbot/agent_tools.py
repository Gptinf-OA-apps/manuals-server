"""
LangChain tools for the manual search agent
"""
import logging
from typing import List
from langchain_core.tools import tool

logger = logging.getLogger(__name__)


def create_agent_tools(rag_pipeline) -> List:
    """
    Create LangChain tools for the agent.
    
    Args:
        rag_pipeline: RAGPipeline instance
        
    Returns:
        List of LangChain tool functions
    """
    
    @tool
    def search_manuals(query: str, max_results: int = 5) -> str:
        """Search through device manuals for relevant information. Use this when the user asks about how to use a device, troubleshooting issues, setup instructions, features, or any technical questions about devices. Input should be a clear search query describing what information is needed."""
        logger.info(f"Agent tool: search_manuals called with query='{query}', max_results={max_results}")
        
        try:
            results = rag_pipeline.search(query, k=max_results)
            
            if not results:
                return "No relevant information found in the manuals."
            
            # Format results for the agent
            formatted_output = []
            for i, result in enumerate(results, 1):
                metadata = result.get('metadata', {})
                content = result.get('content', '')
                score = result.get('similarity_score', 0)
                
                formatted_output.append(
                    f"Result {i} (relevance: {score:.3f}):\n"
                    f"Device: {metadata.get('brand', 'Unknown')} - {metadata.get('title', 'Unknown')}\n"
                    f"Type: {metadata.get('type', 'instruction')}\n"
                    f"Content: {content}\n"
                    f"Source URL: {metadata.get('url', 'N/A')}\n"
                )
            
            return "\n---\n".join(formatted_output)
            
        except Exception as e:
            logger.error(f"Error in search_manuals tool: {e}")
            return f"Error searching manuals: {str(e)}"
    
    @tool
    def search_by_brand(brand: str) -> str:
        """Search for all devices and manuals from a specific brand or manufacturer. Use this when the user wants to know what devices are available from a brand, or asks questions like 'what Samsung devices do you have?' Input should be the brand name."""
        logger.info(f"Agent tool: search_by_brand called with brand='{brand}'")
        
        try:
            # Search with brand name as query
            query = f"{brand} devices manuals specifications"
            results = rag_pipeline.search(query, k=10)
            
            if not results:
                return f"No manuals found for brand: {brand}"
            
            # Extract unique devices from results
            devices = {}
            for result in results:
                metadata = result.get('metadata', {})
                result_brand = metadata.get('brand', '')
                title = metadata.get('title', '')
                url = metadata.get('url', '')
                
                # Filter by brand (case-insensitive)
                if brand.lower() in result_brand.lower():
                    device_key = f"{result_brand}|{title}"
                    if device_key not in devices:
                        devices[device_key] = {
                            'brand': result_brand,
                            'title': title,
                            'url': url
                        }
            
            if not devices:
                return f"No manuals found for brand: {brand}"
            
            # Format output
            formatted_output = [f"Found {len(devices)} device(s) from {brand}:\n"]
            for i, device in enumerate(devices.values(), 1):
                formatted_output.append(
                    f"{i}. {device['brand']} - {device['title']}\n"
                    f"   URL: {device['url']}"
                )
            
            return "\n".join(formatted_output)
            
        except Exception as e:
            logger.error(f"Error in search_by_brand tool: {e}")
            return f"Error searching by brand: {str(e)}"
    
    @tool
    def get_device_specifications(brand: str, model: str) -> str:
        """Get detailed technical specifications and features for a specific device. Use this when the user asks about specs, technical details, dimensions, power requirements, or features of a particular device model. Requires both brand name and model name as input."""
        logger.info(f"Agent tool: get_device_specifications called with brand='{brand}', model='{model}'")
        
        try:
            # Search for specifications
            query = f"{brand} {model} specifications technical details features"
            results = rag_pipeline.search(query, k=5)
            
            if not results:
                return f"No specifications found for {brand} {model}"
            
            # Look for specification-type results
            spec_results = [r for r in results if r.get('metadata', {}).get('type') == 'specifications']
            
            if spec_results:
                # Use specification documents
                formatted_output = [f"Specifications for {brand} {model}:\n"]
                for result in spec_results[:2]:  # Top 2 spec results
                    formatted_output.append(result.get('content', ''))
                return "\n\n".join(formatted_output)
            else:
                # Use general results
                formatted_output = [f"Information about {brand} {model}:\n"]
                for i, result in enumerate(results[:3], 1):
                    content = result.get('content', '')
                    formatted_output.append(f"{i}. {content}")
                return "\n\n".join(formatted_output)
            
        except Exception as e:
            logger.error(f"Error in get_device_specifications tool: {e}")
            return f"Error getting specifications: {str(e)}"
    
    return [search_manuals, search_by_brand, get_device_specifications]
