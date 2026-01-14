"""
Optimized LangChain tools for the manual search agent
Uses metadata store for fast lookups, LazyRAG for on-demand embedding
"""
import logging
from typing import List
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# Threshold for when to use RAG vs direct text (in characters)
RAG_THRESHOLD = 5000


def create_optimized_agent_tools(lazy_rag, metadata_store) -> List:
    """
    Create optimized LangChain tools for the agent.
    Uses metadata store for fast lookups, LazyRAG for on-demand embedding.
    
    Args:
        lazy_rag: LazyRAG instance (for on-demand embedding of long documents)
        metadata_store: MetadataStore instance (for fast metadata queries)
        
    Returns:
        List of LangChain tool functions
    """
    
    @tool
    def list_available_brands() -> str:
        """Get a list of all available brands and a sample of devices. Use this when the user asks what devices/brands/categories are available, or wants to see examples of what you can help with."""
        logger.info(f"📋 [TOOL: list_available_brands]")
        logger.info(f"   └─ Using: METADATA STORE (fast SQL query)")
        
        try:
            # Get all brands
            cursor = metadata_store.conn.cursor()
            cursor.execute("""
                SELECT brand, COUNT(*) as device_count 
                FROM devices 
                GROUP BY brand 
                ORDER BY device_count DESC 
                LIMIT 20
            """)
            brands = cursor.fetchall()
            
            # Get a sample of devices (diverse brands)
            cursor.execute("""
                SELECT brand, title, url 
                FROM devices 
                ORDER BY RANDOM() 
                LIMIT 10
            """)
            sample_devices = cursor.fetchall()
            
            logger.info(f"   └─ ✓ Found {len(brands)} brands, {len(sample_devices)} sample devices")
            
            # Format output
            output = [f"I have manuals for {len(brands)} brands with hundreds of devices. Here are some examples:\n"]
            output.append("\n📦 Top Brands:")
            for brand in brands[:10]:
                output.append(f"  • {brand['brand']} ({brand['device_count']} devices)")
            
            output.append("\n\n📱 Sample Devices:")
            for device in sample_devices:
                output.append(f"  • {device['brand']} - {device['title']}")
            
            output.append("\n\nYou can ask me about any specific brand or device!")
            
            return "\n".join(output)
            
        except Exception as e:
            logger.error(f"   └─ ❌ Error in list_available_brands: {e}")
            return f"Error listing brands: {str(e)}"
    
    @tool
    def search_devices(query: str) -> str:
        """Search for devices by brand or model name. Use this when the user wants to find a specific device or see devices from a particular brand."""
        logger.info(f"🔍 [TOOL: search_devices] Query: '{query}'")
        logger.info(f"   └─ Using: METADATA STORE (fast SQL query, no embeddings)")
        
        try:
            # Try brand search first
            brand_results = metadata_store.search_by_brand(query)
            title_results = metadata_store.search_by_title(query)
            
            logger.info(f"   └─ Brand matches: {len(brand_results)}, Title matches: {len(title_results)}")
            
            # Combine and deduplicate results
            all_results = {(r['brand'], r['title']): r for r in brand_results + title_results}
            
            if not all_results:
                logger.warning(f"   └─ ❌ No devices found for query: '{query}'")
                return f"No devices found matching '{query}'. Try a different search term or ask for a list of all available brands."
            
            logger.info(f"   └─ ✓ Found {len(all_results)} unique device(s)")
            
            # Format output
            formatted_output = [f"Found {len(all_results)} device(s) matching '{query}':\n"]
            for i, ((brand, title), device) in enumerate(all_results.items(), 1):
                formatted_output.append(
                    f"{i}. {brand} - {title}\n"
                    f"   URL: {device['url']}\n"
                    f"   Has specifications: {'Yes' if device['has_specs'] else 'No'}\n"
                    f"   Has FAQs: {'Yes' if device['has_faqs'] else 'No'}"
                )
            
            return "\n".join(formatted_output)
            
        except Exception as e:
            logger.error(f"   └─ ❌ Error in search_devices: {e}")
            return f"Error searching devices: {str(e)}"
    
    @tool
    def get_device_manual_content(brand: str, model: str) -> str:
        """Get the full manual content for a specific device. Use this when you need setup instructions, usage guide, or detailed information about a specific device. Provide the brand and model name."""
        logger.info(f"📖 [TOOL: get_device_manual_content] Brand: '{brand}', Model: '{model}'")
        logger.info(f"   └─ Using: METADATA STORE (direct text retrieval)")
        
        try:
            # Get device from metadata store
            device = metadata_store.get_device(brand, model)
            
            if not device:
                logger.warning(f"   └─ ❌ Device not found: {brand} {model}")
                return f"No manual found for {brand} {model}. Try searching for devices first to find the exact name."
            
            text_length = device['text_length']
            device_id = device['id']
            device_title = device['title']
            
            logger.info(f"   └─ ✓ Found device: {brand} - {device_title}")
            logger.info(f"   └─ Manual length: {text_length:,} characters")
            
            # If manual is short, return full text directly
            if text_length < RAG_THRESHOLD:
                logger.info(f"   └─ 📄 SHORT MANUAL → Returning full text directly (no RAG needed)")
                full_text = device['full_text']
                
                # Also get specs and FAQs
                specs = metadata_store.get_specifications(device_id)
                faqs = metadata_store.get_faqs(device_id)
                
                logger.info(f"   └─ Additional data: {len(specs)} specs, {len(faqs)} FAQs")
                
                output = [f"Manual for {brand} {model}:\n"]
                output.append(full_text)
                
                if specs:
                    output.append("\n\nSpecifications:")
                    for key, value in specs.items():
                        output.append(f"- {key}: {value}")
                
                if faqs:
                    output.append("\n\nFrequently Asked Questions:")
                    for faq in faqs:
                        output.append(f"Q: {faq['question']}")
                        output.append(f"A: {faq['answer']}")
                
                return "\n".join(output)
            
            else:
                # Manual is long, use RAG to search specific content
                logger.info(f"   └─ 📚 LONG MANUAL → Recommending targeted RAG search")
                logger.info(f"   └─ Threshold: {RAG_THRESHOLD:,} chars, Actual: {text_length:,} chars")
                return f"Manual for {brand} {model} is quite long ({text_length} characters). Please use the search_manual_content tool with a specific question (e.g., 'how to set up', 'troubleshooting', etc.) to get targeted information."
        
        except Exception as e:
            logger.error(f"   └─ ❌ Error in get_device_manual_content: {e}")
            return f"Error getting manual content: {str(e)}"
    
    @tool
    def search_manual_content(brand: str, model: str, question: str) -> str:
        """Search within a specific device's manual for answers to a question. Use this for long manuals when you need specific information like setup steps, troubleshooting, or specific features. Provide the brand, model, and your specific question."""
        logger.info(f"🎯 [TOOL: search_manual_content] Brand: '{brand}', Model: '{model}'")
        logger.info(f"   └─ Question: '{question}'")
        logger.info(f"   └─ Using: LAZY RAG (on-demand embedding, not persisted)")
        
        try:
            # Get device from metadata store
            device = metadata_store.get_device(brand, model)
            if not device:
                logger.warning(f"   └─ ❌ Device not found: {brand} {model}")
                return f"No manual found for {brand} {model}."
            
            device_id = device['id']
            device_title = device['title']
            device_url = device['url']
            full_text = device['full_text']
            text_length = device['text_length']
            
            logger.info(f"   └─ ✓ Target device: {brand} - {device_title}")
            logger.info(f"   └─ Manual length: {text_length:,} characters")
            
            # Get sections for structured search
            sections = metadata_store.get_sections(device_id)
            logger.info(f"   └─ Found {len(sections)} sections")
            
            # Use LazyRAG to search on-demand (no pre-built index needed)
            if sections and len(sections) > 1:
                # Search in structured sections
                logger.info(f"   └─ Searching in {len(sections)} structured sections...")
                results = lazy_rag.search_in_sections(sections, question, k=5)
            else:
                # Search in full text
                logger.info(f"   └─ Searching in full text...")
                metadata = {
                    'brand': brand,
                    'title': device_title,
                    'url': device_url,
                    'type': 'manual'
                }
                results = lazy_rag.search_in_text(full_text, question, k=5, metadata=metadata)
            
            if not results:
                logger.warning(f"   └─ ❌ No relevant content found")
                return f"No relevant information found about '{question}' for {brand} {model}."
            
            logger.info(f"   └─ ✓ Found {len(results)} relevant sections")
            
            # Format results
            formatted_output = [f"Relevant information about '{question}' for {brand} {model}:\n"]
            
            for i, result in enumerate(results, 1):
                content = result.get('content', '')
                score = result.get('similarity_score', 0)
                result_metadata = result.get('metadata', {})
                
                logger.info(f"      ├─ Match #{i}: score={score:.3f}")
                
                section_info = ""
                if 'heading' in result_metadata:
                    section_info = f"Section: {result_metadata['heading']}\n"
                
                formatted_output.append(
                    f"\n--- Result {i} (relevance: {score:.3f}) ---\n"
                    f"{section_info}"
                    f"{content}\n"
                )
            
            logger.info(f"   └─ ✅ LazyRAG search complete (embeddings not saved)")
            return "\n".join(formatted_output)
            
        except Exception as e:
            logger.error(f"Error in search_manual_content tool: {e}")
            return f"Error searching manual content: {str(e)}"
    
    @tool
    def get_device_specifications(brand: str, model: str) -> str:
        """Get technical specifications for a specific device. Use this when the user asks about specs, features, dimensions, power requirements, etc. Provide the brand and model name."""
        logger.info(f"Agent tool: get_device_specifications called with brand='{brand}', model='{model}'")
        
        try:
            # Get device from metadata store
            device = metadata_store.get_device(brand, model)
            
            if not device:
                return f"No device found for {brand} {model}. Try searching for devices first."
            
            device_id = device['id']
            specs = metadata_store.get_specifications(device_id)
            
            if not specs:
                return f"No specifications available for {brand} {model}."
            
            # Format output
            output = [f"Technical Specifications for {brand} {model}:\n"]
            for key, value in specs.items():
                output.append(f"• {key}: {value}")
            
            output.append(f"\nSource: {device['url']}")
            
            return "\n".join(output)
            
        except Exception as e:
            logger.error(f"Error in get_device_specifications tool: {e}")
            return f"Error getting specifications: {str(e)}"
    
    @tool
    def get_device_faqs(brand: str, model: str) -> str:
        """Get frequently asked questions for a specific device. Use this when the user has common questions that might be answered in the FAQ section."""
        logger.info(f"Agent tool: get_device_faqs called with brand='{brand}', model='{model}'")
        
        try:
            device = metadata_store.get_device(brand, model)
            
            if not device:
                return f"No device found for {brand} {model}."
            
            device_id = device['id']
            faqs = metadata_store.get_faqs(device_id)
            
            if not faqs:
                return f"No FAQs available for {brand} {model}."
            
            # Format output
            output = [f"Frequently Asked Questions for {brand} {model}:\n"]
            for i, faq in enumerate(faqs, 1):
                output.append(f"\nQ{i}: {faq['question']}")
                output.append(f"A{i}: {faq['answer']}")
            
            return "\n".join(output)
            
        except Exception as e:
            logger.error(f"Error in get_device_faqs tool: {e}")
            return f"Error getting FAQs: {str(e)}"
    
    return [
        list_available_brands,
        search_devices,
        get_device_manual_content,
        search_manual_content,
        get_device_specifications,
        get_device_faqs
    ]

