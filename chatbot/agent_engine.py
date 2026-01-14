"""
Agent-based chatbot engine using LangChain
"""
import logging
from typing import List, Optional
from pathlib import Path

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from config import config
from models import ChatResponse, ChatSource
from rag.lazy_rag import LazyRAG
from rag.metadata_store import MetadataStore
from .optimized_agent_tools import create_optimized_agent_tools

logger = logging.getLogger(__name__)


class AgentChatbotEngine:
    """Agent-based chatbot engine with intelligent tool usage."""
    
    # System prompt for the agent
    AGENT_SYSTEM_PROMPT = """You are an intelligent assistant specialized in helping users with device manuals, user guides, and product documentation.

Your role and capabilities:
- You have access to a comprehensive database of device manuals and documentation
- You can search for specific information, troubleshooting steps, specifications, and instructions
- You can help users find the right device manual based on their needs
- You can answer general questions without always needing to search the database

When to use your tools:
- USE TOOLS when users ask specific questions about:
  * How to use/setup/configure a device
  * Troubleshooting and problem-solving
  * Technical specifications and features
  * Step-by-step instructions
  * Safety warnings and precautions
  * Device compatibility or requirements
  
- DO NOT use tools for:
  * Greetings and general conversation
  * Questions you can answer from previous context in the conversation

Guidelines for responses:
- Be conversational, friendly, and PROACTIVE
- When users ask general questions like "what devices do you have?" or "which categories?", USE TOOLS to show them actual examples
- If a user asks for "one device" or similar, use search_devices with a common term (like "samsung" or "speaker") to show real examples
- For ambiguous device names, search first and show options rather than asking for clarification
- **IMPORTANT**: When you use tools and get manual content, ALWAYS provide the actual instructions/information from the manual content in your response
- Extract and present the relevant setup steps, troubleshooting instructions, or specifications directly from the tool results
- DO NOT just provide links or say "refer to the manual" - give the actual information from the manual excerpts
- Format step-by-step instructions clearly with numbered steps
- Always highlight safety warnings and important precautions from the manual content
- You may mention the source URL at the end, but the main response should contain the actual instructions
- If you can't find sufficient information in the tool results, say so and suggest what additional details you need
- Keep track of conversation context to avoid redundant searches
- BE HELPFUL: Show real examples instead of asking users to be more specific

Remember: Users want actual instructions and information, not just links to manuals. Always extract and provide the relevant content from the tool results."""

    def __init__(
        self,
        metadata_db_path: Optional[Path] = None,
        api_key: Optional[str] = None
    ):
        """
        Initialize agent-based chatbot engine with lazy RAG.
        
        Args:
            metadata_db_path: Path to metadata SQLite database (defaults to config)
            api_key: OpenAI API key (defaults to config)
        """
        self.api_key = api_key or config.openai_api_key
        if not self.api_key:
            raise ValueError("OpenAI API key must be provided or set in config")
        
        # Initialize LazyRAG (on-demand embeddings, no persistent vector store)
        logger.info("🚀 Initializing LazyRAG (on-demand embeddings, no pre-built index)")
        self.lazy_rag = LazyRAG(
            embedding_model=config.rag.embedding_model,
            chunk_size=config.rag.chunk_size,
            chunk_overlap=config.rag.chunk_overlap
        )
        
        # Initialize metadata store (fast SQLite queries)
        metadata_db_path = metadata_db_path or config.storage.metadata_db
        logger.info(f"📊 Loading metadata store from {metadata_db_path}")
        self.metadata_store = MetadataStore(str(metadata_db_path))
        
        try:
            stats = self.metadata_store.get_stats()
            logger.info(f"✓ Metadata store loaded: {stats['total_devices']} devices, {stats['total_sections']} sections")
        except FileNotFoundError as e:
            logger.error(f"❌ Metadata store not found: {e}")
            logger.error("💡 You need to scrape manuals first to build the metadata store")
            raise
        
        # Create optimized agent tools with LazyRAG
        logger.info("🔧 Creating agent tools with LazyRAG + metadata store")
        self.tools = create_optimized_agent_tools(
            self.lazy_rag, 
            self.metadata_store
        )
        
        # Initialize LangChain LLM
        self.llm = ChatOpenAI(
            model=config.rag.llm_model,
            temperature=config.rag.llm_temperature,
            openai_api_key=self.api_key
        )
        
        # Create agent using langgraph
        logger.info("Creating ReAct agent with langgraph")
        from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
        
        # Create prompt with system message
        prompt = ChatPromptTemplate.from_messages([
            ("system", self.AGENT_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="messages"),
        ])
        
        self.agent_executor = create_react_agent(
            model=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        logger.info("Agent chatbot engine initialized successfully")
    
    def answer(
        self,
        question: str,
        chat_history: Optional[List[tuple]] = None
    ) -> ChatResponse:
        """
        Answer a question using the agent.
        
        Args:
            question: User's question
            chat_history: Optional conversation history as list of (human, ai) tuples
            
        Returns:
            ChatResponse object
        """
        logger.info(f"{'='*80}")
        logger.info(f"🤖 [AGENT] Processing question: '{question}'")
        logger.info(f"{'='*80}")
        
        try:
            # Format chat history for LangChain
            messages = []
            if chat_history:
                for human_msg, ai_msg in chat_history:
                    messages.append(HumanMessage(content=human_msg))
                    messages.append(AIMessage(content=ai_msg))
            
            # Add current question
            messages.append(HumanMessage(content=question))
            
            # Run agent
            result = self.agent_executor.invoke({"messages": messages})
            
            # Extract answer from result
            answer_messages = result.get("messages", [])
            answer = ""
            
            # Get the last AI message as the answer
            for msg in reversed(answer_messages):
                if isinstance(msg, AIMessage):
                    answer = msg.content
                    break
            
            if not answer:
                answer = "I apologize, but I couldn't generate a response."
            
            logger.info(f"{'='*80}")
            logger.info(f"✅ [AGENT] Completed successfully")
            logger.info(f"   └─ Answer length: {len(answer)} characters")
            
            # Extract sources from tool calls in messages
            sources = self._extract_sources_from_messages(answer_messages)
            logger.info(f"   └─ Sources extracted: {len(sources)}")
            logger.info(f"{'='*80}")
            
            return ChatResponse(
                answer=answer,
                sources=sources,
                query=question
            )
            
        except Exception as e:
            logger.error(f"Error in agent execution: {e}", exc_info=True)
            return ChatResponse(
                answer=f"I apologize, but I encountered an error while processing your question: {str(e)}",
                sources=[],
                query=question
            )
    
    def _extract_sources_from_messages(self, messages: List) -> List[ChatSource]:
        """
        Extract source information from agent's messages.
        
        Args:
            messages: List of messages from agent execution
            
        Returns:
            List of ChatSource objects
        """
        sources = []
        seen_sources = set()
        
        # Look for tool messages in the conversation
        for msg in messages:
            # Check if message has tool calls
            if hasattr(msg, 'additional_kwargs') and 'tool_calls' in msg.additional_kwargs:
                tool_calls = msg.additional_kwargs['tool_calls']
                for tool_call in tool_calls:
                    if tool_call.get('function', {}).get('name') in ["search_manuals", "get_device_specifications"]:
                        # Tool was called, sources are available
                        pass
            
            # Check for tool response messages
            if hasattr(msg, 'type') and msg.type == 'tool':
                observation = msg.content
                
                # Parse observation to extract source info
                lines = observation.split('\n')
                
                current_source = {}
                for line in lines:
                    if line.startswith('Device:'):
                        device_info = line.replace('Device:', '').strip()
                        if ' - ' in device_info:
                            brand, title = device_info.split(' - ', 1)
                            current_source['brand'] = brand.strip()
                            current_source['title'] = title.strip()
                    elif line.startswith('Source URL:'):
                        url = line.replace('Source URL:', '').strip()
                        if url != 'N/A':
                            current_source['url'] = url
                    elif line.startswith('Content:'):
                        content = line.replace('Content:', '').strip()
                        current_source['content'] = content[:200]
                    elif line.startswith('---') or line.startswith('Result'):
                        # New result, save current source
                        if current_source and 'brand' in current_source:
                            source_key = f"{current_source.get('brand', '')}|{current_source.get('title', '')}"
                            if source_key not in seen_sources:
                                sources.append(ChatSource(
                                    brand=current_source.get('brand'),
                                    title=current_source.get('title'),
                                    url=current_source.get('url'),
                                    content_snippet=current_source.get('content', '')[:200] + "...",
                                    relevance_score=None
                                ))
                                seen_sources.add(source_key)
                        current_source = {}
                
                # Add last source
                if current_source and 'brand' in current_source:
                    source_key = f"{current_source.get('brand', '')}|{current_source.get('title', '')}"
                    if source_key not in seen_sources:
                        sources.append(ChatSource(
                            brand=current_source.get('brand'),
                            title=current_source.get('title'),
                            url=current_source.get('url'),
                            content_snippet=current_source.get('content', '')[:200] + "...",
                            relevance_score=None
                        ))
                        seen_sources.add(source_key)
        
        return sources[:5]  # Limit to top 5 sources
    
    def get_stats(self) -> dict:
        """Get chatbot statistics."""
        return {
            'engine_type': 'agent_lazy_rag',
            'llm_model': config.rag.llm_model,
            'num_tools': len(self.tools),
            'tools': [tool.name for tool in self.tools],
            'lazy_rag_stats': self.lazy_rag.get_stats(),
            'metadata_store_stats': self.metadata_store.get_stats()
        }

