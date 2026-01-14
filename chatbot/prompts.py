"""
Prompt templates for the chatbot
"""
from typing import List, Dict


class PromptTemplate:
    """Manages prompt templates for the chatbot."""
    
    SYSTEM_PROMPT = """You are a helpful assistant that answers questions about device manuals, user guides, and product documentation.

Your role is to:
- Provide clear, accurate answers based on the provided manual excerpts
- Give step-by-step instructions when applicable
- Highlight important safety warnings and precautions
- Reference specific manual sections when relevant
- Admit when information is not available in the provided context

Guidelines:
- Be concise but complete
- Use bullet points for multi-step instructions
- Always prioritize safety information
- If the answer requires technical specifications, cite them clearly
- If the question cannot be answered from the context, say so honestly
"""
    
    QUESTION_TEMPLATE = """Based on the following excerpts from device manuals, please answer the user's question.

User Question: {question}

Relevant Manual Excerpts:
{context}

Please provide a helpful, accurate answer based on the information above. If the excerpts don't contain enough information to answer the question, please say so.

Answer:"""
    
    @classmethod
    def format_context(cls, search_results: List[Dict]) -> str:
        """
        Format search results into context string.
        
        Args:
            search_results: List of search result dictionaries
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for i, result in enumerate(search_results, 1):
            metadata = result.get('metadata', {})
            content = result.get('content', '')
            
            brand = metadata.get('brand', 'Unknown')
            title = metadata.get('title', 'Unknown Device')
            doc_type = metadata.get('type', 'instruction')
            
            context_parts.append(f"--- Excerpt {i} ---")
            context_parts.append(f"Device: {brand} - {title}")
            context_parts.append(f"Type: {doc_type}")
            context_parts.append(f"Content: {content}")
            context_parts.append("")
        
        return "\n".join(context_parts)
    
    @classmethod
    def build_prompt(cls, question: str, search_results: List[Dict]) -> str:
        """
        Build complete prompt for the LLM.
        
        Args:
            question: User's question
            search_results: List of search result dictionaries
            
        Returns:
            Complete prompt string
        """
        context = cls.format_context(search_results)
        return cls.QUESTION_TEMPLATE.format(
            question=question,
            context=context
        )
    
    @classmethod
    def build_messages(cls, question: str, search_results: List[Dict]) -> List[Dict[str, str]]:
        """
        Build message list for chat completion API.
        
        Args:
            question: User's question
            search_results: List of search result dictionaries
            
        Returns:
            List of message dictionaries
        """
        context = cls.format_context(search_results)
        user_message = cls.QUESTION_TEMPLATE.format(
            question=question,
            context=context
        )
        
        return [
            {"role": "system", "content": cls.SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ]

