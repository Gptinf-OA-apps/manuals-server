"""
Language detection and filtering utilities
"""
import re
import logging
from typing import List, Tuple
from langdetect import detect, detect_langs, LangDetectException

logger = logging.getLogger(__name__)


def detect_text_language(text: str) -> str:
    """
    Detect the language of a text.
    
    Args:
        text: Text to analyze
        
    Returns:
        ISO 639-1 language code (e.g., 'en', 'de', 'fr') or 'unknown'
    """
    if not text or len(text.strip()) < 20:
        return 'unknown'
    
    try:
        return detect(text)
    except LangDetectException:
        return 'unknown'


def get_language_probabilities(text: str) -> List[Tuple[str, float]]:
    """
    Get language probabilities for text.
    
    Args:
        text: Text to analyze
        
    Returns:
        List of (language_code, probability) tuples
    """
    if not text or len(text.strip()) < 20:
        return []
    
    try:
        langs = detect_langs(text)
        return [(lang.lang, lang.prob) for lang in langs]
    except LangDetectException:
        return []


def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences for granular language detection.
    Also splits on newlines to handle parallel translations.
    """
    # First split by newlines (to handle parallel translations)
    lines = text.split('\n')
    
    sentences = []
    for line in lines:
        line = line.strip()
        if not line or len(line) < 10:
            continue
        
        # Then split each line by sentence endings
        line_sentences = re.split(r'[.!?]+\s+', line)
        for sent in line_sentences:
            sent = sent.strip()
            if sent and len(sent) > 10:
                sentences.append(sent)
    
    return sentences


def filter_english_text(text: str, confidence_threshold: float = 0.7) -> Tuple[str, dict]:
    """
    Filter text to keep only English sentences.
    
    Args:
        text: Text to filter
        confidence_threshold: Minimum confidence for English detection (0-1)
        
    Returns:
        Tuple of (filtered_text, stats_dict)
    """
    if not text:
        return text, {
            'original_length': 0,
            'filtered_length': 0,
            'removed_pct': 0,
            'sentences_kept': 0,
            'sentences_removed': 0
        }
    
    original_length = len(text)
    sentences = split_into_sentences(text)
    
    if not sentences:
        # No clear sentences, try to detect language of whole text
        lang = detect_text_language(text)
        if lang == 'en':
            return text, {
                'original_length': original_length,
                'filtered_length': original_length,
                'removed_pct': 0,
                'sentences_kept': 1,
                'sentences_removed': 0
            }
        else:
            return '', {
                'original_length': original_length,
                'filtered_length': 0,
                'removed_pct': 100,
                'sentences_kept': 0,
                'sentences_removed': 1
            }
    
    english_sentences = []
    removed_count = 0
    
    for sentence in sentences:
        try:
            # Get language probabilities
            langs = detect_langs(sentence)
            
            # Check if English is the top language with sufficient confidence
            if langs:
                top_lang = langs[0]
                if top_lang.lang == 'en' and top_lang.prob >= confidence_threshold:
                    english_sentences.append(sentence)
                else:
                    removed_count += 1
                    logger.debug(f"Removed sentence (detected: {top_lang.lang}): {sentence[:50]}...")
            else:
                # If detection fails, keep it (conservative approach)
                english_sentences.append(sentence)
                
        except LangDetectException:
            # If detection fails, keep the sentence (conservative)
            english_sentences.append(sentence)
    
    # Rejoin sentences
    filtered_text = '. '.join(english_sentences)
    if filtered_text and not filtered_text.endswith('.'):
        filtered_text += '.'
    
    filtered_length = len(filtered_text)
    removed_pct = ((original_length - filtered_length) / original_length * 100) if original_length > 0 else 0
    
    stats = {
        'original_length': original_length,
        'filtered_length': filtered_length,
        'removed_chars': original_length - filtered_length,
        'removed_pct': removed_pct,
        'sentences_kept': len(english_sentences),
        'sentences_removed': removed_count
    }
    
    return filtered_text, stats


def is_english_text(text: str, min_confidence: float = 0.7) -> bool:
    """
    Check if text is primarily English.
    
    Args:
        text: Text to check
        min_confidence: Minimum confidence threshold
        
    Returns:
        True if text is English
    """
    if not text or len(text.strip()) < 20:
        return True  # Assume short text is OK
    
    try:
        langs = detect_langs(text)
        if langs:
            top_lang = langs[0]
            return top_lang.lang == 'en' and top_lang.prob >= min_confidence
        return True  # If detection fails, assume English
    except LangDetectException:
        return True  # If detection fails, assume English


def filter_manual_content(manual_dict: dict, confidence_threshold: float = 0.7) -> Tuple[dict, dict]:
    """
    Filter a manual dictionary to keep only English content.
    
    Args:
        manual_dict: Manual dictionary with full_text, sections, etc.
        confidence_threshold: Confidence threshold for English detection
        
    Returns:
        Tuple of (filtered_manual, stats)
    """
    filtered_manual = manual_dict.copy()
    total_stats = {
        'original_chars': 0,
        'filtered_chars': 0,
        'removed_chars': 0,
        'removed_pct': 0
    }
    
    # Filter full_text
    if manual_dict.get('full_text'):
        filtered_text, stats = filter_english_text(
            manual_dict['full_text'],
            confidence_threshold
        )
        filtered_manual['full_text'] = filtered_text
        total_stats['original_chars'] += stats['original_length']
        total_stats['filtered_chars'] += stats['filtered_length']
        
        logger.info(
            f"Filtered full_text: {stats['removed_pct']:.1f}% removed "
            f"({stats['sentences_removed']} sentences)"
        )
    
    # Filter sections
    if manual_dict.get('sections'):
        filtered_sections = []
        for section in manual_dict['sections']:
            if section.get('content'):
                filtered_content, stats = filter_english_text(
                    section['content'],
                    confidence_threshold
                )
                
                if filtered_content:  # Only keep if there's content left
                    filtered_section = section.copy()
                    filtered_section['content'] = filtered_content
                    filtered_sections.append(filtered_section)
                    
                    total_stats['original_chars'] += stats['original_length']
                    total_stats['filtered_chars'] += stats['filtered_length']
        
        filtered_manual['sections'] = filtered_sections
        logger.info(f"Filtered sections: {len(filtered_sections)}/{len(manual_dict['sections'])} kept")
    
    # Calculate total stats
    if total_stats['original_chars'] > 0:
        total_stats['removed_chars'] = total_stats['original_chars'] - total_stats['filtered_chars']
        total_stats['removed_pct'] = (total_stats['removed_chars'] / total_stats['original_chars']) * 100
    
    return filtered_manual, total_stats

