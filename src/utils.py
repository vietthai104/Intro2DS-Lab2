import re


def normalize_text(text: str) -> str:
    """
    Normalize text for comparison: lowercase, remove special characters
    """
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def normalize_author_name(name: str) -> str:
    """
    Normalize author name to handle different formats:
    """
    if not name:
        return ""
    
    name = name.strip().lower()
    
    # Remove common suffixes like Jr., Sr., III, etc.
    name = re.sub(r'\b(jr\.?|sr\.?|iii|ii|iv)\b', '', name, flags=re.IGNORECASE)
    
    # Handle "Last, First" format
    if ',' in name:
        parts = name.split(',', 1)
        if len(parts) == 2:
            last = parts[0].strip()
            first = parts[1].strip()
            name = f"{first} {last}"
    
    # Remove special characters and extra spaces
    name = re.sub(r'[^a-z\s]', ' ', name)
    name = re.sub(r'\s+', ' ', name).strip()
    
    return name


def extract_author_tokens(author_str) -> set:
    """
    Extract author name tokens from various formats
    """
    if not author_str:
        return set()
    
    if isinstance(author_str, list):
        # List of author dictionaries or strings
        all_tokens = set()
        for author in author_str:
            if isinstance(author, dict):
                # Semantic Scholar format: {"name": "John Smith"}
                name = author.get('name', '')
            elif isinstance(author, str):
                name = author
            else:
                continue
            
            normalized = normalize_author_name(name)
            all_tokens.update(normalized.split())
        return all_tokens

    author_str = str(author_str)
    
    # Split by "and" (BibTeX format) or ";" 
    authors = re.split(r'\s+and\s+|;', author_str, flags=re.IGNORECASE)
    
    all_tokens = set()
    for author in authors:
        normalized = normalize_author_name(author)
        all_tokens.update(normalized.split())
    
    return all_tokens
