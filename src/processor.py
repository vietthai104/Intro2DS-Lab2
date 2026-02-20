import os
import re
import json
import uuid
import logging
import bibtexparser
from bibtexparser.bparser import BibTexParser
from bibtexparser.bibdatabase import BibDatabase
from bibtexparser.bwriter import BibTexWriter
from typing import Dict, List, Set, Optional, Any

from config import (
    ALWAYS_REMOVE_COMMANDS, REMOVE_WITH_ARGS_COMMANDS, UNWRAP_COMMANDS,
    POSITION_SPECIFIERS_PATTERN, MATH_ENVIRONMENTS
)

# Setup logging
logger = logging.getLogger(__name__)


def is_valid_windows_name(name: str) -> bool:
    """Check if a filename is valid on Windows (avoid reserved names like '...')"""
    if not name or name in {'.', '..'}:
        return True  # These are standard and safe
    
    # Windows reserved names that cause permission errors
    invalid_names = {'...', 'CON', 'PRN', 'AUX', 'NUL',
                     'COM1', 'COM2', 'COM3', 'COM4', 'COM5', 'COM6', 'COM7', 'COM8', 'COM9',
                     'LPT1', 'LPT2', 'LPT3', 'LPT4', 'LPT5', 'LPT6', 'LPT7', 'LPT8', 'LPT9'}
    
    # Check base name (without extension)
    base_name = name.split('.')[0].upper()
    return base_name not in invalid_names


class LatexParser:
    def __init__(self, publication_id: str = "unknown"):
        self.publication_id = publication_id  # Store publication ID for element naming
        self.elements: Dict[str, str] = {}  # Lưu các thành phần đã khử trùng
        self.content_map: Dict[str, str] = {}  # Map nội dung thô sang ID
        self.bib_entries: Dict[str, Dict] = {}  # Store all BibTeX entries
        self.citation_map: Dict[str, str] = {}  # Map multiple citation keys to canonical entry
        self.visited_files: Set[str] = set()  # Track visited files to prevent circular includes
        self.cited_keys: Set[str] = set()  # Track citation keys used in the document
        
        # Context-aware command handling state
        self._current_context: str = "body"  # "body", "math", "table", "figure"

    def reset_visited_files(self):
        """Reset visited files tracker for processing a new version"""
        self.visited_files = set()
        self.cited_keys = set()  # Also reset cited keys for new version

    def get_id(self, content, element_type):
        """
        Khử trùng nội dung, trả về ID duy nhất cho văn bản giống nhau
        
        Element ID format follows Lab2-extended.md specification:
        <publication_id>::<element_type>::<hash>
        
        Example: 2310-12345::section::a9f31c
        """
        clean = content.strip()
        if clean in self.content_map:
            return self.content_map[clean]
        
        # Generate hash from content for uniqueness
        content_hash = uuid.uuid4().hex[:8]
        uid = f"{self.publication_id}::{element_type}::{content_hash}"
        self.elements[uid] = clean
        self.content_map[clean] = uid
        return uid

    def clean_text(self, text: str, context: str = "body") -> str:
        """
        Context-aware LaTeX command cleaning.
        
        Args:
            text: Input LaTeX text
            context: Current context ("body", "math", "table", "figure")
        
        Returns:
            Cleaned text with non-semantic commands removed
        """
        if not text:
            return ""
        
        self._current_context = context
        
        #Remove commands that are ALWAYS non-semantic
        for cmd in ALWAYS_REMOVE_COMMANDS:
            # Match \command without arguments
            text = re.sub(r'\\' + cmd + r'(?![a-zA-Z])', '', text)
        
        #Remove commands WITH their arguments
        for cmd in REMOVE_WITH_ARGS_COMMANDS:
            # Match \command{...} and \command[...]{...}
            text = re.sub(r'\\' + cmd + r'(?:\[[^\]]*\])?\{[^}]*\}', '', text)
        
        #Unwrap commands (keep content, remove command)
        for cmd in UNWRAP_COMMANDS:
            text = re.sub(r'\\' + cmd + r'\{([^}]*)\}', r'\1', text)
        
        #Remove position specifiers (e.g., [htbp])
        text = re.sub(POSITION_SPECIFIERS_PATTERN, '', text)
        
        #Context-specific cleaning
        if context == "math":
            # In math context, preserve more structure
            pass
        elif context == "table":
            # In table context, keep alignment but remove visual formatting
            text = re.sub(r'\\hline|\\cline\{[^}]*\}', '', text)
        
        #Normalize block math 
        text = re.sub(r'\$\$(.*?)\$\$', r'\\begin{equation}\1\\end{equation}', text, flags=re.DOTALL)
        
        # Step 7: Clean up excessive whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        
        return text.strip()
    
    def _extract_citations(self, content: str) -> Set[str]:
        r"""
        Extract all citation keys from \\cite commands in the document.
        
        Handles various citation formats:
        - \\cite{key}
        - \\cite{key1, key2, key3}
        - \\citep{key}, \\citet{key}, \\citeauthor{key}, etc.
        - \\cite[page]{key}
        
        Returns:
            Set of citation keys found in the document
        """
        cited_keys = set()
        # Captures: \\cite, \\citep, \\citet, \\citeauthor, \\citeyear, \\citealt, etc.
        cite_patterns = [
            r'\\cite(?:p|t|author|year|alt|alp)?\*?(?:\[[^\]]*\])?\{([^}]+)\}',
            r'\\citep?\*?(?:\[[^\]]*\])?(?:\[[^\]]*\])?\{([^}]+)\}',
            r'\\nocite\{([^}]+)\}',
        ]
        
        for pattern in cite_patterns:
            matches = re.finditer(pattern, content, re.IGNORECASE)
            for match in matches:
                keys_str = match.group(1)
                # Split by comma to handle multiple citations
                keys = [k.strip() for k in keys_str.split(',')]
                cited_keys.update(keys)
        
        return cited_keys

    def find_main_tex(self, tex_dir: str) -> Optional[str]:
        """
        Find the main .tex file in directory using multiple strategies.
        
        Strategies (in order):
        1. Check for \\documentclass command
        2. Look for common filenames (main.tex, paper.tex, etc.)
        3. Find file with most \\input/\\include commands
        4. Fall back to first .tex file found
        """
        tex_files = []
        
        # Collect all .tex files
        for root, dirs, files in os.walk(tex_dir):
            # Filter out invalid Windows directory names to prevent permission errors
            dirs[:] = [d for d in dirs if is_valid_windows_name(d)]
            
            for file in files:
                if file.endswith('.tex') and is_valid_windows_name(file):
                    tex_files.append(os.path.join(root, file))
        
        if not tex_files:
            return None
        
        # Strategy 1: Check for \\documentclass
        for filepath in tex_files:
            try:
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                    if r'\documentclass' in content:
                        logger.debug(f"Found main tex via documentclass: {filepath}")
                        return filepath
            except Exception:
                continue
        
        # Strategy 2: Check for common names
        common_names = ['main.tex', 'paper.tex', 'manuscript.tex', 'article.tex', 'document.tex']
        paper_id = os.path.basename(tex_dir)
        common_names.extend([f"{paper_id}.tex", f"{paper_id.replace('-', '_')}.tex"])
        
        for filepath in tex_files:
            basename = os.path.basename(filepath).lower()
            for name in common_names:
                if basename == name.lower():
                    logger.debug(f"Found main tex via common name: {filepath}")
                    return filepath
        
        # Strategy 3: Find file with most includes (likely the main file)
        include_counts = []
        for filepath in tex_files:
            try:
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                    count = len(re.findall(r'\\(?:input|include)\{', content))
                    include_counts.append((filepath, count))
            except Exception:
                include_counts.append((filepath, 0))
        
        if include_counts:
            include_counts.sort(key=lambda x: x[1], reverse=True)
            if include_counts[0][1] > 0:
                logger.debug(f"Found main tex via include count: {include_counts[0][0]}")
                return include_counts[0][0]
        
        # Strategy 4: Return first .tex file found
        logger.debug(f"Using first tex file as fallback: {tex_files[0]}")
        return tex_files[0]

    def merge_files(self, main_path: str) -> str:
        r"""
        Merge LaTeX files by resolving \input and \include commands.
        
        Handles:
        - Circular include detection
        - Missing file recovery
        - Various path formats (with/without .tex extension)
        """
        if not os.path.exists(main_path):
            return ""
        
        # Normalize path and check for circular includes
        abs_path = os.path.abspath(main_path)
        if abs_path in self.visited_files:
            logger.warning(f"Circular include detected: {abs_path}")
            return ""  # Prevent infinite recursion from circular includes
        self.visited_files.add(abs_path)
        
        try:
            with open(main_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        except Exception as e:
            logger.error(f"Error reading file {main_path}: {e}")
            return ""
        
        # Extract citations from this file
        self.cited_keys.update(self._extract_citations(content))
        
        def resolve_include(match):
            inc_file = match.group(1).strip()
            
            # Skip invalid Windows filenames (e.g., "...", "CON", etc.)
            if not is_valid_windows_name(inc_file):
                logger.warning(f"Skipping invalid include filename: {inc_file}")
                return ""
            
            # Handle various path formats
            base_dir = os.path.dirname(main_path)
            
            # Try different file path resolutions
            candidates = [
                os.path.join(base_dir, inc_file),
                os.path.join(base_dir, inc_file + '.tex'),
                os.path.join(base_dir, inc_file.replace('/', os.sep)),
                os.path.join(base_dir, inc_file.replace('/', os.sep) + '.tex'),
            ]
            
            for candidate in candidates:
                if os.path.exists(candidate):
                    return self.merge_files(candidate)
            
            logger.warning(f"Could not resolve include: {inc_file}")
            return ""
        
        # Resolve includes (handle both \input and \include)
        content = re.sub(r'\\(?:input|include)\{([^}]+)\}', resolve_include, content)
        
        return content

    def parse(self, content: str) -> Dict[str, str]:
        """
        Build hierarchical tree from LaTeX content.
        
        Structure: Section -> Subsection -> Paragraph -> Sentence/Math/etc
        
        Handles:
        - Multiple section levels
        - Various environments (figures, tables, lists)
        - References section exclusion
        - Appendix/acknowledgements inclusion
        """
        hierarchy = {}
        
        # Extract citations before any processing
        self.cited_keys.update(self._extract_citations(content))
        
        # Remove references section (multiple patterns for robustness)
        reference_patterns = [
            r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}',
            r'\\bibliography\{[^}]*\}',
            r'\\section\*?\{(?:References|Bibliography|Works Cited)\}.*?(?=\\section|\Z)',
        ]
        for pattern in reference_patterns:
            content = re.sub(pattern, '', content, flags=re.DOTALL | re.IGNORECASE)
        
        # Build hierarchy starting from root
        root_id = self.get_id("Root Document", "root")
        
        # Parse sections recursively
        self._parse_sections(content, root_id, hierarchy)
        
        return hierarchy
    
    def _parse_sections(self, content: str, parent_id: str, hierarchy: Dict):
        """Parse all section levels recursively with improved regex patterns"""
        # More robust section pattern that handles nested braces
        parts = re.split(r'\\section\*?\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', content)
        
        if len(parts) == 1:
            # No sections, parse content directly
            self._parse_content_block(parts[0], parent_id, hierarchy)
            return
        
        # First part is before any section (abstract, etc.)
        if parts[0].strip():
            self._parse_content_block(parts[0], parent_id, hierarchy)
        
        # Process each section
        for i in range(1, len(parts), 2):
            if i >= len(parts):
                break
            
            sec_title = parts[i]
            sec_body = parts[i + 1] if i + 1 < len(parts) else ""
            
            # Create section node
            sec_id = self.get_id(sec_title, "sec")
            hierarchy[sec_id] = parent_id
            
            # Parse subsections within this section
            self._parse_subsections(sec_body, sec_id, hierarchy)
    
    def _parse_subsections(self, content: str, parent_id: str, hierarchy: Dict):
        """Parse subsections within a section"""
        # More robust pattern for nested braces
        parts = re.split(r'\\subsection\*?\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', content)
        
        if len(parts) == 1:
            # No subsections, parse content directly
            self._parse_content_block(parts[0], parent_id, hierarchy)
            return
        
        # First part is before any subsection
        if parts[0].strip():
            self._parse_content_block(parts[0], parent_id, hierarchy)
        
        # Process each subsection
        for i in range(1, len(parts), 2):
            if i >= len(parts):
                break
            
            subsec_title = parts[i]
            subsec_body = parts[i + 1] if i + 1 < len(parts) else ""
            
            # Create subsection node
            subsec_id = self.get_id(subsec_title, "subsec")
            hierarchy[subsec_id] = parent_id
            
            # Parse subsubsections
            self._parse_subsubsections(subsec_body, subsec_id, hierarchy)
    
    def _parse_subsubsections(self, content: str, parent_id: str, hierarchy: Dict):
        """Parse subsubsections within a subsection"""
        # More robust pattern for nested braces
        parts = re.split(r'\\subsubsection\*?\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', content)
        
        if len(parts) == 1:
            # No subsubsections, parse content directly
            self._parse_content_block(parts[0], parent_id, hierarchy)
            return
        
        # First part is before any subsubsection
        if parts[0].strip():
            self._parse_content_block(parts[0], parent_id, hierarchy)
        
        # Process each subsubsection
        for i in range(1, len(parts), 2):
            if i >= len(parts):
                break
            
            subsubsec_title = parts[i]
            subsubsec_body = parts[i + 1] if i + 1 < len(parts) else ""
            
            # Create subsubsection node
            # Create subsubsection node
            subsubsec_id = self.get_id(subsubsec_title, "subsubsec")
            hierarchy[subsubsec_id] = parent_id
            
            # Parse content (paragraphs, math, figures, etc.)
            self._parse_content_block(subsubsec_body, subsubsec_id, hierarchy)
    
    def _parse_content_block(self, content: str, parent_id: str, hierarchy: Dict):
        """Parse content block: extract math, figures, tables, lists, then paragraphs"""
        if not content or not content.strip():
            return
        content = self._extract_block_math(content, parent_id, hierarchy)
        content = self._extract_figures(content, parent_id, hierarchy)
        content = self._extract_tables(content, parent_id, hierarchy)
        content = self._extract_lists(content, parent_id, hierarchy)    
        self._parse_paragraphs(content, parent_id, hierarchy)
    
    def _extract_block_math(self, content: str, parent_id: str, hierarchy: Dict) -> str:
        """Extract block math expressions using configured environments"""
        for env in MATH_ENVIRONMENTS:
            # Use non-greedy matching and handle nested braces
            pattern = r'\\begin\{' + re.escape(env) + r'\}(.*?)\\end\{' + re.escape(env) + r'\}'
            matches = re.finditer(pattern, content, re.DOTALL)
            
            for match in matches:
                math_content = match.group(0)
                math_id = self.get_id(math_content, "math")
                hierarchy[math_id] = parent_id
        
        # Remove extracted math from content
        for env in MATH_ENVIRONMENTS:
            pattern = r'\\begin\{' + re.escape(env) + r'\}.*?\\end\{' + re.escape(env) + r'\}'
            content = re.sub(pattern, '', content, flags=re.DOTALL)
        
        return content
    
    def _extract_figures(self, content: str, parent_id: str, hierarchy: Dict) -> str:
        """Extract figures as separate elements with context-aware cleaning"""
        # Handle figure and figure* environments
        pattern = r'\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}'
        matches = re.finditer(pattern, content, re.DOTALL)
        
        for match in matches:
            fig_content = match.group(1)
            # Extract caption if available (handle nested braces)
            caption_match = re.search(r'\\caption\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', fig_content)
            if caption_match:
                caption = self.clean_text(caption_match.group(1), context="figure")
                fig_id = self.get_id(f"Figure: {caption}", "fig")
            else:
                fig_id = self.get_id("Figure", "fig")
            hierarchy[fig_id] = parent_id
        
        # Remove extracted figures from content
        content = re.sub(pattern, '', content, flags=re.DOTALL)
        return content
    
    def _extract_tables(self, content: str, parent_id: str, hierarchy: Dict) -> str:
        """Extract tables as separate elements with context-aware cleaning"""
        # Handle table and table* environments
        pattern = r'\\begin\{table\*?\}(.*?)\\end\{table\*?\}'
        matches = re.finditer(pattern, content, re.DOTALL)
        
        for match in matches:
            table_content = match.group(1)
            # Extract caption if available (handle nested braces)
            caption_match = re.search(r'\\caption\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', table_content)
            if caption_match:
                caption = self.clean_text(caption_match.group(1), context="table")
                table_id = self.get_id(f"Table: {caption}", "table")
            else:
                table_id = self.get_id("Table", "table")
            hierarchy[table_id] = parent_id
        
        # Remove extracted tables from content
        content = re.sub(pattern, '', content, flags=re.DOTALL)
        return content
    
    def _extract_lists(self, content: str, parent_id: str, hierarchy: Dict) -> str:
        """Extract itemize and enumerate lists with improved item parsing"""
        # Handle itemize (including nested)
        itemize_pattern = r'\\begin\{itemize\}(.*?)\\end\{itemize\}'
        matches = list(re.finditer(itemize_pattern, content, re.DOTALL))
        
        for match in matches:
            list_content = match.group(1)
            list_id = self.get_id("List (itemize)", "list")
            hierarchy[list_id] = parent_id
            
            # Extract items - improved pattern to handle multi-line items
            item_pattern = r'\\item\s*(.*?)(?=\\item|\\end\{itemize\}|$)'
            items = re.findall(item_pattern, list_content, re.DOTALL)
            for item in items:
                item = self.clean_text(item.strip(), context="body")
                if item:
                    item_id = self.get_id(item, "item")
                    hierarchy[item_id] = list_id
        
        # Handle enumerate
        enum_pattern = r'\\begin\{enumerate\}(.*?)\\end\{enumerate\}'
        matches = list(re.finditer(enum_pattern, content, re.DOTALL))
        
        for match in matches:
            list_content = match.group(1)
            list_id = self.get_id("List (enumerate)", "list")
            hierarchy[list_id] = parent_id
            
            # Extract items - improved pattern
            item_pattern = r'\\item\s*(.*?)(?=\\item|\\end\{enumerate\}|$)'
            items = re.findall(item_pattern, list_content, re.DOTALL)
            for item in items:
                item = self.clean_text(item.strip(), context="body")
                if item:
                    item_id = self.get_id(item, "item")
                    hierarchy[item_id] = list_id
        
        # Handle description lists
        desc_pattern = r'\\begin\{description\}(.*?)\\end\{description\}'
        matches = list(re.finditer(desc_pattern, content, re.DOTALL))
        
        for match in matches:
            list_content = match.group(1)
            list_id = self.get_id("List (description)", "list")
            hierarchy[list_id] = parent_id
            
            # Extract items with labels
            item_pattern = r'\\item\[([^\]]*)\]\s*(.*?)(?=\\item|\\end\{description\}|$)'
            items = re.findall(item_pattern, list_content, re.DOTALL)
            for label, item in items:
                item_text = f"{label}: {item}".strip()
                item_text = self.clean_text(item_text, context="body")
                if item_text:
                    item_id = self.get_id(item_text, "item")
                    hierarchy[item_id] = list_id
        
        # Remove extracted lists from content
        content = re.sub(itemize_pattern, '', content, flags=re.DOTALL)
        content = re.sub(enum_pattern, '', content, flags=re.DOTALL)
        content = re.sub(desc_pattern, '', content, flags=re.DOTALL)
        return content
    
    def _parse_paragraphs(self, content: str, parent_id: str, hierarchy: Dict):
        """Parse paragraphs and sentences, extract inline math"""
        # Split by double newlines or \par commands
        paras = re.split(r'\n\s*\n|\\par\b', content)
        paras = [p for p in paras if p.strip()]
        
        for para_text in paras:
            para_text = self.clean_text(para_text, context="body")
            if not para_text:
                continue
            
            # Create paragraph node
            para_id = self.get_id("Paragraph", "para")
            hierarchy[para_id] = parent_id
            
            # Extract inline math first
            inline_math_pattern = r'\$([^$]+)\$'
            math_matches = list(re.finditer(inline_math_pattern, para_text))
            
            for match in math_matches:
                math_content = match.group(0)
                math_id = self.get_id(math_content, "math")
                hierarchy[math_id] = para_id
            
            # Remove inline math for sentence splitting
            text_for_sentences = re.sub(inline_math_pattern, ' MATH_PLACEHOLDER ', para_text)
            
            # Improved sentence splitting - handles abbreviations better
            # First protect common abbreviations by replacing them temporarily
            abbreviations = ['Mr.', 'Mrs.', 'Ms.', 'Dr.', 'Prof.', 'Sr.', 'Jr.', 'vs.', 
                           'etc.', 'i.e.', 'e.g.', 'Fig.', 'Eq.', 'Ref.', 'al.', 'et.']
            protected_text = text_for_sentences
            for i, abbr in enumerate(abbreviations):
                protected_text = protected_text.replace(abbr, f'ABBR_{i}_PLACEHOLDER')
            
            # Split on period followed by space and capital letter
            sentence_pattern = r'\.\s+(?=[A-Z])'
            sentences = re.split(sentence_pattern, protected_text)
            
            # Restore abbreviations in sentences
            for i, abbr in enumerate(abbreviations):
                sentences = [s.replace(f'ABBR_{i}_PLACEHOLDER', abbr) for s in sentences]
            
            for sent in sentences:
                sent = sent.strip()
                # Restore math placeholders conceptually (sentences still valid)
                if sent and len(sent) > 3:  # Skip very short fragments
                    sent_id = self.get_id(sent, "sent")
                    hierarchy[sent_id] = para_id
    
    def parse_bib_files(self, tex_dir: str):
        """
        Parse all .bib files in directory and extract bibitem entries from .tex files.
        
        Note: Entries are stored but will be filtered to only cited ones
        when generating refs.bib (per professor's requirement).
        """
        # Parse .bib files
        for root, dirs, files in os.walk(tex_dir):
            # Filter out invalid Windows directory names
            dirs[:] = [d for d in dirs if is_valid_windows_name(d)]
            
            for file in files:
                if file.endswith('.bib') and is_valid_windows_name(file):
                    bib_path = os.path.join(root, file)
                    self._parse_single_bib(bib_path)
        
        # Extract \\bibitem entries from .tex files
        for root, dirs, files in os.walk(tex_dir):
            # Filter out invalid Windows directory names
            dirs[:] = [d for d in dirs if is_valid_windows_name(d)]
            
            for file in files:
                if file.endswith('.tex') and is_valid_windows_name(file):
                    tex_path = os.path.join(root, file)
                    self._extract_bibitems(tex_path)
        
        logger.info(f"Found {len(self.bib_entries)} total BibTeX entries, {len(self.cited_keys)} cited")
    
    def _parse_single_bib(self, bib_path: str):
        """Parse a single .bib file using bibtexparser"""
        try:
            with open(bib_path, 'r', encoding='utf-8', errors='ignore') as f:
                parser = BibTexParser(common_strings=True)
                bib_database = bibtexparser.load(f, parser=parser)
                
                for entry in bib_database.entries:
                    cite_key = entry.get('ID', '')
                    if cite_key:
                        # Store entry
                        self.bib_entries[cite_key] = entry
                        logger.debug(f"Parsed BibTeX entry: {cite_key}")
        except Exception as e:
            logger.warning(f"Error parsing .bib file {bib_path}: {e}")
    
    def _extract_bibitems(self, tex_path: str):
        """Extract \\bibitem entries from .tex file and convert to BibTeX format"""
        try:
            with open(tex_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            # Also extract citations from this file
            self.cited_keys.update(self._extract_citations(content))
            
            # Pattern: \\bibitem{key} content or \\bibitem[label]{key} content
            pattern = r'\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}\s*([^\n\\]+(?:\n(?!\\bibitem|\\end)[^\n]*)*)'
            matches = re.finditer(pattern, content, re.MULTILINE)
            
            for match in matches:
                cite_key = match.group(1).strip()
                bib_text = match.group(2).strip()
                
                # Try to parse basic info from bibitem text
                entry = self._parse_bibitem_text(cite_key, bib_text)
                
                if cite_key and entry:
                    self.bib_entries[cite_key] = entry
                    logger.debug(f"Extracted bibitem: {cite_key}")
        except Exception as e:
            logger.warning(f"Error extracting bibitems from {tex_path}: {e}")
    
    def _parse_bibitem_text(self, cite_key: str, text: str) -> Dict[str, Any]:
        """Parse bibitem text to extract basic metadata with improved patterns"""
        entry = {
            'ID': cite_key,
            'ENTRYTYPE': 'misc',  # Default type
        }
        
        # Try to extract title (multiple patterns)
        title_patterns = [
            r'["\"]([^"\"]{10,})["\"]',  # Quoted title (at least 10 chars)
            r'\\emph\{([^}]+)\}',  # \emph{title}
            r'\\textit\{([^}]+)\}',  # \textit{title}
            r'``([^\']+)\'\'',  # LaTeX-style quotes
        ]
        
        for pattern in title_patterns:
            title_match = re.search(pattern, text)
            if title_match:
                entry['title'] = title_match.group(1).strip()
                break
        # Try extract year
        year_patterns = [
            r'\((\d{4})\)',
            r',\s*(\d{4})\b',
            r'\b(19|20)\d{2}\b', 
        ]
        
        for pattern in year_patterns:
            year_match = re.search(pattern, text)
            if year_match:
                year_str = year_match.group(1) if '(' not in pattern else year_match.group(1)
                if len(year_str) == 4:
                    entry['year'] = year_str
                elif len(year_str) == 2:
                    entry['year'] = year_match.group(0)[-4:]
                break
        
        # Try extract authors
        author_match = re.match(r'^([^"\"0-9\(]+?)(?:["\"\(]|,\s*\d{4}|\.\s*(?:In|Proc|Journal))', text)
        if author_match:
            authors = author_match.group(1).strip()
            # Clean up author string
            authors = re.sub(r'\s+', ' ', authors)
            authors = authors.rstrip('.,;:')
            if len(authors) > 3:  # At least a reasonable name
                entry['author'] = authors
        
        return entry
    
    def deduplicate_bibtex(self):
        """Deduplicate BibTeX entries and create citation mapping"""
        # Group entries by normalized title
        title_groups = {}
        
        for cite_key, entry in self.bib_entries.items():
            title = entry.get('title', '').lower().strip()
            if not title:
                # No title, can't deduplicate
                continue
            
            # Normalize title for comparison
            norm_title = re.sub(r'[^a-z0-9\s]', '', title)
            norm_title = re.sub(r'\s+', ' ', norm_title).strip()
            
            if norm_title not in title_groups:
                title_groups[norm_title] = []
            title_groups[norm_title].append(cite_key)
        
        # For each group, merge entries and create mapping
        for norm_title, cite_keys in title_groups.items():
            if len(cite_keys) <= 1:
                # No duplicates
                continue
            
            # Choose canonical key (first one alphabetically)
            canonical_key = sorted(cite_keys)[0]
            canonical_entry = self.bib_entries[canonical_key]
            
            # Merge metadata from all duplicates
            for cite_key in cite_keys:
                if cite_key == canonical_key:
                    continue
                
                # Map to canonical
                self.citation_map[cite_key] = canonical_key
                
                # Union all fields
                for field, value in self.bib_entries[cite_key].items():
                    if field not in canonical_entry or not canonical_entry[field]:
                        canonical_entry[field] = value
                    elif field == 'author':
                        # Merge author lists if different
                        if value not in canonical_entry[field]:
                            canonical_entry[field] = canonical_entry[field] + ' and ' + value
            
            # Update canonical entry
            self.bib_entries[canonical_key] = canonical_entry
    
    def generate_refs_bib(self, output_path: str, filter_to_cited: bool = True):
        """
        Generate unified refs.bib file with deduplicated entries.
        
        Args:
            output_path: Path to output .bib file
            filter_to_cited: If True, only include entries that are actually
                           cited in the document (professor's requirement)
        """
        # Create BibDatabase
        bib_db = BibDatabase()
        
        # Add only canonical entries (not duplicates)
        canonical_entries = []
        skipped_uncited = 0
        
        for cite_key, entry in self.bib_entries.items():
            # Skip if this key is mapped to another (it's a duplicate)
            if cite_key in self.citation_map:
                continue
            
            # Filter to only cited entries if requested
            if filter_to_cited and self.cited_keys:
                # Check if this key or any of its aliases are cited
                is_cited = cite_key in self.cited_keys
                
                # Also check aliases that map to this canonical key
                for alias, canonical in self.citation_map.items():
                    if canonical == cite_key and alias in self.cited_keys:
                        is_cited = True
                        break
                
                if not is_cited:
                    skipped_uncited += 1
                    logger.debug(f"Skipping uncited entry: {cite_key}")
                    continue
            
            canonical_entries.append(entry)
        
        bib_db.entries = canonical_entries
        
        # Write to file
        writer = BibTexWriter()
        writer.indent = '  '
        writer.order_entries_by = ('ID',)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(writer.write(bib_db))
        
        logger.info(f"Generated refs.bib with {len(canonical_entries)} entries "
                   f"(skipped {skipped_uncited} uncited)")
    
    def get_canonical_key(self, cite_key: str) -> str:
        """Get canonical citation key for a given key"""
        return self.citation_map.get(cite_key, cite_key)
    
    def get_cited_entries(self) -> Dict[str, Dict]:
        """
        Get only the BibTeX entries that are actually cited in the document.
        
        Returns:
            Dictionary of cite_key -> entry for cited entries only
        """
        cited_entries = {}
        
        for cite_key in self.cited_keys:
            # Get canonical key
            canonical = self.get_canonical_key(cite_key)
            if canonical in self.bib_entries:
                cited_entries[cite_key] = self.bib_entries[canonical]
        
        return cited_entries