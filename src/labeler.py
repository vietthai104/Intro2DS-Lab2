"""
Labeling utilities for reference matching
"""

import os
import json
import re
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from thefuzz import fuzz
from utils import normalize_text, normalize_author_name, extract_author_tokens
from config import (
    TITLE_EXACT_MATCH_THRESHOLD, TITLE_HIGH_CONFIDENCE_THRESHOLD,
    TITLE_NEGATIVE_THRESHOLD, AUTHOR_OVERLAP_MATCH_THRESHOLD,
    AUTHOR_OVERLAP_HIGH_THRESHOLD, MANUAL_LABELED_PAPERS
)

# Paths
LABELS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "labels")
MANUAL_LABELS_PATH = os.path.join(LABELS_DIR, "manual_labels.json")
AUTO_LABELS_PATH = os.path.join(LABELS_DIR, "auto_labels.json")


class LabelManager:
    """Manages manual and automatic labels for reference matching"""
    
    def __init__(self):
        self.manual_labels: Dict = {}
        self.auto_labels: Dict = {}
        self._load_labels()
    
    def _load_labels(self):
        """Load existing labels from JSON files"""
        if os.path.exists(MANUAL_LABELS_PATH):
            with open(MANUAL_LABELS_PATH, 'r', encoding='utf-8') as f:
                self.manual_labels = json.load(f)
        
        if os.path.exists(AUTO_LABELS_PATH):
            with open(AUTO_LABELS_PATH, 'r', encoding='utf-8') as f:
                self.auto_labels = json.load(f)
    
    def get_all_labels(self) -> List[Tuple[str, str, int]]:
        """
        Get all labels in tuple format for training
        Returns: List of (bib_key, matched_arxiv_id, label)
        """
        labels = []
        
        # Manual labels first (higher priority)
        for paper_id, pairs in self.manual_labels.items():
            for pair in pairs:
                labels.append((
                    pair['bib_key'],
                    pair['matched_arxiv_id'],
                    pair['label']
                ))
        
        # Auto labels
        for paper_id, pairs in self.auto_labels.items():
            for pair in pairs:
                # Skip if already manually labeled
                key = (pair['bib_key'], pair['matched_arxiv_id'])
                if not any(l[0] == key[0] and l[1] == key[1] for l in labels):
                    labels.append((
                        pair['bib_key'],
                        pair['matched_arxiv_id'],
                        pair['label']
                    ))
        
        return labels
    
    def get_labels_for_paper(self, paper_id: str) -> List[Tuple[str, str, int]]:
        """Get labels for a specific paper"""
        labels = []
        
        # Check manual labels
        if paper_id in self.manual_labels:
            for pair in self.manual_labels[paper_id]:
                labels.append((pair['bib_key'], pair['matched_arxiv_id'], pair['label']))
        
        # Check auto labels
        if paper_id in self.auto_labels:
            for pair in self.auto_labels[paper_id]:
                key = (pair['bib_key'], pair['matched_arxiv_id'])
                if not any(l[0] == key[0] and l[1] == key[1] for l in labels):
                    labels.append((pair['bib_key'], pair['matched_arxiv_id'], pair['label']))
        
        return labels
    
    def get_statistics(self) -> Dict:
        """Get labeling statistics"""
        all_labels = self.get_all_labels()
        positive = sum(1 for _, _, l in all_labels if l == 1)
        negative = sum(1 for _, _, l in all_labels if l == 0)
        
        manual_papers = set(self.manual_labels.keys())
        auto_papers = set(self.auto_labels.keys())
        
        return {
            "total_pairs": len(all_labels),
            "positive_pairs": positive,
            "negative_pairs": negative,
            "manual_papers": len(manual_papers),
            "auto_papers": len(auto_papers),
            "total_papers": len(manual_papers | auto_papers),
            "meets_requirements": len(manual_papers) >= 5 and len(all_labels) >= 20
        }


class AutoLabeler:
    """
    Automatic labeler using heuristics
    
    Heuristic rules:
    1. Exact title match → positive (label=1)
    2. High similarity threshold → positive
    3. Rule-based matching with author overlap
    4. Low similarity → negative (label=0)
    """
    
    # Thresholds from config (can be overridden)
    EXACT_MATCH_THRESHOLD = TITLE_EXACT_MATCH_THRESHOLD
    HIGH_CONFIDENCE_THRESHOLD = TITLE_HIGH_CONFIDENCE_THRESHOLD
    AUTHOR_OVERLAP_THRESHOLD = AUTHOR_OVERLAP_MATCH_THRESHOLD
    AUTHOR_OVERLAP_HIGH = AUTHOR_OVERLAP_HIGH_THRESHOLD
    NEGATIVE_THRESHOLD = TITLE_NEGATIVE_THRESHOLD
    
    def __init__(self):
        pass
    
    def compute_similarity(self, bib_entry: Dict, ref_meta: Dict) -> Dict:
        """Compute similarity features between bib entry and reference"""
        # Title similarity
        t1 = normalize_text(bib_entry.get('title', ''))
        t2 = normalize_text(ref_meta.get('title', ''))
        
        title_token_ratio = fuzz.token_set_ratio(t1, t2) / 100.0
        title_ratio = fuzz.ratio(t1, t2) / 100.0
        
        # Author overlap
        a1 = extract_author_tokens(bib_entry.get('author', ''))
        a2 = extract_author_tokens(ref_meta.get('authors', []))
        
        if a1 and a2:
            author_jaccard = len(a1 & a2) / len(a1 | a2)
            author_overlap = len(a1 & a2) / min(len(a1), len(a2))
        else:
            author_jaccard = 0.0
            author_overlap = 0.0
        
        # Year match
        year1 = bib_entry.get('year', '')
        year2 = ref_meta.get('year', '')
        if isinstance(year1, str):
            year1 = int(year1) if year1.isdigit() else 0
        if isinstance(year2, str):
            year2 = int(year2) if year2.isdigit() else 0
        year_match = 1.0 if year1 == year2 and year1 > 0 else 0.0
        
        return {
            'title_token_ratio': title_token_ratio,
            'title_ratio': title_ratio,
            'author_jaccard': author_jaccard,
            'author_overlap': author_overlap,
            'year_match': year_match
        }
    
    def label_pair(self, bib_entry: Dict, ref_meta: Dict) -> Optional[Tuple[int, str, float]]:
        """
        Determine label for a (bib_entry, reference) pair
        
        Returns: (label, reason, confidence) or None if uncertain
        """
        sim = self.compute_similarity(bib_entry, ref_meta)
        
        # Rule 1: Exact title match
        if sim['title_token_ratio'] >= self.EXACT_MATCH_THRESHOLD:
            return (1, "exact_title_match", sim['title_token_ratio'])
        
        # Rule 2: High confidence match (title + author)
        if (sim['title_token_ratio'] >= self.HIGH_CONFIDENCE_THRESHOLD and 
            sim['author_overlap'] >= self.AUTHOR_OVERLAP_THRESHOLD):
            confidence = (sim['title_token_ratio'] + sim['author_overlap']) / 2
            return (1, "high_confidence_match", confidence)
        
        # Rule 3: Strong author + year + moderate title
        if (sim['author_overlap'] >= self.AUTHOR_OVERLAP_HIGH and 
            sim['year_match'] == 1.0 and 
            sim['title_token_ratio'] >= 0.6):
            confidence = (sim['title_token_ratio'] + sim['author_overlap']) / 2
            return (1, "author_year_title_match", confidence)
        
        # Rule 4: Clear negative (low similarity)
        if sim['title_token_ratio'] < self.NEGATIVE_THRESHOLD:
            return (0, "low_similarity", 1.0 - sim['title_token_ratio'])
        
        # Uncertain - don't auto-label
        return None
    
    def generate_labels_for_paper(
        self, 
        paper_id: str,
        bib_entries: Dict,
        references: Dict,
        max_negatives_per_positive: int = 3
    ) -> List[Dict]:
        """
        Generate automatic labels for a paper        
        Args:
            paper_id: Paper ID
            bib_entries: Dict of cite_key -> bib entry
            references: Dict of ref_id -> reference metadata
            max_negatives_per_positive: Limit negative samples
        
        Returns: List of pair dictionaries (matches manual format)
        """
        pairs = []
        
        for cite_key, bib_entry in bib_entries.items():
            positives_for_key = []
            negatives_for_key = []
            
            for ref_id, ref_meta in references.items():
                result = self.label_pair(bib_entry, ref_meta)
                
                if result is None:
                    continue
                
                label, reason, confidence = result
                
                # Use manual label format: bib_key and matched_arxiv_id
                pair_data = {
                    "bib_key": cite_key,
                    "matched_arxiv_id": ref_id,
                    "label": label,
                    "confidence": round(confidence, 3),
                    "method": "auto_heuristic",
                    "reason": reason
                }
                
                if label == 1:
                    positives_for_key.append(pair_data)
                else:
                    negatives_for_key.append(pair_data)
            
            # Add all positives
            pairs.extend(positives_for_key)
            
            # Limit negatives per cite_key
            negatives_to_add = negatives_for_key[:max_negatives_per_positive]
            pairs.extend(negatives_to_add)
        
        return pairs


def generate_auto_labels(output_dir: str, paper_ids: List[str], save: bool = True, max_papers: int = None) -> Dict:
    """
    Generate automatic labels for multiple papers
    
    Args:
        output_dir: Path to lab2_output directory
        paper_ids: List of paper IDs to process
        save: Whether to save to auto_labels.json
        max_papers: Maximum number of papers to process (None = all)
    
    Returns: Complete auto labels data structure
    """
    labeler = AutoLabeler()
    all_labels = {}
    
    total_positive = 0
    total_negative = 0
    
    successfully_processed = 0
    attempted = 0
    skipped_count = 0
    
    for paper_id in paper_ids:
        # Stop if we've reached target
        if max_papers and successfully_processed >= max_papers:
            break
        
        attempted += 1
        paper_path = os.path.join(output_dir, paper_id)
        refs_bib_path = os.path.join(paper_path, "refs.bib")
        refs_json_path = os.path.join(paper_path, "references.json")
        
        if not os.path.exists(refs_json_path):
            print(f"  Skipping {paper_id}: no references.json")
            skipped_count += 1
            continue
        
        # Load references
        with open(refs_json_path, 'r', encoding='utf-8') as f:
            references = json.load(f)
        
        if not references:
            print(f"  Skipping {paper_id}: empty references")
            skipped_count += 1
            continue
        
        # Load BibTeX entries
        bib_entries = {}
        if os.path.exists(refs_bib_path):
            bib_entries = _parse_bib_file(refs_bib_path)
        
        if not bib_entries:
            print(f"  Skipping {paper_id}: no BibTeX entries")
            skipped_count += 1
            continue
        
        print(f"  Processing {paper_id}: {len(bib_entries)} bibs × {len(references)} refs")
        
        # Generate labels
        paper_labels = labeler.generate_labels_for_paper(
            paper_id, bib_entries, references
        )
        
        if paper_labels:
            all_labels[paper_id] = paper_labels
            positive = sum(1 for p in paper_labels if p['label'] == 1)
            negative = sum(1 for p in paper_labels if p['label'] == 0)
            total_positive += positive
            total_negative += negative
            successfully_processed += 1
            print(f"    Generated: {positive} positive, {negative} negative")
        else:
            print(f"  Skipping {paper_id}: no valid pairs generated")
            skipped_count += 1
    
    print(f"\nProcessing complete:")
    print(f"  - Attempted: {attempted} papers")
    print(f"  - Successfully processed: {successfully_processed} papers")
    print(f"  - Skipped: {skipped_count} papers")
    
    # Save in manual format (no wrapper)
    if save:
        os.makedirs(LABELS_DIR, exist_ok=True)
        with open(AUTO_LABELS_PATH, 'w', encoding='utf-8') as f:
            json.dump(all_labels, f, indent=2, ensure_ascii=False)
        print(f"\nSaved auto labels to {AUTO_LABELS_PATH}")
        print(f"Statistics:")
        print(f"  - Total papers: {len(all_labels)}")
        print(f"  - Total pairs: {total_positive + total_negative}")
        print(f"  - Positive pairs: {total_positive}")
        print(f"  - Negative pairs: {total_negative}")
    
    return all_labels


def _parse_bib_file(bib_path: str) -> Dict:
    """Parse a .bib file and return dict of cite_key -> entry"""
    import bibtexparser
    from bibtexparser.bparser import BibTexParser
    
    entries = {}
    try:
        with open(bib_path, 'r', encoding='utf-8', errors='ignore') as f:
            parser = BibTexParser(common_strings=True)
            bib_db = bibtexparser.load(f, parser=parser)
            for entry in bib_db.entries:
                cite_key = entry.get('ID', '')
                if cite_key:
                    entries[cite_key] = entry
    except Exception as e:
        print(f"    Warning: Error parsing {bib_path}: {e}")
    
    return entries


def validate_labels() -> Dict:
    """
    Validate that labeling meets requirements
    
    Requirements:
    - At least 5 manually labeled papers
    - Each manually labeled paper must have at least 20 VALID matches (label=1)
    - Papers with < 20 valid matches are invalid samples
    """
    manager = LabelManager()
    stats = manager.get_statistics()
    
    issues = []
    invalid_papers = []
    
    if stats['manual_papers'] < 5:
        issues.append(f"Need at least 5 manually labeled papers (have {stats['manual_papers']})")
    
    # Check each manual paper has at least 20 VALID matches (label=1)
    for paper_id, pairs in manager.manual_labels.items():
        valid_matches = sum(1 for p in pairs if p['label'] == 1)
        if valid_matches < 20:
            issues.append(f"Paper {paper_id} has only {valid_matches} valid matches (need 20)")
            invalid_papers.append(paper_id)
    
    if stats['positive_pairs'] == 0:
        issues.append("No positive labels found")
    
    if stats['negative_pairs'] == 0:
        issues.append("No negative labels found (needed for training)")
    
    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "statistics": stats,
        "invalid_papers": invalid_papers
    }


def print_label_summary():
    """Print a summary of current labels"""
    manager = LabelManager()
    stats = manager.get_statistics()
    
    print("\n" + "="*50)
    print("LABELING SUMMARY")
    print("="*50)
    print(f"Manual papers:    {stats['manual_papers']}")
    print(f"Auto papers:      {stats['auto_papers']}")
    print(f"Total papers:     {stats['total_papers']}")
    print(f"Total pairs:      {stats['total_pairs']}")
    print(f"  - Positive:     {stats['positive_pairs']}")
    print(f"  - Negative:     {stats['negative_pairs']}")
    print(f"Meets requirements: {'Yes' if stats['meets_requirements'] else 'No'}")
    
    # Show per-paper valid match counts for manual papers
    if manager.manual_labels:
        print("\nManual papers - Valid matches (label=1) per paper:")
        for paper_id, pairs in manager.manual_labels.items():
            valid_matches = sum(1 for p in pairs if p['label'] == 1)
            status = "Yes" if valid_matches >= 20 else "No"
            print(f"  {status} {paper_id}: {valid_matches} valid matches")
    
    validation = validate_labels()
    if validation['issues']:
        print("\nIssues:")
        for issue in validation['issues']:
            print(f" {issue}")
    
    if validation.get('invalid_papers'):
        print(f"\nInvalid papers (< 20 valid matches): {len(validation['invalid_papers'])}")
        for paper_id in validation['invalid_papers']:
            print(f"  - {paper_id}")
    print("="*50)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python labeler.py auto <output_dir> [max_papers] [paper_ids...]")
        print("    - If no max_papers specified, auto-labels 10% of remaining papers")
        print("    - Example: python labeler.py auto data/lab2_output 500")
        print("  python labeler.py validate")
        print("  python labeler.py summary")
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "auto":
        if len(sys.argv) < 3:
            print("Error: Please provide output directory")
            sys.exit(1)
        
        output_dir = sys.argv[2]
        
        if len(sys.argv) > 3:
            # Check if first arg is a number (max papers limit)
            if sys.argv[3].isdigit():
                max_papers = int(sys.argv[3])
                paper_ids = sys.argv[4:] if len(sys.argv) > 4 else None
            else:
                max_papers = None
                paper_ids = sys.argv[3:]
        else:
            max_papers = None
            paper_ids = None
        
        # If no specific papers provided, get all papers
        if not paper_ids:
            paper_ids = [d for d in os.listdir(output_dir) 
                        if os.path.isdir(os.path.join(output_dir, d))]
        
        # Filter out manually labeled papers
        original_count = len(paper_ids)
        paper_ids = [pid for pid in paper_ids if pid not in MANUAL_LABELED_PAPERS]
        
        if original_count > len(paper_ids):
            print(f"Filtered out {original_count - len(paper_ids)} manually labeled papers")
        
        # Calculate default max_papers as 10% of remaining if not specified
        if max_papers is None:
            total_papers = len([d for d in os.listdir(output_dir) 
                               if os.path.isdir(os.path.join(output_dir, d))])
            remaining_papers = total_papers - len(MANUAL_LABELED_PAPERS)
            max_papers = max(int(remaining_papers * 0.1), 100)  # At least 100 papers
            print(f"Auto-labeling 10% of remaining papers: {max_papers} papers")
        
        print(f"Generating auto labels for up to {max_papers} papers...")
        generate_auto_labels(output_dir, paper_ids, max_papers=max_papers)
        print_label_summary()
    
    elif command == "validate":
        result = validate_labels()
        print_label_summary()
        sys.exit(0 if result['valid'] else 1)
    
    elif command == "summary":
        print_label_summary()
    
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)
