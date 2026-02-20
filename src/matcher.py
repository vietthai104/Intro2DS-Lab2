import numpy as np
import pandas as pd
import re
from typing import Dict, List, Tuple, Union, Optional
from thefuzz import fuzz
from lightgbm import LGBMRanker
from sklearn.ensemble import RandomForestClassifier
from collections import defaultdict
from utils import normalize_text, normalize_author_name, extract_author_tokens
from config import (
    YEAR_DIFF_NORMALIZER, DEFAULT_FEATURE_WEIGHTS
)

FEATURE_NAMES = [
    'title_token_set',
    'title_partial',
    'title_ratio',
    'author_jaccard',
    'author_overlap',
    'title_len_ratio',
    'year_diff_normalized',
    'year_exact_match',
    'common_words_ratio',
    'venue_similarity',
    'year_proximity_score',
    'section_type',
    'section_depth',
    'citation_density',
    'has_arxiv_id'
]

# Venue type mapping for similarity
VENUE_TYPE_HIERARCHY = {
    'article': {'journal', 'article'},
    'inproceedings': {'conference', 'inproceedings', 'proceedings'},
    'book': {'book', 'inbook', 'incollection'},
    'misc': {'misc', 'unpublished', 'techreport'},
}

class RefMatcher:
    def __init__(self, method: str = 'ranker'):
        """
        method: 'ranker' (LGBMRanker), 'baseline' (weighted similarity), 'rf' (RandomForest)
        """
        self.method = method
        self.model: Optional[Union[LGBMRanker, RandomForestClassifier]] = None
        self.feature_weights: Optional[np.ndarray] = None  # For baseline method
        
        if method == 'ranker':
            # LightGBM Ranker - optimized for ranking
            self.model = LGBMRanker(
                objective='lambdarank',
                metric='ndcg',
                n_estimators=100,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42
            )
        elif method == 'rf':
            # Random Forest fallback
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced'  # Handle imbalance
            )

    def get_features(self, bib_entry: Dict, ref_meta: Dict, context: Optional[Dict] = None) -> List[float]:
        """
        Enhanced feature engineering for reference matching.
        
        Features:
        1-3: Title similarity (token_set, partial, ratio)
        4-5: Author similarity (jaccard, overlap)
        6: Title length ratio
        7-8: Year features (normalized diff, exact match)
        9: Common word ratio
        10: Venue/publication type similarity
        11: Year proximity score (sigmoid-based)
        12-14: Hierarchical context (section type, depth, citation density)
        15: Has arXiv ID match
        """
        # Normalize titles
        t1 = normalize_text(bib_entry.get('title', ''))
        t2 = normalize_text(ref_meta.get('title', ''))
        
        # Extract author tokens
        a1_tokens = extract_author_tokens(bib_entry.get('author', ''))
        a2_tokens = extract_author_tokens(ref_meta.get('authors', []))
        
        # Feature 1-3: Title similarity scores
        title_token_set = fuzz.token_set_ratio(t1, t2) / 100.0
        title_partial = fuzz.partial_ratio(t1, t2) / 100.0
        title_ratio = fuzz.ratio(t1, t2) / 100.0
        
        # Feature 4-5: Author similarity
        if a1_tokens and a2_tokens:
            author_jaccard = len(a1_tokens & a2_tokens) / len(a1_tokens | a2_tokens)
            author_overlap = len(a1_tokens & a2_tokens) / min(len(a1_tokens), len(a2_tokens))
        else:
            author_jaccard = 0.0
            author_overlap = 0.0
        
        # Feature 6: Title length ratio
        len_ratio = min(len(t1), len(t2)) / max(len(t1), len(t2), 1)
        
        # Feature 7-8: Year features (enhanced extraction)
        year1 = self._extract_year(bib_entry.get('year', 0))
        year2 = self._extract_year(ref_meta.get('year', 0))
        year_diff = abs(year1 - year2) if (year1 and year2) else 0
        year_match = 1.0 if year1 == year2 and year1 > 0 else 0.0
        
        # Feature 9: Common words ratio in title
        t1_words = set(t1.split())
        t2_words = set(t2.split())
        common_words = len(t1_words & t2_words) / max(len(t1_words), 1)
        
        # Feature 10: Venue/publication type similarity
        venue_sim = self._venue_similarity(
            bib_entry.get('ENTRYTYPE', '').lower(),
            ref_meta.get('venue', ''),
            bib_entry.get('booktitle', ''),
            bib_entry.get('journal', '')
        )
        
        # Feature 11: Year proximity score (sigmoid decay)
        year_proximity = self._year_proximity_score(year_diff)
        
        # Features 12-14: Hierarchical context features
        section_type = 0.0
        section_depth = 0.0
        citation_density = 0.0
        
        if context:
            section_type = context.get('section_type', 0.0)  # 0=intro, 0.5=body, 1.0=conclusion
            section_depth = min(context.get('depth', 0) / 5.0, 1.0)  # Normalize depth
            citation_density = min(context.get('citation_density', 0.0), 1.0)
        
        # Feature 15: Has arXiv ID in entry
        has_arxiv_id = 1.0 if self._has_arxiv_id(bib_entry) else 0.0
        
        return [
            title_token_set,      # 0
            title_partial,        # 1
            title_ratio,          # 2
            author_jaccard,       # 3
            author_overlap,       # 4
            len_ratio,            # 5
            year_diff / YEAR_DIFF_NORMALIZER,  # 6
            year_match,           # 7
            common_words,         # 8
            venue_sim,            # 9
            year_proximity,       # 10
            section_type,         # 11
            section_depth,        # 12
            citation_density,     # 13
            has_arxiv_id,         # 14
        ]
    
    def _extract_year(self, year_value) -> int:
        """
        Extract year from various formats with robust handling.
        """
        if not year_value:
            return 0
        
        if isinstance(year_value, int):
            return year_value if 1900 <= year_value <= 2100 else 0
        
        year_str = str(year_value)
        
        # Pattern 1: 4-digit year (19xx or 20xx)
        match = re.search(r'\b(19|20)\d{2}\b', year_str)
        if match:
            year = int(match.group(0))
            if 1900 <= year <= 2100:
                return year
        
        # Pattern 2: Year in ISO date format (YYYY-MM-DD)
        match = re.search(r'^(19|20)\d{2}', year_str)
        if match:
            year = int(match.group(0))
            if 1900 <= year <= 2100:
                return year
        
        # Pattern 3: Direct conversion for clean numeric strings
        cleaned = re.sub(r'[^0-9]', '', year_str)
        if len(cleaned) == 4:
            try:
                year = int(cleaned)
                if 1900 <= year <= 2100:
                    return year
            except ValueError:
                pass
        
        return 0

    def _venue_similarity(self, entry_type: str, ref_venue: str, 
                         bib_booktitle: str, bib_journal: str) -> float:
        """
        Calculate venue/publication type similarity.
        Considers both entry type and venue/journal names.
        """
        if not entry_type:
            return 0.5  # Unknown type
        
        # Check if entry type matches venue type
        type_match = 0.0
        ref_venue_lower = ref_venue.lower() if ref_venue else ''
        
        for type_name, type_aliases in VENUE_TYPE_HIERARCHY.items():
            if entry_type in type_aliases:
                # Check if reference venue suggests same type
                if any(keyword in ref_venue_lower for keyword in ['conference', 'proceedings', 'workshop']):
                    type_match = 1.0 if 'inproceedings' in type_aliases else 0.3
                elif any(keyword in ref_venue_lower for keyword in ['journal', 'transactions']):
                    type_match = 1.0 if 'article' in type_aliases else 0.3
                else:
                    type_match = 0.5  # Unknown venue type
                break
        
        # Check venue name similarity if available
        venue_name_sim = 0.0
        bib_venue = bib_booktitle or bib_journal or ''
        if bib_venue and ref_venue:
            venue_name_sim = fuzz.token_set_ratio(
                normalize_text(bib_venue),
                normalize_text(ref_venue)
            ) / 100.0
        
        # Combine type match and name similarity
        return max(type_match, venue_name_sim * 0.7)
    
    def _year_proximity_score(self, year_diff: int) -> float:
        """
        Calculate year proximity score using sigmoid decay.
        Papers published in same/adjacent years are more likely to cite each other.
        """
        if year_diff == 0:
            return 1.0
        return 1.0 / (1.0 + (year_diff / 3.0) ** 2)
    
    def _has_arxiv_id(self, bib_entry: Dict) -> bool:
        """
        Check if BibTeX entry has an arXiv ID.
        Entries with arXiv IDs are more likely to match arXiv references.
        """
        # Check common fields for arXiv ID
        eprint = bib_entry.get('eprint', '')
        archiveprefix = bib_entry.get('archiveprefix', '').lower()
        url = bib_entry.get('url', '').lower()
        
        # Check if eprint exists and archivePrefix is arXiv
        if eprint and archiveprefix == 'arxiv':
            return True
        
        # Check if URL contains arxiv.org
        if 'arxiv' in url:
            return True
        
        # Check if eprint looks like an arXiv ID (YYMM.NNNNN)
        if eprint and re.match(r'^\d{4}\.\d{4,5}', eprint):
            return True
        
        return False
    
    def train(self, bib_list, ref_dict, labels, context_dict=None):
        """
        Train on m x n pairs
        Args:
            bib_list: Dict of bib_key -> bib_entry
            ref_dict: Dict of ref_id -> ref_metadata
            labels: List of (bib_key, ref_id, label) tuples
            context_dict: Optional dict of bib_key -> context features
        """
        if self.method == 'baseline':
            # Baseline: learn weights from data
            self._train_baseline(bib_list, ref_dict, labels, context_dict)
            return
        
        # Build training data
        X, y = [], []
        groups = []  # For ranker: number of candidates per query
        current_query = None
        query_size = 0
        
        # Group by bib_key for ranker
        label_dict = defaultdict(list)
        for b_key, r_id, label in labels:
            label_dict[b_key].append((r_id, label))
        
        for b_key, candidates in label_dict.items():
            if b_key not in bib_list:
                continue
            
            # Get context for this bib entry if available
            context = context_dict.get(b_key) if context_dict else None
            
            for r_id, label in candidates:
                if r_id not in ref_dict:
                    continue
                X.append(self.get_features(bib_list[b_key], ref_dict[r_id], context))
                y.append(label)
                query_size += 1
            
            if query_size > 0:
                groups.append(query_size)
                query_size = 0
        
        X = np.array(X)
        y = np.array(y)
        
        # Convert to DataFrame with feature names for better model interpretability
        X_df = pd.DataFrame(X, columns=FEATURE_NAMES)
        
        if self.method == 'ranker':
            # Train LGBMRanker with query groups [cite: 60]
            self.model.fit(X_df, y, group=groups)
        else:
            # Train classifier (RF)
            self.model.fit(X_df, y)
    
    def _train_baseline(self, bib_list, ref_dict, labels, context_dict=None):
        """Learn weights for baseline from positive examples"""
        positive_features = []
        for b_key, r_id, label in labels:
            if label == 1 and b_key in bib_list and r_id in ref_dict:
                context = context_dict.get(b_key) if context_dict else None
                positive_features.append(self.get_features(bib_list[b_key], ref_dict[r_id], context))
        
        if positive_features:
            # Simple heuristic: use average of positive examples
            avg_features = np.mean(positive_features, axis=0)
            self.feature_weights = avg_features / (np.sum(avg_features) + 1e-6)
        else:
            # Use config default weights
            self.feature_weights = np.array(DEFAULT_FEATURE_WEIGHTS)

    def predict_top5(self, bib_entry, ref_dict, context=None):
        """
        Return top 5 candidates
        
        Args:
            bib_entry: BibTeX entry dict
            ref_dict: Dict of ref_id -> reference metadata
            context: Optional context features for this citation
        """
        scores = []
        
        for r_id, r_meta in ref_dict.items():
            feat = self.get_features(bib_entry, r_meta, context)
            
            if self.method == 'baseline':
                # Weighted sum
                score = float(np.dot(feat, self.feature_weights)) if self.feature_weights is not None else 0.0
            elif self.method == 'ranker':
                # LGBMRanker prediction - use DataFrame with feature names
                feat_df = pd.DataFrame([feat], columns=FEATURE_NAMES)
                pred = self.model.predict(feat_df)  # type: ignore
                score = float(pred[0]) if isinstance(pred, np.ndarray) else float(pred)
            else:
                # Classifier probability (only for RF method) - use DataFrame with feature names
                feat_df = pd.DataFrame([feat], columns=FEATURE_NAMES)
                proba = self.model.predict_proba(feat_df)  # type: ignore
                score = float(proba[0][1])
            
            scores.append((r_id, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return [s[0] for s in scores[:5]]

def calculate_mrr(preds, gt):
    score = 0
    valid_count = 0
    
    for b_key, correct_id in gt.items():
        # Only count this entry if it has a valid match (correct_id exists)
        if correct_id:  # Ensure the match is not None/empty
            valid_count += 1
            if b_key in preds and correct_id in preds[b_key]:
                rank = preds[b_key].index(correct_id) + 1
                score += 1 / rank
    
    return score / valid_count if valid_count > 0 else 0