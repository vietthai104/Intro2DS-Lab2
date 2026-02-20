import os
import json
import pickle
from processor import LatexParser
from matcher import RefMatcher, calculate_mrr
from config import (
    OUTPUT_DIR, 
    TRAIN_SET, VAL_SET, TEST_SET,
    MATCHER_METHOD, MODEL_SAVE_PATH,
    get_partition
)
from labeler import LabelManager, print_label_summary
from visualize import plot_feature_importance, plot_mrr_results

def generate_predictions(paper_id, output_path, bib_entries, citation_map, matcher, partition):
    """Generate pred.json for train/val/test papers"""
    # Load references from Lab 1
    refs_path = os.path.join(output_path, "references.json")
    if not os.path.exists(refs_path):
        print(f"    No references.json found for {paper_id}")
        return
    
    with open(refs_path, 'r', encoding='utf-8') as f:
        refs = json.load(f)
    
    if not refs:
        print(f"    Empty references for {paper_id}")
        return
    
    if not bib_entries:
        print(f"    No BibTeX entries found for {paper_id}")
        return
    
    # Generate predictions
    predictions = {}
    for cite_key in bib_entries:
        # Get canonical key if there's deduplication
        canonical_key = cite_key
        for original, canonical in citation_map.items():
            if cite_key == original:
                canonical_key = canonical
                break
        
        if canonical_key in bib_entries:
            predictions[cite_key] = matcher.predict_top5(bib_entries[canonical_key], refs)
    
    # Load ground truth from label manager
    label_manager = LabelManager()
    paper_labels = label_manager.get_labels_for_paper(paper_id)
    
    groundtruth = {}
    for cite_key, ref_id, label in paper_labels:
        if label == 1:  # Only store positive matches as ground truth
            groundtruth[cite_key] = ref_id
    filtered_predictions = {}
    for cite_key, pred_list in predictions.items():
        if cite_key in groundtruth:
            filtered_predictions[cite_key] = pred_list
    
    # Save pred.json
    pred_output = {
        "partition": partition,
        "groundtruth": groundtruth,
        "prediction": filtered_predictions
    }
    
    with open(os.path.join(output_path, "pred.json"), "w", encoding='utf-8') as f:
        json.dump(pred_output, f, indent=2, ensure_ascii=False)

def load_paper_bibtex(paper_id):
    """Load BibTeX entries from a processed paper's refs.bib"""
    output_paper_path = os.path.join(OUTPUT_DIR, paper_id)
    refs_bib_path = os.path.join(output_paper_path, "refs.bib")
    
    if not os.path.exists(refs_bib_path):
        return {}, {}
    
    # Parse the refs.bib file
    bib_entries = {}
    citation_map = {}
    
    with open(refs_bib_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Simple BibTeX parser for our needs
    import re
    pattern = r'@(\w+)\{([^,]+),\s*\n(.*?)\n\}'
    matches = re.finditer(pattern, content, re.DOTALL)
    
    for match in matches:
        entry_type = match.group(1)
        cite_key = match.group(2).strip()
        fields_text = match.group(3)
        
        # Parse fields
        fields = {'type': entry_type}
        field_pattern = r'(\w+)\s*=\s*\{([^}]*)\}'
        for field_match in re.finditer(field_pattern, fields_text):
            field_name = field_match.group(1).strip().lower()
            field_value = field_match.group(2).strip()
            fields[field_name] = field_value
        
        bib_entries[cite_key] = fields
    
    return bib_entries, citation_map

def main():
    print("PART 2: Reference Matching Pipeline") 
    if not os.path.exists(OUTPUT_DIR):
        print(f"Error: Output directory not found: {OUTPUT_DIR}")
        print("Please run part1_parsing.py first!")
        return
    
    label_manager = LabelManager()
    train_labels = label_manager.get_all_labels()
    
    if not train_labels:
        print("\nWarning: No labels found in data/labels/")
        print("Please create manual labels before running Part 2!")
        print("\nLabel file locations:")
        print("  - data/labels/manual_labels.json")
        print("  - data/labels/auto_labels.json")
        return
    
    print(f"\nTrain set: {len(TRAIN_SET)} papers")
    print(f"Validation set: {len(VAL_SET)} papers")
    print(f"Test set: {len(TEST_SET)} papers")
    
    print("\n" + "-"*60)
    print_label_summary()
    print("-"*60)

    print("\n" + "="*60)
    print("PHASE 1: Collecting training data...")
    print("="*60)
    
    all_train_bibs = {}
    all_train_refs = {}
    
    for paper_id in TRAIN_SET:
        # Load BibTeX entries from refs.bib
        bib_entries, _ = load_paper_bibtex(paper_id)
        
        if bib_entries:
            all_train_bibs.update(bib_entries)
        
        # Load references
        refs_path = os.path.join(OUTPUT_DIR, paper_id, "references.json")
        if os.path.exists(refs_path):
            with open(refs_path, 'r', encoding='utf-8') as f:
                refs = json.load(f)
                all_train_refs.update(refs)
    
    print(f"Collected {len(all_train_bibs)} BibTeX entries from train set")
    print(f"Collected {len(all_train_refs)} references from train set")
    
    if not all_train_bibs or not all_train_refs:
        print("\nError: No training data found!")
        print("Please ensure Part 1 has been completed for train set papers.")
        return
    
# Train model
    print("\n" + "="*60)
    print("PHASE 2: Training matching model...")
    print("="*60)
    
    # Initialize matcher
    matcher = RefMatcher(method=MATCHER_METHOD)
    
    # Train model
    print(f"Training with {len(train_labels)} labels...")
    matcher.train(all_train_bibs, all_train_refs, train_labels)
    
    # Save trained model
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH) if os.path.dirname(MODEL_SAVE_PATH) else "models", exist_ok=True)
    
    try:
        with open(MODEL_SAVE_PATH, 'wb') as f:
            pickle.dump(matcher, f)
        print(f"Model saved to {MODEL_SAVE_PATH}")
    except Exception as e:
        print(f"Warning: Could not save model: {e}")
    
    print("Training complete!")
    
#Generate predictions for train/val/test sets
    print("\n" + "="*60)
    print("PHASE 3: Generating predictions...")
    print("="*60)
    
    labeled_papers = TRAIN_SET + VAL_SET + TEST_SET
    
    for paper_id in labeled_papers:
        partition = get_partition(paper_id)
        output_paper_path = os.path.join(OUTPUT_DIR, paper_id)
        
        if not os.path.exists(output_paper_path):
            print(f"Warning: Paper {paper_id} not found in output directory")
            continue
        
        print(f"Generating predictions for {paper_id} (partition: {partition})")
        
        # Load BibTeX entries
        bib_entries, citation_map = load_paper_bibtex(paper_id)
        
        if bib_entries:
            generate_predictions(paper_id, output_paper_path, bib_entries, citation_map, matcher, partition)
    

# Evaluate on validation and test sets
    print("\n" + "="*60)
    print("PHASE 4: Evaluation Results")
    print("="*60)
    
    mrr_results = {}
    
    for partition_name, partition_set in [("Train", TRAIN_SET), ("Validation", VAL_SET), ("Test", TEST_SET)]:
        if not partition_set:
            continue
        
        all_preds = {}
        all_gt = {}
        
        for paper_id in partition_set:
            pred_path = os.path.join(OUTPUT_DIR, paper_id, "pred.json")
            if os.path.exists(pred_path):
                with open(pred_path, 'r', encoding='utf-8') as f:
                    pred_data = json.load(f)
                    all_preds.update(pred_data.get('prediction', {}))
                    all_gt.update(pred_data.get('groundtruth', {}))
        
        if all_gt:
            mrr = calculate_mrr(all_preds, all_gt)
            mrr_results[partition_name] = mrr
            print(f"{partition_name} MRR: {mrr:.4f}")
        else:
            print(f"{partition_name} MRR: N/A (no ground truth available)")
    
    # Generate visualization plots
    print("\n" + "="*60)
    print("PHASE 5: Generating Visualizations")
    print("="*60)
    
    # Plot feature importance
    print("\nGenerating feature importance plot...")
    plot_feature_importance(matcher)
    
    # Plot MRR comparison
    if mrr_results:
        print("\nGenerating MRR comparison plot...")
        plot_mrr_results(mrr_results)
    else:
        print("Skipping MRR plot (no results available)")
    
    print("\n" + "="*60)
    print("COMPLETE!")
    print("="*60)
    print(f"\nPrediction files (pred.json) generated for {len(labeled_papers)} papers")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Plots saved to: plots/")

if __name__ == "__main__":
    main()
