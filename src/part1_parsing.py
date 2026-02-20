import os
import json
import shutil
import logging
import argparse
from processor import LatexParser
from config import LAB1_DATA_DIR, OUTPUT_DIR, REQUIRED_INPUT_FILES

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def process_paper(paper_id, parser):
    """Process a single paper with all versions - Part 1: Parsing & Hierarchy only"""
    logger.info(f"Processing paper: {paper_id}")
    
    lab1_paper_path = os.path.join(LAB1_DATA_DIR, paper_id)
    output_paper_path = os.path.join(OUTPUT_DIR, paper_id)
    
    if not os.path.isdir(lab1_paper_path):
        logger.warning(f"  Skipping {paper_id}: not a directory")
        return False
    
    # Create output directory
    os.makedirs(output_paper_path, exist_ok=True)
    
    # Copy metadata.json and references.json from Lab 1
    for filename in REQUIRED_INPUT_FILES:
        src = os.path.join(lab1_paper_path, filename)
        dst = os.path.join(output_paper_path, filename)
        if os.path.exists(src):
            shutil.copy2(src, dst)
    
    # Find all versions (Lab 1 structure: tex/<paper_id>v1, tex/<paper_id>v2, ...)
    tex_base_dir = os.path.join(lab1_paper_path, 'tex')
    if not os.path.isdir(tex_base_dir):
        logger.warning(f"  No tex directory found for {paper_id}")
        return False
    
    version_dirs = []
    for item in os.listdir(tex_base_dir):
        item_path = os.path.join(tex_base_dir, item)
        if os.path.isdir(item_path) and item.startswith(paper_id):
            # Extract version number: "<paper_id>v1" -> "1"
            version_match = item[len(paper_id):].lstrip('v')
            try:
                version_num = int(version_match) if version_match else 1
                version_dirs.append((version_num, item_path))
            except ValueError:
                continue
    
    if not version_dirs:
        logger.warning(f"  No version directories found for {paper_id}")
        return False
    
    # Sort by version number
    version_dirs.sort(key=lambda x: x[0])
    
    # Process each version
    all_hierarchies = {}
    
    for version_num, version_dir in version_dirs:
        logger.info(f"  Processing version {version_num}")
        
        # Reset visited files tracker for each version
        parser.reset_visited_files()
        
        # Find main .tex file
        main_tex = parser.find_main_tex(version_dir)
        if not main_tex:
            logger.warning(f"    Could not find main .tex file in {version_dir}")
            continue
        
        # Merge files
        raw_content = parser.merge_files(main_tex)
        if not raw_content:
            logger.warning(f"    Empty content for version {version_num}")
            continue
        
        # Parse hierarchy
        hierarchy = parser.parse(raw_content)
        all_hierarchies[str(version_num)] = hierarchy
        
        # Parse BibTeX files for this version
        parser.parse_bib_files(version_dir)
    
    # Deduplicate BibTeX entries
    parser.deduplicate_bibtex()
    
    # Save hierarchy.json (deduplicated across versions)
    hierarchy_output = {
        "elements": parser.elements,
        "hierarchy": all_hierarchies
    }
    
    with open(os.path.join(output_paper_path, "hierarchy.json"), "w", encoding='utf-8') as f:
        json.dump(hierarchy_output, f, indent=2, ensure_ascii=False)
    
    # Generate refs.bib (filtered to only cited entries per professor's requirement)
    refs_bib_path = os.path.join(output_paper_path, "refs.bib")
    parser.generate_refs_bib(refs_bib_path, filter_to_cited=True)
    
    logger.info(f"  Finished processing {paper_id}")
    return True

def main():
    # Parse command line arguments
    arg_parser = argparse.ArgumentParser(description='Part 1: Hierarchical Parsing and Standardization')
    arg_parser.add_argument('--start', type=str, default=None,
                           help='Paper ID to start processing from (skip papers before this)')
    arg_parser.add_argument('--only', type=str, default=None,
                           help='Process only this specific paper ID')
    args = arg_parser.parse_args()
    
    print("="*60)
    print("PART 1: Hierarchical Parsing and Standardization")
    print("="*60)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Get all paper IDs
    if not os.path.exists(LAB1_DATA_DIR):
        print(f"Error: Lab 1 data directory not found: {LAB1_DATA_DIR}")
        return
    
    paper_ids = sorted([d for d in os.listdir(LAB1_DATA_DIR) 
                        if os.path.isdir(os.path.join(LAB1_DATA_DIR, d))])
    
    # Handle --only option
    if args.only:
        if args.only in paper_ids:
            paper_ids = [args.only]
            print(f"Processing only paper: {args.only}")
        else:
            print(f"Error: Paper ID '{args.only}' not found")
            return
    # Handle --start option
    elif args.start:
        if args.start in paper_ids:
            start_idx = paper_ids.index(args.start)
            paper_ids = paper_ids[start_idx:]
            print(f"Starting from paper: {args.start} (skipping {start_idx} papers)")
        else:
            print(f"Error: Start paper ID '{args.start}' not found")
            return
    
    print(f"Found {len(paper_ids)} papers to process\n")
    
    # Process all papers
    success_count = 0
    failed_papers = []
    
    for i, paper_id in enumerate(paper_ids, 1):
        print(f"\n[{i}/{len(paper_ids)}]", end=" ")
        
        # Create new parser for each paper
        parser = LatexParser(publication_id=paper_id)
        
        # Process paper
        success = process_paper(paper_id, parser)
        
        if success:
            success_count += 1
        else:
            failed_papers.append(paper_id)
    
    # Summary
    print("\n" + "="*60)
    print("PART 1 COMPLETE - Summary")
    print("="*60)
    print(f"Successfully processed: {success_count}/{len(paper_ids)} papers")
    
    if failed_papers:
        print(f"\nFailed papers ({len(failed_papers)}):")
        for paper_id in failed_papers:
            print(f"  - {paper_id}")
    
    print(f"\nOutput directory: {OUTPUT_DIR}")   

if __name__ == "__main__":
    main()
