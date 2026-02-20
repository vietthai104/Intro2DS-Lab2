# Lab 2: LaTeX Parsing and Reference Matching

**Student ID:** 20120187
**Course:** Introduction to Data Science  
**Lab:** Lab 2 - Data Parsing, Standardization, and ML-Based Reference Matching

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Environment Setup](#environment-setup)
3. [Configuration](#configuration)
4. [Code Execution](#code-execution)
5. [Output Structure](#output-structure)
6. [Troubleshooting](#troubleshooting)

---

## Project Overview

This project implements a two-part pipeline:
- **Part 1:** Hierarchical parsing of LaTeX papers
- **Part 2:** ML-based reference matching

- **Part 1: Hierarchical Parsing** - Converts raw LaTeX source files into structured JSON hierarchies, extracting document structure, mathematical expressions, figures, tables, and BibTeX references.
- **Part 2: Reference Matching** - Uses machine learning to match BibTeX entries extracted from papers with external reference metadata from Semantic Scholar.

The system processes outputs from Lab 1 (raw LaTeX + metadata + references) and produces structured data suitable for analysis and evaluation.

---

## Environment Setup

### Step 1: Clone or Extract the Project

Ensure the project directory structure looks like this:

```
Lab2/
├── src/
│   ├── config.py
│   ├── processor.py
│   ├── matcher.py
│   ├── labeler.py
│   ├── utils.py
│   ├── visualize.py
│   ├── part1_parsing.py
│   ├── part2_matching.py
│   └── requirements.txt
├── data/
│   └── lab2_output/
├── models/
├── plots/
└── README.md
```

### Step 2: Create a Virtual Environment (Recommended)

Creating a virtual environment isolates project dependencies and prevents conflicts with other Python projects.

**On Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On Windows (Command Prompt):**

```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**On macOS/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` appear in your terminal prompt, indicating the virtual environment is active.

### Step 3: Install Dependencies

With the virtual environment activated, install all required Python packages:

```powershell
cd src
pip install -r requirements.txt
```

**Required Packages:**
- `numpy` - Numerical computing
- `scikit-learn` - Machine learning models and metrics
- `pylatexenc` - LaTeX parsing and text extraction
- `thefuzz` - Fuzzy string matching
- `python-levenshtein` - Fast string similarity computation
- `lightgbm` - Gradient boosting framework
- `bibtexparser` - BibTeX file parsing
- `pandas` - Data manipulation and analysis
- `matplotlib` - Data visualization

### Step 4: Verify Installation

Test that all packages are installed correctly:

```powershell
python -c "import sklearn, lightgbm, bibtexparser, pylatexenc; print('All packages installed successfully')"
```

---

## Configuration

Before running the code, you **must** configure the data paths in [src/config.py](src/config.py):

### Critical Configuration Variables

Open `src/config.py` and modify the following:

```python
# Path to Lab 1 output directory (contains paper folders with LaTeX, metadata, references)
LAB1_DATA_DIR = "D:\\HocTap\\IntroDataScience\\ThucHanh\\ArxivData\\20120187"

# Path where Lab 2 outputs will be saved
OUTPUT_DIR = "data/lab2_output"
```

**Important:** Replace `LAB1_DATA_DIR` with the absolute path to your Lab 1 data directory. This directory should contain subdirectories for each paper (e.g., `202510-00824/`, `202510-00825/`, etc.).

The configuration file also defines train/val/test splits and labeled papers (pre-configured).

---

## Code Execution

### Full Pipeline (Recommended)

To run the complete pipeline from start to finish:

```powershell
# Navigate to src directory
cd src

# Run Part 1: Hierarchical parsing and BibTeX extraction
python part1_parsing.py

# Run Part 2: Reference matching with ML model
python part2_matching.py
```

**Execution Time:**
- Part 1: 5-15 minutes (depends on number of papers and LaTeX complexity)
- Part 2: 3-8 minutes (depends on dataset size and model training)

### Part 1: Hierarchical Parsing

```powershell
python part1_parsing.py
```

**Optional Arguments:**
```powershell
# Process specific papers
python part1_parsing.py --papers 202510-00891 202510-00989

# Process a range
python part1_parsing.py --start-index 0 --end-index 10
```

### Part 2: Reference Matching

```powershell
python part2_matching.py
```

**Optional Arguments:**
```powershell
# Use different method
python part2_matching.py --method tfidf

# Skip retraining
python part2_matching.py --skip-training

# Process specific papers
python part2_matching.py --papers 202510-00891 202510-00989
```



---

## Output Structure

After successful execution, the output directory will contain processed papers with the following structure:

```
data/lab2_output/
└── <yymm-id>/
    ├── hierarchy.json     # Hierarchical document structure (all versions)
    ├── refs.bib          # Unified BibTeX entries (deduplicated)
    ├── metadata.json     # Paper metadata (copied from Lab 1)
    ├── references.json   # Semantic Scholar references (copied from Lab 1)
    └── pred.json        # ML predictions (only for train/val/test papers)
```

**Key Files:**
- `hierarchy.json` - Document structure across all versions
- `refs.bib` - Unified BibTeX entries (deduplicated)
- `pred.json` - ML predictions (train/val/test papers only)
- `models/matcher_model.pkl` - Trained model
- `plots/` - Visualization outputs

---

## Troubleshooting

**Common Issues:**

1. **ModuleNotFoundError:** Activate virtual environment and run `pip install -r src/requirements.txt`
2. **Path Not Found:** Verify `LAB1_DATA_DIR` in `src/config.py` points to your Lab 1 data
3. **No Papers Processed:** Check Lab 1 data structure (`<paper_id>/tex/<paper_id>v1/`)
4. **Memory Issues:** Process papers in batches using `--start-index` and `--end-index`
5. **Encoding Errors:** Ensure `.tex` and `.bib` files are UTF-8 encoded

Check log output for detailed error messages.

---