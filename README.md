# Zepto Data & AI Platform — Capstone Project

A complete end-to-end AI/ML platform demonstrating full-stack data engineering, analytics, and GenAI capabilities. This project comprises three interconnected modules: a data-engineering pipeline, an analytics platform with predictive modeling, and a document-grounded GenAI support assistant.

## Project Structure

```
├── data_pipeline/          # Module 1: Scrape → Clean → Store → Query
├── analytics/              # Module 2: EDA → Profile → Model → Evaluate
├── support_assistant/      # Module 3: RAG Pipeline with LangGraph & FastAPI
├── requirements.txt        # Consolidated dependencies for all modules
└── README.md              # This file
```

## Setup Instructions

### Prerequisites
- Python 3.9+
- Git
- pip

### Installation

1. **Clone the repository** (or initialize in your existing directory):
```bash
cd d:\AI_ML_IIT_Patna\CapStone_Project
git clone <your-repo-url> .  # if cloning, or use existing init
```

2. **Create a virtual environment**:
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On macOS/Linux
```

3. **Install all dependencies**:
```bash
pip install -r requirements.txt
```

4. **Download required datasets** (for Module 2, first-time only):
```bash
# Titanic dataset will auto-download on first run of Module 2
# This requires internet access only once; it's then cached locally
```

## Module Overview

### Module 1: Data Pipeline (25 marks) — `/data_pipeline`

**Objective**: Implement a production-grade ETL pipeline: scrape → clean → convert → store → query.

**Key Tasks**:
- Scrape product data from [books.toscrape.com](http://books.toscrape.com/) (≥60 books, ≥3 categories)
- Clean and type-cast fields (`price_gbp`, `rating`, `in_stock`, `category`)
- Convert GBP to INR using fixed rate: **1 GBP = 105.50 INR** (fixed project-defined constant)
- Design normalized SQLite schema (≥2 tables with PK/FK relationship)
- Execute ≥5 SQL queries covering `SELECT`, `WHERE`, `ORDER BY`, `LIMIT`, `DISTINCT`, `IN`/`BETWEEN`, and `JOIN`
- Reproduce one `JOIN` result using pandas `pd.merge()` to verify equivalence

**Design Decisions**:
- **Currency Conversion Rate**: Fixed to 1 GBP = 105.50 INR per project spec (not live market rate)
- **Missing Data Handling**: Rows with unparseable fields are dropped; rare cases logged
- **Database Schema**: `categories(category_id, category_name)` + `books(book_id, title, price_gbp, price_inr, rating, in_stock, category_id)` with FK constraint
- **Chunking Strategy**: Per-document chunks; simple and sufficient for 8 short policy documents

**How to Run**:
```bash
cd data_pipeline
python scrape_clean_load.py  # or jupyter notebook data_pipeline.ipynb
# Generates: zepto_books.db (SQLite database)
```

**Deliverables**:
- `scrape_clean_load.py` (or `.ipynb`): End-to-end scraping, cleaning, SQL queries
- `zepto_books.db`: SQLite database with normalized schema
- Query output: 5+ SQL queries with results
- `README.md` (this module level): Install/run steps and design decisions

---

### Module 2: Analytics Pipeline (50 marks) — `/analytics`

**Objective**: Complete predictive analytics workflow: load → profile → clean → visualize → model → evaluate.

**Key Tasks**:
- **Load & Profile**: Titanic dataset via `sns.load_dataset('titanic')`, save as `titanic.csv` (offline fallback)
- **Missing Value Strategy**: <5% missing → drop rows; 5–30% → impute; >30% → drop column or encode as category
- **Univariate Analysis**: Histograms, box plots for `age` and `fare`; IQR-based outlier detection
- **Bivariate Analysis**: Survival rates by `sex`, `pclass`, and both combined; correlation matrix on 6 specified columns
- **Multivariate Story**: ≥4 charts with written interpretation each
- **Classification**: Train 3 models (Logistic Regression, Decision Tree, Random Forest) with full evaluation suite
- **Imbalance Handling**: Compare baseline vs. `class_weight='balanced'` vs. SMOTE (training fold only)
- **Hyperparameter Tuning**: GridSearchCV for Random Forest; report best params & OOB score
- **Regression Side-Task**: Predict `fare` from other features; report MAE, RMSE, R², Adjusted R²
- **Model Comparison Table**: Classification and regression metrics side by side
- **Pipeline Persistence**: Save complete fitted pipeline (preprocessing + estimator) via `joblib.dump()`

**Design Decisions**:
- **Train/Test Split**: Stratified (90/10) to maintain class balance and prevent data leakage
- **Preprocessing**: ColumnTransformer + Pipeline structure enforces fit-on-train-only discipline
- **Encoding**: One-hot for categorical features; StandardScaler for numerics
- **Stratification Justification**: Target `survived` is imbalanced (~38% positive); stratification ensures both sets reflect this ratio
- **Correlation Matrix**: Restricted to 6 columns; excludes `adult_male` and `alone` (derived flags, not measured features)

**How to Run**:
```bash
cd analytics
python -m jupyter notebook 01_eda.ipynb        # Stage 1: Load, profile, clean, save CSV, EDA
python -m jupyter notebook 02_modeling.ipynb   # Stage 2: Model, evaluate, save pipeline
# Or: python run_analytics.py  (alternative single-script approach)
```

**Deliverables**:
- `01_eda.ipynb` + `02_modeling.ipynb` (or single organized script)
- `titanic.csv`: Offline fallback (committed to repo)
- Chart images: Generated plots as `.png` supporting artifacts
- `best_pipeline.joblib`: Saved fitted pipeline (preprocessing + final estimator)
- `README.md` (this module): EDA findings, model comparison table, final recommendation

---

### Module 3: Support Assistant (25 marks) — `/support_assistant`

**Objective**: Document-grounded GenAI assistant: embed corpus → retrieve → generate structured JSON response.

**Key Components**:

1. **Document Corpus** (8 policy documents in `/support_assistant/docs/`):
   - `doc_01.txt` – Delivery Policy
   - `doc_02.txt` – Returns & Refunds
   - `doc_03.txt` – Membership Tiers
   - `doc_04.txt` – Order Tracking
   - `doc_05.txt` – Order Cancellation Policy
   - `doc_06.txt` – Damaged or Missing Items
   - `doc_07.txt` – Gift Cards
   - `doc_08.txt` – Customer Support Hours

2. **Embedding & Retrieval**:
   - Local embeddings via `sentence-transformers` (`all-MiniLM-L6-v2` model)
   - Vector storage in ChromaDB (no API key, no network)

3. **LangGraph Orchestration**:
   - **3+ Nodes**:
     - `classify_intent`: Routes query to `policy_question` or `general_question`
     - `retrieve_and_answer`: Retrieves top-3 chunks; generates answer grounded in context
     - `direct_answer`: Handles non-policy queries
   - **Conditional Edges**: Intent-based routing (no LLM dependency for routing logic itself)

4. **Structured Output**:
   ```json
   {
     "answer": "string response",
     "sources": ["doc_03", "doc_07"],  // Empty for general questions
     "confidence": 0.95
   }
   ```

5. **FastAPI Endpoint**:
   - `POST /ask` accepts `{"query": "string"}` and returns structured JSON response
   - Runs locally via `uvicorn`

6. **LLM Toggle**:
   - **Default (`MOCK_LLM=1` or unset — Graded Baseline)**: Fully deterministic mock LLM calls, no network, no API key
     - `classify_intent`: Keyword-based heuristic (check for "delivery", "return", "refund", "membership", "tracking", "cancel", "gift card", "support hours")
     - `retrieve_and_answer`: Canned template: `"Based on the retrieved context: {top_chunk_excerpt}"`
     - `direct_answer`: Fixed string: `"I can only answer questions about Zepto policies right now."`
   - **Optional (`MOCK_LLM=0` — Ungraded Extension)**: Real LLM calls via Groq free tier

7. **Containerization**:
   - `Dockerfile` for local build & run (required, graded baseline)
   - Optional: Deploy to Hugging Face Spaces (ungraded stretch)

**Design Decisions**:
- **Chunking**: Simple per-document chunks (documents are short; no need for fine-grained splitting)
- **Retrieval**: Cosine similarity via ChromaDB; top-3 chunks provide context for generation
- **Mock Mode**: Keyword heuristic for classification is deterministic and doesn't require LLM or network
- **Structured Output**: Pydantic ensures valid JSON schema; mock mode populates deterministically
- **Retry Logic**: For optional real-LLM path, retry up to 2x on validation failure before returning error

**How to Run**:

```bash
cd support_assistant

# 1. Build and ingest corpus (one-time setup)
python ingest_corpus.py

# 2. Run FastAPI app locally (with mock LLM — default, graded baseline)
python -m uvicorn main:app --reload --host 0.0.0.0 --port 7860

# 3. Test the endpoint (in another terminal)
curl -X POST http://localhost:7860/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the delivery fee?"}'

# Optional: Enable real LLM calls (Groq free tier)
set MOCK_LLM=0  # Windows
export MOCK_LLM=0  # macOS/Linux
python -m uvicorn main:app --reload --host 0.0.0.0 --port 7860
```

**Docker**:
```bash
cd support_assistant
docker build -t zepto-assistant .
docker run -p 7860:7860 zepto-assistant
# Endpoint available at http://localhost:7860/ask
```

**Deliverables**:
- `/support_assistant/docs/`: 8 corpus files
- `main.py`: FastAPI application
- `ingest_corpus.py`: ChromaDB ingestion script
- `langgraph_pipeline.py`: LangGraph graph definition
- `Dockerfile`: Containerization (required baseline)
- `README.md` (this module): Architecture description, example calls with JSON responses

---

## Git Workflow

This project demonstrates professional Git practice with a feature branch:

```bash
# Create feature branch for initial development
git checkout -b feature/initial-setup

# Make commits as you work
git add data_pipeline/scrape_clean_load.py
git commit -m "feat: implement web scraping and data cleaning pipeline"

# ... more commits ...

# Merge back to main when complete
git checkout main
git merge --no-ff feature/initial-setup

# View the merged history
git log --graph --all --oneline
```

The repository history will show:
- Feature branch creation
- Multiple commits on the branch
- Merge commit back to main
- This satisfies the Git workflow requirement (checked once, against whole repo)

---

## Dependencies & Free Tiers

All external services have explicitly free paths:

| Service | Module | Free Tier | Notes |
|---------|--------|-----------|-------|
| books.toscrape.com | Module 1 | Unlimited | No login, no API key |
| Seaborn (Titanic dataset) | Module 2 | Unlimited | Cached locally after first run |
| sentence-transformers | Module 3 | Unlimited | Open-source, local execution |
| ChromaDB | Module 3 | Unlimited | Open-source, local execution |
| Groq API | Module 3 (optional) | Free tier | No credit card, rate-limited |
| Hugging Face Spaces | Module 3 (optional) | Free community CPU | No payment required |

---

## How Modules Connect

While each module is graded independently, they form one cohesive story:

1. **Data Pipeline** teaches raw-data handling: scrape, clean, normalize, persist, query
2. **Analytics Pipeline** demonstrates data-science rigor: from data understanding to deployed predictive models
3. **Support Assistant** wraps GenAI intelligence around organizational knowledge: retrieve, ground, respond

A production analytics team would use the cleaned data from Module 1, apply the modeling techniques from Module 2, and deploy the retrieval-augmented generation pattern from Module 3 across multiple organizational workflows.

---

## Submission Checklist

- [ ] Single public GitHub repository (not separate repos per module)
- [ ] One root `README.md` documenting setup, run steps, and design decisions (this file)
- [ ] `/data_pipeline/` with scraping, cleaning, SQL queries, pandas verification
- [ ] `/analytics/` with EDA, modeling, comparison table, saved pipeline
- [ ] `/support_assistant/` with corpus, LangGraph, FastAPI, Dockerfile
- [ ] Feature branch created, committed to ≥2 times, merged back to main (visible in `git log --graph --all`)
- [ ] All code in `.py` / `.ipynb` files; all written interpretation as Markdown (no external PDFs/images as primary deliverables)
- [ ] Each module has a README documenting its design decisions and results

---

## Quick Start

```bash
# 1. Setup
cd d:\AI_ML_IIT_Patna\CapStone_Project
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 2. Data Pipeline
cd data_pipeline
python scrape_clean_load.py
# Check zepto_books.db and query outputs

# 3. Analytics Pipeline
cd ../analytics
jupyter notebook 01_eda.ipynb
jupyter notebook 02_modeling.ipynb
# Review plots and best_pipeline.joblib

# 4. Support Assistant
cd ../support_assistant
python ingest_corpus.py
python -m uvicorn main:app --reload --host 0.0.0.0 --port 7860
# Test with curl or HTTP client
```

---

## Author Notes

- All code and analysis are original work
- Standard library and framework documentation have been referenced
- The project follows professional ML practice: train/test separation, preprocessing discipline, hyperparameter tuning, evaluation rigor
- Every claims in the analysis is grounded in computed metrics and visualized data

---

**Deadline**: Submit the repository link by the date communicated on the LMS.
