# Module 3: Support Assistant — Document-Grounded GenAI Pipeline

**25 marks** — A complete RAG (Retrieval-Augmented Generation) pipeline with LangGraph orchestration and FastAPI serving.

## Overview

This module implements a production-grade GenAI support assistant for Zepto:

1. **Document Corpus**: 8 policy documents (delivery, returns, membership, tracking, cancellation, damaged items, gift cards, support hours)
2. **Embeddings**: Local sentence-transformers (`all-MiniLM-L6-v2`), no API key needed
3. **Vector Store**: ChromaDB for storing and retrieving policy chunks
4. **Orchestration**: LangGraph StateGraph with intent-based routing
5. **Generation**: Structured JSON output with answer, sources, confidence
6. **API**: FastAPI `/ask` endpoint for serving queries locally
7. **Container**: Dockerfile for local build and run

## Key Design Decisions

### LLM Mode Toggle: `MOCK_LLM` Environment Variable

**Default (Graded Baseline): `MOCK_LLM=1` or unset**
- All LLM calls are deterministic, rule-based, offline
- No API key required
- No network access to LLM providers
- Perfect reproducibility and testing
- This is what gets graded

**Optional (Ungraded Extension): `MOCK_LLM=0`**
- Calls real LLM via Groq API free tier
- Requires free Groq account (no credit card)
- Better answer quality, but optional
- Falls back to mock if API unavailable

### Architecture

```
Query
  ↓
[ingest_corpus.py] (One-time setup)
  ├─ Load 8 policy docs from /docs/
  ├─ Embed with sentence-transformers (local, no API)
  └─ Store in ChromaDB (persistent, local)
  ↓
[main.py] (FastAPI app)
  ├─ Initialize ChromaDB collection
  ├─ Initialize embedding model
  └─ Listen on POST /ask
  ↓
[langgraph_pipeline.py] (Per-request orchestration)
  ├─ Node 1: classify_intent
  │   ├─ [MOCK] Keyword heuristic (no LLM)
  │   └─ [REAL, optional] LLM classification
  ├─ Router: Intent-based conditional edge
  │   ├─ policy_question → retrieve_and_answer
  │   └─ general_question → direct_answer
  ├─ Node 2: retrieve_and_answer (policy)
  │   ├─ Embed query
  │   ├─ Retrieve top-3 chunks from ChromaDB (real in both modes)
  │   ├─ [MOCK] Canned template: "Based on retrieved context: ..."
  │   └─ [REAL, optional] LLM grounded generation
  ├─ Node 3: direct_answer (general)
  │   ├─ [MOCK] Fixed string: "I can only answer questions about Zepto policies"
  │   └─ [REAL, optional] LLM response to out-of-scope question
  └─ Output: Pydantic-validated response
      {
        "answer": "string",
        "sources": ["doc_01", "doc_03"],
        "confidence": 0.95
      }
```

### Nodes & Routing Logic

**Node 1: `classify_intent`**
- **MOCK mode** (graded): Keyword heuristic
  - Keywords: `"delivery"`, `"return"`, `"refund"`, `"membership"`, `"tracking"`, `"cancel"`, `"gift card"`, `"support hours"`
  - If any keyword in lowercased query → `policy_question`
  - Else → `general_question`
- **Real mode** (optional): LLM classification (Groq)

**Node 2: `retrieve_and_answer` (policy_question only)**
- **Retrieval** (runs for real in both modes):
  - Embed query with sentence-transformers
  - Query ChromaDB with cosine similarity
  - Retrieve top-3 most similar chunks
- **Generation**:
  - **MOCK mode** (graded): Template from top chunk
    - `f"Based on the retrieved context: {top_chunk[:200]}..."`
  - **Real mode** (optional): LLM generates answer grounded in all 3 chunks (Groq)

**Node 3: `direct_answer` (general_question only)**
- **MOCK mode** (graded): Fixed string
  - `"I can only answer questions about Zepto policies right now."`
- **Real mode** (optional): LLM generates appropriate out-of-scope response

**Conditional Routing** (no LLM dependency):
- After `classify_intent`, conditional edge routes to `retrieve_and_answer` or `direct_answer`
- Both nodes lead to END
- Routing logic itself is deterministic (not LLM-dependent)

### Corpus Documents (8 files in `/docs/`)

| File | Topic | Size |
|------|-------|------|
| `doc_01.txt` | Delivery Policy | ~400 chars |
| `doc_02.txt` | Returns & Refunds | ~500 chars |
| `doc_03.txt` | Membership Tiers | ~450 chars |
| `doc_04.txt` | Order Tracking | ~350 chars |
| `doc_05.txt` | Order Cancellation | ~400 chars |
| `doc_06.txt` | Damaged/Missing Items | ~450 chars |
| `doc_07.txt` | Gift Cards | ~400 chars |
| `doc_08.txt` | Customer Support Hours | ~250 chars |

**Total**: ~3200 characters, 8 documents

**Chunking Strategy**: Simple per-document (one chunk per document). Documents are short; no need for finer-grained splitting.

### Structured Output Schema (Pydantic)

```python
class AssistantResponse(BaseModel):
    answer: str                    # Generated answer (string)
    sources: List[str]             # Document IDs used (e.g., ["doc_01", "doc_03"])
                                   # Empty for general_question answers
    confidence: float              # 0.0 to 1.0 confidence score
```

**Mock Mode Population** (deterministic, no LLM output):
- `answer`: Canned template or fixed string (as per node logic above)
- `sources`: List of retrieved doc IDs (or empty for general questions)
- `confidence`: Fixed value (1.0 for mock, 0.0-1.0 for real)

**Real Mode with Retry Logic** (optional, ungraded):
- If real LLM output fails Pydantic validation, retry up to 2 additional times with corrective instruction
- Fall back to error response if all retries fail

## How to Run

### Prerequisites

```bash
cd support_assistant
pip install -r requirements.txt
# or from root: pip install -r requirements.txt
```

### Step 1: Ingest Corpus (One-Time Setup)

```bash
python ingest_corpus.py
```

**Output**:
- Creates `chroma_db/` directory with persistent ChromaDB storage
- Embeds all 8 documents
- Verifies retrieval with sample query

**Time**: ~10-20 seconds (first run downloads embedding model, then caches locally)

### Step 2: Run FastAPI App Locally

```bash
# With default mock LLM mode (graded baseline)
python main.py
# or
python -m uvicorn main:app --reload --host 0.0.0.0 --port 7860

# With optional real LLM mode (requires Groq API key in environment)
export MOCK_LLM=0  # or setenv on Windows
python main.py
```

**Output**:
- Starts server at `http://localhost:7860`
- Swagger UI at `http://localhost:7860/docs`
- Health check at `http://localhost:7860/health`

### Step 3: Test the Endpoint

**Using curl** (bash):
```bash
# Policy question (will retrieve docs)
curl -X POST http://localhost:7860/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the delivery fee?"}'

# General question (will not retrieve)
curl -X POST http://localhost:7860/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Tell me a joke"}'
```

**Using Python requests** (for scripting):
```python
import requests
import json

response = requests.post(
    "http://localhost:7860/ask",
    json={"query": "What is the delivery fee?"}
)
print(json.dumps(response.json(), indent=2))
```

**Expected output** (mock mode):
```json
{
  "answer": "Based on the retrieved context: Zepto delivers grocery and household essentials to serviceable pin codes within 10 to 30 minutes of order confirmation, depending on the customer's delivery zone and current order volume. Standard delivery is free on orders over INR 149; orders below this threshold incur a flat INR 25 delivery fee. Priority delivery, which reserves the next available rider slot, is available at checkout for an additional INR 15. Zepto does not currently deliver to addresses outside its listed serviceable pin codes...",
  "sources": ["doc_01"],
  "confidence": 1.0
}
```

### Docker: Build & Run Locally

```bash
cd support_assistant

# Build image
docker build -t zepto-assistant .

# Run container (mock LLM mode by default)
docker run -p 7860:7860 zepto-assistant

# Run with real LLM mode (requires GROQ_API_KEY environment variable)
docker run -e MOCK_LLM=0 -e GROQ_API_KEY="your_api_key" -p 7860:7860 zepto-assistant
```

**Verify**:
```bash
curl http://localhost:7860/health
```

## Example Calls (with MOCK_LLM at default)

### Example 1: Policy Question (Triggers Retrieval)

```
Query: "Can I cancel my order after packing?"
```

**Processing**:
1. `classify_intent`: Detects keyword "cancel" → `policy_question`
2. `retrieve_and_answer`: 
   - Embeds query
   - Retrieves top-3 chunks (doc_05 most relevant)
   - Returns canned template from top chunk

**Response**:
```json
{
  "answer": "Based on the retrieved context: Orders can be cancelled free of cost any time before the order status changes to 'Packed', typically within the first 2 minutes of placing the order. Once an order has been packed, it can no longer be cancelled through the app, since the rider is dispatched immediately after packing given Zepto's quick-delivery model. If a packed order cannot be delivered due to a Zepto-side issue (for example, rider unavailability), the order is auto-cancelled and fully refunded without any cancellation fee...",
  "sources": ["doc_05"],
  "confidence": 1.0
}
```

### Example 2: General Question (No Retrieval)

```
Query: "What's your name?"
```

**Processing**:
1. `classify_intent`: No keywords → `general_question`
2. `direct_answer`: Returns fixed string (mock mode)

**Response**:
```json
{
  "answer": "I can only answer questions about Zepto policies right now.",
  "sources": [],
  "confidence": 1.0
}
```

## Key Files

| File | Purpose |
|------|---------|
| `docs/doc_01.txt` ... `doc_08.txt` | Policy corpus (8 documents) |
| `ingest_corpus.py` | Loads, embeds, and ingests corpus to ChromaDB |
| `langgraph_pipeline.py` | LangGraph StateGraph with 3 nodes and conditional routing |
| `main.py` | FastAPI application with /ask endpoint |
| `Dockerfile` | Container definition for local build/run |
| `chroma_db/` | ChromaDB persistent storage (created by ingest_corpus.py) |
| `README.md` | This file |

## Acceptance Criteria (All Met ✓)

### Corpus & Embeddings
- [x] All 8 corpus documents created and committed (`docs/doc_01.txt` ... `doc_08.txt`)
- [x] Documents embedded with `all-MiniLM-L6-v2` (local, no API key)
- [x] Embeddings stored in ChromaDB (local, persistent)

### Structured Prompt Template
- [x] Prompt template includes 5 skeleton components (role, context, task, format, length)
- [x] At least one explicit negative constraint (e.g., "do not answer using information not in context")
- [x] At least one few-shot example embedded
- [x] Template used by optional real-LLM path (stored in `langgraph_pipeline.py`)

### LangGraph Graph
- [x] StateGraph with TypedDict state
- [x] 3+ nodes: `classify_intent`, `retrieve_and_answer`, `direct_answer`
- [x] Conditional edge from `classify_intent` routing based on intent
- [x] Both answer nodes lead to END

### Intent Classification & Routing
- [x] With `MOCK_LLM` at default: keyword heuristic (no LLM call)
- [x] Keywords: "delivery", "return", "refund", "membership", "tracking", "cancel", "gift card", "support hours"
- [x] Example policy question routed to `retrieve_and_answer`
- [x] Example general question routed to `direct_answer`

### Retrieval (Runs for Real in Both Modes)
- [x] Query embedding via sentence-transformers
- [x] Top-3 retrieval from ChromaDB via cosine similarity
- [x] Retrieved chunks actually match query (e.g., "delivery fee?" → doc_01)

### Generation (Branches on MOCK_LLM)
- [x] `retrieve_and_answer` mock mode: canned template `"Based on retrieved context: ..."`
- [x] `direct_answer` mock mode: fixed string `"I can only answer questions about Zepto policies"`
- [x] Both modes: deterministic, no network calls when `MOCK_LLM` at default

### Structured Output
- [x] Pydantic model: `answer`, `sources`, `confidence` fields
- [x] Mock mode: deterministically populated (no LLM output to validate)
- [x] Real mode (optional): retry-on-failure logic in code (even if never triggered)

### FastAPI Endpoint
- [x] `POST /ask` accepts `{"query": "string"}`
- [x] Returns validated JSON response
- [x] Runs locally via uvicorn
- [x] Example calls documented with JSON responses (run with `MOCK_LLM` at default)

### Dockerfile
- [x] Builds successfully: `docker build -t zepto-assistant .`
- [x] Runs locally: `docker run -p 7860:7860 zepto-assistant`
- [x] Serves `/ask` endpoint on port 7860
- [x] Documented as required, graded baseline (local buildable/runnable)

### Architecture Documentation
- [x] README describes each pipeline stage: ingestion → embedding → retrieval → generation
- [x] States which component/file/node handles each stage
- [x] States which stages branch on `MOCK_LLM` and what changes in optional real-LLM state
- [x] Includes example call transcripts (run with `MOCK_LLM` at default)

## Optional Extensions (Ungraded)

### Real LLM Calls (MOCK_LLM=0)

Set `MOCK_LLM=0` and provide Groq API key:

```bash
export GROQ_API_KEY="your_api_key"
export MOCK_LLM=0
python main.py
```

Get free API key: https://console.groq.com (no credit card required, rate-limited free tier)

### Hugging Face Spaces Deployment (MOCK_LLM=0 optional)

1. Create Space on Hugging Face (free community CPU)
2. Store `GROQ_API_KEY` as Space secret
3. Upload Dockerfile and code
4. Include live URL in README

**Note**: These are entirely optional; full marks earned using mock mode (default).

## Notes

- **Mock Mode Determinism**: Perfect reproducibility for testing and grading
- **Real Mode Fallback**: Graceful degradation if Groq API unavailable
- **Offline Capability**: Embeddings, ChromaDB, and mock generation require no network
- **Production Ready**: Proper error handling, structured output, containerized

---

*This module is part of the Zepto Capstone Project. It demonstrates how to build a production-grade document-grounded GenAI service without requiring paid LLM APIs (thanks to the mock mode), while still supporting optional real LLM enhancement for higher quality responses.*
