"""
Module 3: Support Assistant — FastAPI Application
Zepto Capstone Project

FastAPI application with:
- /ask endpoint accepting query JSON
- Structured Pydantic response schema
- Integration with LangGraph pipeline
- Runs locally via uvicorn
"""

import os
import logging
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import chromadb
from sentence_transformers import SentenceTransformer

from langgraph_pipeline import run_pipeline, MOCK_LLM

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# PYDANTIC MODELS (Structured Output Schema)
# ============================================================================

class QueryRequest(BaseModel):
    """Input request schema."""
    query: str = Field(..., description="User query about Zepto policies")


class AssistantResponse(BaseModel):
    """Output response schema."""
    answer: str = Field(..., description="Generated answer to the query")
    sources: List[str] = Field(default_factory=list, 
                               description="Document IDs used as sources (empty for general questions)")
    confidence: float = Field(..., description="Confidence score 0-1")


# ============================================================================
# INITIALIZATION
# ============================================================================

# Paths
SUPPORT_ASSISTANT_DIR = Path(__file__).parent
CHROMA_DB_DIR = SUPPORT_ASSISTANT_DIR / "chroma_db"
COLLECTION_NAME = "zepto_policies"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Global state (initialized on app startup)
collection = None
embedding_model = None

# FastAPI app
app = FastAPI(
    title="Zepto Support Assistant",
    description="Document-grounded GenAI assistant for Zepto policies",
    version="1.0.0"
)


@app.on_event("startup")
async def startup_event():
    """Initialize ChromaDB and embedding model on startup."""
    global collection, embedding_model
    
    logger.info("="*80)
    logger.info("ZEPTO SUPPORT ASSISTANT - FASTAPI STARTUP")
    logger.info("="*80)
    
    logger.info(f"\nMock LLM Mode: {MOCK_LLM}")
    logger.info(f"Environment: MOCK_LLM = {os.getenv('MOCK_LLM', 'unset')}")
    
    try:
        # Load embedding model
        logger.info(f"\nLoading embedding model: {EMBEDDING_MODEL_NAME}...")
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logger.info(f"✓ Embedding model loaded")
        
        # Initialize ChromaDB
        logger.info(f"\nInitializing ChromaDB...")
        if not CHROMA_DB_DIR.exists():
            logger.warning(f"ChromaDB directory not found: {CHROMA_DB_DIR}")
            logger.info(f"Run ingest_corpus.py to create corpus and embeddings first.")
            raise FileNotFoundError(
                f"ChromaDB not initialized. Run: python ingest_corpus.py"
            )
        
        client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
        
        # Get collection
        collection = client.get_collection(name=COLLECTION_NAME)
        logger.info(f"✓ Collection loaded: {COLLECTION_NAME}")
        logger.info(f"  Documents in collection: {collection.count()}")
        
        logger.info("\n" + "="*80)
        logger.info("✓ STARTUP COMPLETE - Ready for requests")
        logger.info("="*80 + "\n")
    
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise


# ============================================================================
# ENDPOINTS
# ============================================================================

@app.post("/ask", response_model=AssistantResponse)
async def ask_assistant(request: QueryRequest) -> AssistantResponse:
    """
    Main endpoint: Answer a query about Zepto policies.
    
    Input: {"query": "What is the delivery fee?"}
    Output: {"answer": "...", "sources": ["doc_01"], "confidence": 0.95}
    """
    try:
        if not collection or not embedding_model:
            raise HTTPException(
                status_code=500,
                detail="System not initialized. Check startup logs."
            )
        
        query = request.query.strip()
        
        if not query:
            raise HTTPException(
                status_code=400,
                detail="Query cannot be empty"
            )
        
        logger.info(f"\nReceived query: {query}")
        
        # Run LangGraph pipeline
        result = run_pipeline(query, collection, embedding_model)
        
        # Validate and return response
        response = AssistantResponse(
            answer=result['answer'],
            sources=result['sources'],
            confidence=result['confidence']
        )
        
        logger.info(f"Returning response: confidence={response.confidence}")
        return response
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing query: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    status = {
        "status": "healthy" if collection and embedding_model else "degraded",
        "mock_llm_mode": MOCK_LLM,
        "collection_ready": collection is not None,
        "embedding_model_ready": embedding_model is not None
    }
    
    if collection:
        status["documents_in_collection"] = collection.count()
    
    return status


@app.get("/")
async def root():
    """Root endpoint with information."""
    return {
        "service": "Zepto Support Assistant",
        "description": "Document-grounded GenAI assistant for Zepto policies",
        "endpoints": {
            "POST /ask": "Answer a query about Zepto policies",
            "GET /health": "Health check",
            "GET /docs": "API documentation (Swagger UI)"
        },
        "mock_llm_mode": MOCK_LLM,
        "example_query": {
            "query": "What is the delivery fee?"
        }
    }


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code
        }
    )


# ============================================================================
# FOR LOCAL TESTING
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting Zepto Support Assistant...")
    logger.info(f"Mock LLM Mode (MOCK_LLM={os.getenv('MOCK_LLM', 'unset')}): {MOCK_LLM}")
    logger.info("Serving at http://0.0.0.0:7860")
    logger.info("Swagger UI: http://0.0.0.0:7860/docs")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=7860,
        log_level="info"
    )
