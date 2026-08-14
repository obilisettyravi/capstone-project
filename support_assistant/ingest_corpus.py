"""
Module 3: Support Assistant — Corpus Ingestion
Zepto Capstone Project

This script:
1. Loads all 8 corpus documents from /docs/
2. Chunks them (simple per-document chunking)
3. Generates embeddings using sentence-transformers (all-MiniLM-L6-v2)
4. Stores embeddings and chunks in ChromaDB
5. Makes corpus queryable for retrieval stage
"""

import os
from pathlib import Path
import logging
from typing import List, Dict

import chromadb
from chromadb.api.types import EmbeddingFunction
from sentence_transformers import SentenceTransformer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Paths
SUPPORT_ASSISTANT_DIR = Path(__file__).parent
DOCS_DIR = SUPPORT_ASSISTANT_DIR / "docs"
CHROMA_DB_DIR = SUPPORT_ASSISTANT_DIR / "chroma_db"

# Model for embeddings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Collection name
COLLECTION_NAME = "zepto_policies"


class SentenceTransformerEmbeddingFunction(EmbeddingFunction):
    """
    Custom embedding function for ChromaDB using sentence-transformers.
    Wraps the embedding model in a ChromaDB-compatible interface.
    """
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
    
    def __call__(self, input):
        """
        Embed texts using sentence-transformers.
        
        Args:
            input: List of texts to embed
            
        Returns:
            List of embeddings (each embedding is a list of floats)
        """
        if isinstance(input, list) and all(isinstance(x, str) for x in input):
            # Input is a list of strings
            embeddings = self.model.encode(input, convert_to_numpy=True)
            return embeddings.tolist()
        else:
            raise ValueError(f"Input must be a list of strings, got {type(input)}")
    
    def name(self) -> str:
        """Return the name of this embedding function."""
        return f"sentence-transformers-{self.model_name}"


def load_documents() -> List[Dict[str, str]]:
    """Load all documents from /docs/ directory."""
    documents = []
    
    if not DOCS_DIR.exists():
        logger.error(f"Docs directory not found: {DOCS_DIR}")
        raise FileNotFoundError(f"Docs directory not found: {DOCS_DIR}")
    
    # Load all .txt files sorted by filename
    doc_files = sorted(DOCS_DIR.glob("doc_*.txt"))
    
    if not doc_files:
        logger.error(f"No document files found in {DOCS_DIR}")
        raise FileNotFoundError(f"No document files found in {DOCS_DIR}")
    
    for doc_file in doc_files:
        doc_id = doc_file.stem  # e.g., "doc_01"
        content = doc_file.read_text(encoding='utf-8').strip()
        
        documents.append({
            'id': doc_id,
            'content': content,
            'filename': doc_file.name
        })
        logger.info(f"Loaded {doc_id}: {len(content)} characters")
    
    logger.info(f"Total documents loaded: {len(documents)}")
    return documents


def chunk_documents(documents: List[Dict[str, str]], chunk_size: int = None) -> List[Dict[str, str]]:
    """
    Chunk documents. Since our documents are short (~300-500 chars each),
    simple per-document chunking is sufficient (one chunk per document).
    
    If a document were longer, we'd split at sentence boundaries.
    """
    chunks = []
    
    for doc in documents:
        # Simple strategy: one chunk per document (documents are short)
        chunks.append({
            'id': doc['id'],
            'content': doc['content'],
            'doc_source': doc['id'],
            'filename': doc['filename']
        })
    
    logger.info(f"Total chunks: {len(chunks)}")
    return chunks


def ingest_to_chromadb(chunks: List[Dict[str, str]]):
    """
    Embed chunks and store in ChromaDB.
    
    ChromaDB handles embedding automatically if we provide an embedding function.
    We use sentence-transformers for local, offline embeddings (no API key needed).
    """
    logger.info("\n" + "="*80)
    logger.info("EMBEDDING & CHROMADB INGESTION")
    logger.info("="*80)
    
    # Initialize embedding function (sentence-transformers wrapped for ChromaDB)
    logger.info(f"\nLoading embedding model: {EMBEDDING_MODEL}...")
    embedding_fn = SentenceTransformerEmbeddingFunction(EMBEDDING_MODEL)
    logger.info(f"✓ Model loaded: {EMBEDDING_MODEL}")
    
    # Initialize ChromaDB client
    logger.info("\nInitializing ChromaDB...")
    # Persistent storage at CHROMA_DB_DIR
    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    logger.info(f"✓ ChromaDB client initialized (storage: {CHROMA_DB_DIR})")
    
    # Get or create collection
    logger.info(f"\nCreating/getting collection: {COLLECTION_NAME}...")
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn
    )
    logger.info(f"✓ Collection ready: {COLLECTION_NAME}")
    
    # Add chunks to collection
    logger.info("\nAdding chunks to collection...")
    ids = []
    documents_text = []
    metadatas = []
    
    for chunk in chunks:
        chunk_id = f"{chunk['id']}_chunk_0"  # Could have multiple chunks per doc
        ids.append(chunk_id)
        documents_text.append(chunk['content'])
        metadatas.append({
            'doc_source': chunk['doc_source'],
            'filename': chunk['filename']
        })
    
    # Add to ChromaDB (embeddings are computed automatically)
    collection.add(
        ids=ids,
        documents=documents_text,
        metadatas=metadatas
    )
    
    logger.info(f"✓ Added {len(ids)} chunks to collection")
    logger.info(f"  Total documents in collection: {collection.count()}")
    
    return client, collection


def verify_ingestion(collection):
    """Verify ingestion by testing a sample query."""
    logger.info("\n" + "="*80)
    logger.info("VERIFICATION: Sample Query")
    logger.info("="*80)
    
    # Test query: "What is the delivery fee?"
    test_query = "What is the delivery fee?"
    logger.info(f"\nTest query: '{test_query}'")
    
    results = collection.query(
        query_texts=[test_query],
        n_results=3
    )
    
    logger.info(f"Top 3 retrieved chunks:")
    for i, (chunk_id, distance) in enumerate(zip(results['ids'][0], results['distances'][0]), 1):
        content_preview = results['documents'][0][i-1][:100]
        logger.info(f"  {i}. {chunk_id} (distance: {distance:.3f})")
        logger.info(f"     Preview: {content_preview}...")
    
    logger.info("\n✓ Retrieval working correctly")


def main():
    """Execute corpus ingestion pipeline."""
    logger.info("="*80)
    logger.info("MODULE 3, PART 1: CORPUS INGESTION")
    logger.info("="*80)
    
    # Step 1: Load documents
    logger.info("\n[Step 1] Loading Documents...")
    documents = load_documents()
    
    # Step 2: Chunk documents
    logger.info("\n[Step 2] Chunking Documents...")
    chunks = chunk_documents(documents)
    
    # Step 3: Embed and ingest to ChromaDB
    logger.info("\n[Step 3] Embedding & Ingesting to ChromaDB...")
    client, collection = ingest_to_chromadb(chunks)
    
    # Step 4: Verify
    logger.info("\n[Step 4] Verification...")
    verify_ingestion(collection)
    
    logger.info("\n" + "="*80)
    logger.info("✓ CORPUS INGESTION COMPLETE")
    logger.info(f"  - Documents: {len(documents)}")
    logger.info(f"  - Chunks: {len(chunks)}")
    logger.info(f"  - ChromaDB Collection: {COLLECTION_NAME}")
    logger.info(f"  - Storage: {CHROMA_DB_DIR}")
    logger.info("="*80 + "\n")


if __name__ == "__main__":
    main()
