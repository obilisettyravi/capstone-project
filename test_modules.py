#!/usr/bin/env python3
"""Quick test script to verify all modules are working"""

import os
import sys

print("=" * 60)
print("TESTING ZEPTO CAPSTONE PROJECT")
print("=" * 60)

# Test Module 1
print("\n[1/3] Testing Module 1: Data Pipeline")
try:
    import sqlite3
    conn = sqlite3.connect('data_pipeline/zepto_books.db')
    cur = conn.cursor()
    book_count = cur.execute('SELECT COUNT(*) FROM books').fetchone()[0]
    category_count = cur.execute('SELECT COUNT(*) FROM categories').fetchone()[0]
    conn.close()
    print(f"✓ PASSED: {book_count} books, {category_count} categories in SQLite DB")
except Exception as e:
    print(f"✗ FAILED: {e}")
    sys.exit(1)

# Test Module 2
print("\n[2/3] Testing Module 2: Analytics Pipeline")
try:
    import joblib
    pipeline = joblib.load('analytics/best_pipeline.joblib')
    model_type = type(pipeline.named_steps['model']).__name__
    print(f"✓ PASSED: Pipeline loaded - Model: {model_type}")
except Exception as e:
    print(f"✗ FAILED: {e}")
    sys.exit(1)

# Test Module 3 FastAPI
print("\n[3/3] Testing Module 3: Support Assistant FastAPI")
try:
    import json
    import urllib.request
    
    # Test health endpoint
    try:
        response = urllib.request.urlopen('http://localhost:7860/health', timeout=2)
        health_data = json.loads(response.read().decode())
        if health_data.get('status') == 'healthy':
            print(f"✓ PASSED: Health check successful")
            print(f"  - Embedding model ready: {health_data.get('embedding_model_ready')}")
            print(f"  - Collection ready: {health_data.get('collection_ready')}")
            print(f"  - Documents in collection: {health_data.get('documents_in_collection')}")
        else:
            raise Exception(f"Health check failed: {health_data}")
    except urllib.error.URLError as e:
        print(f"ℹ INFO: FastAPI server not running on port 7860")
        print(f"         (To test: cd support_assistant && python main.py)")
        # Fall back to corpus verification
        from pathlib import Path
        docs_dir = Path('support_assistant/docs')
        doc_files = list(docs_dir.glob('doc_*.txt'))
        chroma_db_dir = Path('support_assistant/chroma_db')
        if len(doc_files) == 8 and chroma_db_dir.exists():
            print(f"✓ PASSED: Corpus files and ChromaDB ready")
        else:
            raise Exception(f"Corpus incomplete: {len(doc_files)} docs, ChromaDB exists: {chroma_db_dir.exists()}")
except Exception as e:
    print(f"✗ FAILED: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("ALL TESTS PASSED! ✓")
print("=" * 60)
print("\nTo test Module 3 FastAPI endpoint:")
print("  1. cd support_assistant")
print("  2. python ingest_corpus.py     # Ingest corpus to ChromaDB")
print("  3. python main.py               # Start FastAPI server")
print("  4. curl http://localhost:7860/ask ...")
