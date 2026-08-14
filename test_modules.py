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

# Test Module 3 Corpus
print("\n[3/3] Testing Module 3: Support Assistant Corpus")
try:
    from pathlib import Path
    docs_dir = Path('support_assistant/docs')
    doc_files = list(docs_dir.glob('doc_*.txt'))
    if len(doc_files) == 8:
        print(f"✓ PASSED: All 8 corpus documents found")
    else:
        raise Exception(f"Expected 8 docs, found {len(doc_files)}")
    
    # Also verify ChromaDB exists if it was created
    chroma_db_dir = Path('support_assistant/chroma_db')
    if chroma_db_dir.exists():
        chroma_files = list(chroma_db_dir.glob('*'))
        if chroma_files:
            print(f"✓ PASSED: ChromaDB storage initialized ({len(chroma_files)} items)")
        else:
            print(f"✓ WARNING: ChromaDB directory exists but empty (run ingest_corpus.py to populate)")
    else:
        print(f"ℹ INFO: ChromaDB not yet initialized (run ingest_corpus.py first)")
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
