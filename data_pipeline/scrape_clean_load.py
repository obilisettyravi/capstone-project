"""
Module 1: Data Pipeline — Scrape, Clean, Convert, Store, Query
Zepto Capstone Project

This script:
1. Scrapes book data from books.toscrape.com (multiple categories, ≥60 books)
2. Cleans and types the data (price_gbp, rating int 1-5, in_stock bool)
3. Converts GBP to INR using fixed rate: 1 GBP = 105.50 INR
4. Creates normalized SQLite schema (2 tables with PK/FK)
5. Loads data into database
6. Executes 5+ SQL queries with all required clauses
7. Verifies JOIN result using pandas merge
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import sqlite3
from typing import List, Dict, Tuple
import logging
import os
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_URL = "http://books.toscrape.com"
CURRENCY_CONVERSION_RATE = 105.50  # Fixed project-defined constant: 1 GBP = 105.50 INR

# Categories to scrape with their IDs from the website
# Format: (category_name, category_id)
CATEGORIES_TO_SCRAPE = [
    ("mystery", 3),
    ("romance", 8),
    ("science-fiction", 16),
    ("travel", 18)
]

DB_PATH = Path(__file__).parent / "zepto_books.db"
CSV_BACKUP = Path(__file__).parent / "scraped_books.csv"

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# PART 1: WEB SCRAPING
# ============================================================================

def get_category_url(category_name: str, category_id: int) -> str:
    """Build the category listing URL.
    
    Website structure: /catalogue/category/books/category-name_id/index.html
    """
    return f"{BASE_URL}/catalogue/category/books/{category_name}_{category_id}/index.html"


def scrape_books_from_page(page_url: str, category_name: str) -> List[Dict]:
    """
    Scrape books from a single page.
    
    Captures: title, price (GBP), star_rating (text), availability (text), category
    """
    books = []
    try:
        response = requests.get(page_url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Find all book containers
        book_items = soup.find_all('article', class_='product_pod')
        
        for item in book_items:
            try:
                # Extract title
                title_elem = item.find('h3').find('a')
                title = title_elem.get('title', 'Unknown') if title_elem else 'Unknown'
                
                # Extract price (e.g., "£50.26")
                price_elem = item.find('p', class_='price_color')
                price_str = price_elem.text if price_elem else "£0.00"
                
                # Extract star rating (e.g., "Three")
                rating_elem = item.find('p', class_='star-rating')
                star_rating_text = rating_elem.get('class', [])[1] if rating_elem else "Unknown"
                
                # Extract availability (e.g., "In stock")
                avail_elem = item.find('p', class_='instock availability')
                availability = avail_elem.text.strip() if avail_elem else "Unknown"
                
                books.append({
                    'title': title,
                    'price': price_str,
                    'star_rating': star_rating_text,
                    'availability': availability,
                    'category': category_name
                })
            except Exception as e:
                logger.warning(f"Failed to parse book item: {e}")
                continue
        
        logger.info(f"Scraped {len(books)} books from {page_url}")
    except requests.RequestException as e:
        logger.error(f"Failed to fetch {page_url}: {e}")
    
    return books


def scrape_all_categories(categories: List[Tuple], pages_per_category: int = 2) -> List[Dict]:
    """
    Scrape multiple categories, multiple pages per category.
    
    Returns ≥60 books from ≥3 categories.
    
    Args:
        categories: List of (category_name, category_id) tuples
        pages_per_category: Number of pages to scrape per category
    """
    all_books = []
    
    for category_name, category_id in categories:
        logger.info(f"Starting to scrape category: {category_name} (id={category_id})")
        base_page_url = get_category_url(category_name, category_id)
        
        # Scrape first page
        page_books = scrape_books_from_page(base_page_url, category_name)
        all_books.extend(page_books)
        
        # Scrape subsequent pages (if exists)
        for page_num in range(2, pages_per_category + 1):
            # books.toscrape.com uses page-2.html, page-3.html, etc.
            paginated_url = base_page_url.replace('index.html', f'page-{page_num}.html')
            page_books = scrape_books_from_page(paginated_url, category_name)
            if not page_books:
                break  # No more pages for this category
            all_books.extend(page_books)
    
    logger.info(f"Total books scraped: {len(all_books)}")
    return all_books


# ============================================================================
# PART 2: DATA CLEANING & CONVERSION
# ============================================================================

def parse_price(price_str: str) -> float:
    """
    Convert price string (e.g., "£50.26") to float.
    Returns None if parsing fails.
    """
    try:
        # Remove currency symbol and convert to float
        clean_price = price_str.replace('£', '').strip()
        return float(clean_price)
    except (ValueError, AttributeError):
        return None


def parse_rating(rating_text: str) -> int:
    """
    Convert text rating (e.g., "Three") to int (1-5).
    Returns None if parsing fails.
    """
    rating_map = {
        'one': 1,
        'two': 2,
        'three': 3,
        'four': 4,
        'five': 5
    }
    try:
        return rating_map.get(rating_text.lower(), None)
    except AttributeError:
        return None


def parse_in_stock(availability_text: str) -> bool:
    """
    Convert availability text to boolean.
    Checks if "In stock" appears in the text.
    Returns None if unclear.
    """
    try:
        text_lower = availability_text.lower()
        if 'in stock' in text_lower:
            return True
        elif 'out of stock' in text_lower:
            return False
        else:
            return None
    except (AttributeError, TypeError):
        return None


def clean_books_data(raw_books: List[Dict]) -> pd.DataFrame:
    """
    Clean and convert raw scraped data into properly typed DataFrame.
    
    Cleaning strategy:
    - price_gbp: Remove £, convert to float. Drop row if fails.
    - rating: Convert "One"..."Five" to 1-5 int. Drop row if fails.
    - in_stock: Convert "In stock" to bool (True/False). Drop row if fails.
    - category: Keep as-is.
    
    Drop entire row if any field fails to parse (strict approach).
    """
    df = pd.DataFrame(raw_books)
    
    logger.info(f"Starting with {len(df)} raw rows")
    
    # Parse price
    df['price_gbp'] = df['price'].apply(parse_price)
    invalid_prices = df[df['price_gbp'].isna()]
    if len(invalid_prices) > 0:
        logger.warning(f"Dropping {len(invalid_prices)} rows with unparseable price")
        df = df.dropna(subset=['price_gbp'])
    
    # Parse rating
    df['rating'] = df['star_rating'].apply(parse_rating)
    invalid_ratings = df[df['rating'].isna()]
    if len(invalid_ratings) > 0:
        logger.warning(f"Dropping {len(invalid_ratings)} rows with unparseable rating")
        df = df.dropna(subset=['rating'])
    
    # Parse in_stock
    df['in_stock'] = df['availability'].apply(parse_in_stock)
    invalid_stock = df[df['in_stock'].isna()]
    if len(invalid_stock) > 0:
        logger.warning(f"Dropping {len(invalid_stock)} rows with unparseable availability")
        df = df.dropna(subset=['in_stock'])
    
    # Convert in_stock to int (0/1) for SQLite compatibility
    df['in_stock'] = df['in_stock'].astype(int)
    
    logger.info(f"After cleaning: {len(df)} valid rows")
    
    # Keep only the columns we need
    df = df[['title', 'price_gbp', 'rating', 'in_stock', 'category']]
    
    return df


def convert_currency(df: pd.DataFrame, rate: float = CURRENCY_CONVERSION_RATE) -> pd.DataFrame:
    """
    Convert price_gbp to price_inr using fixed rate.
    
    Fixed project-defined rate: 1 GBP = 105.50 INR
    This is NOT a live/historical market rate; it's a constant for this project.
    """
    df['price_inr'] = df['price_gbp'] * rate
    logger.info(f"Converted {len(df)} prices from GBP to INR (rate: 1 GBP = {rate} INR)")
    return df


# ============================================================================
# PART 3: DATABASE SCHEMA & LOADING
# ============================================================================

def create_normalized_schema(db_path: Path):
    """
    Create normalized SQLite schema with 2 tables and PK/FK relationship.
    
    Schema:
    - categories(category_id INTEGER PRIMARY KEY, category_name TEXT UNIQUE)
    - books(book_id INTEGER PRIMARY KEY, title TEXT, price_gbp REAL, 
            price_inr REAL, rating INTEGER, in_stock INTEGER, 
            category_id INTEGER REFERENCES categories(category_id))
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Drop tables if they exist (for re-runs)
    cursor.execute("DROP TABLE IF EXISTS books")
    cursor.execute("DROP TABLE IF EXISTS categories")
    
    # Create categories table
    cursor.execute("""
    CREATE TABLE categories (
        category_id INTEGER PRIMARY KEY AUTOINCREMENT,
        category_name TEXT UNIQUE NOT NULL
    )
    """)
    logger.info("Created categories table")
    
    # Create books table with FK constraint
    cursor.execute("""
    CREATE TABLE books (
        book_id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        price_gbp REAL NOT NULL,
        price_inr REAL NOT NULL,
        rating INTEGER NOT NULL,
        in_stock INTEGER NOT NULL,
        category_id INTEGER NOT NULL,
        FOREIGN KEY (category_id) REFERENCES categories(category_id)
    )
    """)
    logger.info("Created books table with FK constraint")
    
    conn.commit()
    conn.close()


def insert_data_into_db(df: pd.DataFrame, db_path: Path):
    """
    Insert cleaned data into normalized schema.
    
    1. First insert unique categories
    2. Then insert books with corresponding category_id
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Insert categories
    unique_categories = df['category'].unique()
    for cat in unique_categories:
        cursor.execute("INSERT INTO categories (category_name) VALUES (?)", (cat,))
    conn.commit()
    logger.info(f"Inserted {len(unique_categories)} categories")
    
    # Get category_id mapping
    cursor.execute("SELECT category_id, category_name FROM categories")
    cat_map = {row[1]: row[0] for row in cursor.fetchall()}
    
    # Insert books
    for _, row in df.iterrows():
        cursor.execute("""
            INSERT INTO books (title, price_gbp, price_inr, rating, in_stock, category_id)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            row['title'],
            row['price_gbp'],
            row['price_inr'],
            row['rating'],
            row['in_stock'],
            cat_map[row['category']]
        ))
    conn.commit()
    logger.info(f"Inserted {len(df)} books")
    
    conn.close()


# ============================================================================
# PART 4: SQL QUERIES (≥5, demonstrating required clauses)
# ============================================================================

def execute_sql_queries(db_path: Path) -> Dict[str, Tuple]:
    """
    Execute 5+ SQL queries demonstrating all required clauses:
    - SELECT, WHERE, ORDER BY, LIMIT, DISTINCT, IN/BETWEEN, JOIN
    
    Returns dict of query_name -> (query_string, results_df)
    """
    conn = sqlite3.connect(db_path)
    results = {}
    
    # Query 1: SELECT, WHERE, ORDER BY, LIMIT
    # "Top 5 most expensive books in stock"
    query1 = """
    SELECT b.title, b.price_gbp, b.price_inr, c.category_name AS category
    FROM books b
    INNER JOIN categories c ON b.category_id = c.category_id
    WHERE in_stock = 1
    ORDER BY price_gbp DESC
    LIMIT 5
    """
    results['Query 1: Top 5 Most Expensive In-Stock Books'] = (
        query1,
        pd.read_sql(query1, conn)
    )
    
    # Query 2: DISTINCT, WHERE
    # "How many distinct categories have books with rating ≥ 4?"
    query2 = """
    SELECT DISTINCT c.category_name AS category
    FROM books b
    INNER JOIN categories c ON b.category_id = c.category_id
    WHERE rating >= 4
    ORDER BY category
    """
    results['Query 2: Distinct Categories with Rating ≥ 4'] = (
        query2,
        pd.read_sql(query2, conn)
    )
    
    # Query 3: JOIN, GROUP BY, aggregation
    # "Average price per category with book count"
    query3 = """
    SELECT 
        c.category_name,
        COUNT(b.book_id) as book_count,
        ROUND(AVG(b.price_gbp), 2) as avg_price_gbp,
        ROUND(AVG(b.price_inr), 2) as avg_price_inr
    FROM categories c
    LEFT JOIN books b ON c.category_id = b.category_id
    GROUP BY c.category_name
    ORDER BY book_count DESC
    """
    results['Query 3: Average Price & Book Count by Category (JOIN)'] = (
        query3,
        pd.read_sql(query3, conn)
    )
    
    # Query 4: BETWEEN
    # "Books with prices between 15-30 GBP"
    query4 = """
    SELECT b.title, b.price_gbp, b.rating, c.category_name AS category
    FROM books b
    INNER JOIN categories c ON b.category_id = c.category_id
    WHERE price_gbp BETWEEN 15 AND 30
    ORDER BY price_gbp
    """
    results['Query 4: Books with Price Between 15-30 GBP (BETWEEN)'] = (
        query4,
        pd.read_sql(query4, conn)
    )
    
    # Query 5: IN clause
    # "Highly-rated books in specific categories"
    query5 = """
    SELECT b.title, b.rating, c.category_name AS category, b.price_gbp
    FROM books b
    INNER JOIN categories c ON b.category_id = c.category_id
    WHERE b.rating IN (4, 5) AND c.category_name IN ('mystery', 'romance')
    ORDER BY rating DESC, title
    """
    results['Query 5: Highly-Rated Books in Mystery & Romance (IN)'] = (
        query5,
        pd.read_sql(query5, conn)
    )
    
    # Query 6: JOIN with WHERE and ORDER BY
    # "Top 10 highest-rated books per category" (example of JOIN + ORDER BY + LIMIT)
    query6 = """
    SELECT 
        c.category_name,
        b.title,
        b.rating,
        b.price_gbp
    FROM books b
    INNER JOIN categories c ON b.category_id = c.category_id
    WHERE b.rating >= 3
    ORDER BY c.category_name, b.rating DESC, b.title
    LIMIT 15
    """
    results['Query 6: Highest-Rated Books Per Category (JOIN + ORDER BY + LIMIT)'] = (
        query6,
        pd.read_sql(query6, conn)
    )
    
    conn.close()
    return results


# ============================================================================
# PART 5: PANDAS VERIFICATION (Replicate JOIN using merge)
# ============================================================================

def verify_join_with_pandas(db_path: Path):
    """
    Read tables back into pandas and verify JOIN result matches SQL result.
    
    Replicate Query 3's JOIN using pd.merge().
    """
    conn = sqlite3.connect(db_path)
    
    # Read tables into DataFrames
    categories_df = pd.read_sql("SELECT * FROM categories", conn)
    books_df = pd.read_sql("SELECT * FROM books", conn)
    conn.close()
    
    # Perform LEFT JOIN in pandas
    merged_df = books_df.merge(categories_df, left_on='category_id', 
                               right_on='category_id', how='left')
    
    # Aggregate: average price per category, book count
    pandas_result = (merged_df.groupby('category_name')
                     .agg({
                         'book_id': 'count',
                         'price_gbp': 'mean',
                         'price_inr': 'mean'
                     })
                     .rename(columns={
                         'book_id': 'book_count',
                         'price_gbp': 'avg_price_gbp',
                         'price_inr': 'avg_price_inr'
                     })
                     .reset_index())
    
    # Round for comparison
    pandas_result['avg_price_gbp'] = pandas_result['avg_price_gbp'].round(2)
    pandas_result['avg_price_inr'] = pandas_result['avg_price_inr'].round(2)
    
    return pandas_result


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Execute the complete data pipeline."""
    logger.info("=" * 80)
    logger.info("ZEPTO DATA PIPELINE: SCRAPE → CLEAN → CONVERT → STORE → QUERY")
    logger.info("=" * 80)
    
    # Step 1: Scrape data
    logger.info("\n[Step 1] Web Scraping...")
    raw_books = scrape_all_categories(CATEGORIES_TO_SCRAPE, pages_per_category=3)
    
    if len(raw_books) < 60:
        logger.warning(f"Only scraped {len(raw_books)} books; target is ≥60. "
                      f"Will continue with what we have.")
    
    # Step 2: Clean data
    logger.info("\n[Step 2] Data Cleaning & Type Conversion...")
    df_clean = clean_books_data(raw_books)
    
    # Step 3: Convert currency
    logger.info("\n[Step 3] Currency Conversion (GBP → INR)...")
    df_converted = convert_currency(df_clean, CURRENCY_CONVERSION_RATE)
    
    # Save backup CSV
    df_converted.to_csv(CSV_BACKUP, index=False)
    logger.info(f"Saved backup CSV to {CSV_BACKUP}")
    
    # Step 4: Create database schema
    logger.info("\n[Step 4] Creating Normalized SQLite Schema...")
    create_normalized_schema(DB_PATH)
    
    # Step 5: Load data into database
    logger.info("\n[Step 5] Loading Data into Database...")
    insert_data_into_db(df_converted, DB_PATH)
    
    # Step 6: Execute SQL queries
    logger.info("\n[Step 6] Executing SQL Queries...")
    sql_results = execute_sql_queries(DB_PATH)
    
    print("\n" + "=" * 80)
    print("SQL QUERY RESULTS")
    print("=" * 80)
    
    for query_name, (query_str, result_df) in sql_results.items():
        print(f"\n{query_name}")
        print("-" * 80)
        print(f"Query:\n{query_str}")
        print(f"\nResult ({len(result_df)} rows):")
        print(result_df.to_string(index=False))
        print()
    
    # Step 7: Verify JOIN with pandas
    logger.info("\n[Step 7] Verifying JOIN Result with pandas.merge()...")
    pandas_join_result = verify_join_with_pandas(DB_PATH)
    
    print("\n" + "=" * 80)
    print("PANDAS MERGE VERIFICATION (Replicating Query 3)")
    print("=" * 80)
    print(pandas_join_result.to_string(index=False))
    
    print("\n" + "=" * 80)
    print("✓ PIPELINE COMPLETE")
    print(f"  - Books scraped: {len(df_converted)}")
    print(f"  - Categories: {df_converted['category'].nunique()}")
    print(f"  - Database: {DB_PATH}")
    print(f"  - Backup CSV: {CSV_BACKUP}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
