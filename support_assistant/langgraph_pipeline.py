"""
Module 3: Support Assistant — LangGraph Pipeline Orchestration
Zepto Capstone Project

This module defines the LangGraph StateGraph with:
1. TypedDict state
2. Three nodes: classify_intent, retrieve_and_answer, direct_answer
3. Conditional routing based on intent classification
4. MOCK_LLM toggle for deterministic mock mode (default/graded) vs real LLM calls (optional)
"""

import os
from typing import Any, List, TypedDict
from enum import Enum
import logging

from langgraph.graph import StateGraph, END
import chromadb
from sentence_transformers import SentenceTransformer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment toggle for mock LLM mode
MOCK_LLM = os.getenv('MOCK_LLM', '1') != '0'  # Default to mock mode (True)

# ============================================================================
# STATE DEFINITION
# ============================================================================

class Intent(str, Enum):
    """Intent classification."""
    POLICY_QUESTION = "policy_question"
    GENERAL_QUESTION = "general_question"


class AssistantState(TypedDict):
    """State object passed through the graph."""
    query: str
    intent: Intent
    retrieved_chunks: List[str]
    retrieved_docs: List[str]
    answer: str
    sources: List[str]
    confidence: float


# ============================================================================
# NODE 1: CLASSIFY INTENT
# ============================================================================

def classify_intent_node(state: AssistantState) -> AssistantState:
    """
    Classify query as policy_question or general_question.
    
    MOCK MODE (default, graded baseline):
    - Use keyword heuristic: check if query contains policy keywords
    - If contains keyword: policy_question
    - Otherwise: general_question
    - No LLM call made
    
    REAL MODE (optional, MOCK_LLM=0):
    - Call real LLM to classify
    """
    query = state['query'].lower()
    
    # Keywords indicating policy questions
    policy_keywords = [
        'delivery', 'return', 'refund', 'membership', 
        'tracking', 'cancel', 'gift card', 'support hours'
    ]
    
    # Mock mode: keyword-based heuristic (deterministic, no LLM)
    if MOCK_LLM:
        logger.info(f"[MOCK] Classifying intent via keyword heuristic...")
        
        # Check if any keyword present
        has_keyword = any(keyword in query for keyword in policy_keywords)
        
        if has_keyword:
            state['intent'] = Intent.POLICY_QUESTION
            logger.info(f"  → Classified as: POLICY_QUESTION (keyword match)")
        else:
            state['intent'] = Intent.GENERAL_QUESTION
            logger.info(f"  → Classified as: GENERAL_QUESTION (no keyword match)")
    
    else:
        # Optional real LLM mode (not graded)
        logger.info(f"[REAL LLM] Classifying intent via LLM...")
        try:
            from groq import Groq
            client = Groq()
            
            response = client.chat.completions.create(
                model="mixtral-8x7b-32768",
                messages=[{
                    "role": "user",
                    "content": f"""Classify this query as either 'policy_question' or 'general_question'.
                    
Query: {state['query']}

Respond with ONLY the classification word (policy_question or general_question), no explanation."""
                }],
                temperature=0,
                max_tokens=20
            )
            
            classification = response.choices[0].message.content.strip().lower()
            if 'policy' in classification:
                state['intent'] = Intent.POLICY_QUESTION
            else:
                state['intent'] = Intent.GENERAL_QUESTION
            logger.info(f"  → Classified as: {state['intent']}")
        
        except Exception as e:
            logger.warning(f"LLM classification failed: {e}. Falling back to keyword heuristic.")
            has_keyword = any(keyword in query for keyword in policy_keywords)
            state['intent'] = Intent.POLICY_QUESTION if has_keyword else Intent.GENERAL_QUESTION
    
    return state


# ============================================================================
# NODE 2: RETRIEVE AND ANSWER (for policy questions)
# ============================================================================

def retrieve_and_answer_node(state: AssistantState, 
                             collection: Any, 
                             embedding_model: SentenceTransformer) -> AssistantState:
    """
    For policy_question queries:
    1. Embed the query
    2. Retrieve top-3 similar chunks from ChromaDB (always runs for real)
    3. Generate answer grounded in retrieved context
    
    Generation step branches on MOCK_LLM:
    - Mock (graded baseline): Canned template from top chunk
    - Real (optional): LLM generates grounded response
    """
    logger.info(f"\n[retrieve_and_answer] Processing policy question...")
    
    # Step 1: Embed query
    query_embedding = embedding_model.encode(state['query'], convert_to_numpy=True).tolist()
    logger.info(f"  Query embedded")
    
    # Step 2: Retrieve (runs for real in both modes)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    
    state['retrieved_chunks'] = results['documents'][0] if results['documents'] else []
    state['retrieved_docs'] = results['ids'][0] if results['ids'] else []
    
    logger.info(f"  Retrieved {len(state['retrieved_chunks'])} chunks")
    for doc_id, chunk_preview in zip(state['retrieved_docs'], state['retrieved_chunks']):
        logger.info(f"    - {doc_id}: {chunk_preview[:60]}...")
    
    # Step 3: Generate answer (branches on MOCK_LLM)
    if MOCK_LLM:
        # Mock mode: canned template from top chunk
        logger.info(f"  [MOCK] Generating answer from top chunk...")
        
        if state['retrieved_chunks']:
            top_chunk = state['retrieved_chunks'][0]
            snippet = top_chunk[:200]  # First ~200 chars
            state['answer'] = f"Based on the retrieved context: {snippet}..."
            state['sources'] = [state['retrieved_docs'][0]] if state['retrieved_docs'] else []
            state['confidence'] = 1.0
            logger.info(f"  Answer generated (mock template)")
        else:
            state['answer'] = "I could not find relevant information in the policy documents."
            state['sources'] = []
            state['confidence'] = 0.0
    
    else:
        # Optional real LLM mode
        logger.info(f"  [REAL LLM] Generating answer via LLM...")
        try:
            from groq import Groq
            client = Groq()
            
            context = "\n\n".join(state['retrieved_chunks'])
            
            response = client.chat.completions.create(
                model="mixtral-8x7b-32768",
                messages=[{
                    "role": "user",
                    "content": f"""You are Zepto's customer support assistant. Answer the following query using ONLY the provided policy context. Do not use information outside the context.

Policy Context:
{context}

Customer Query: {state['query']}

Provide a helpful, concise answer based on the context above."""
                }],
                temperature=0.7,
                max_tokens=200
            )
            
            state['answer'] = response.choices[0].message.content.strip()
            state['sources'] = state['retrieved_docs']
            state['confidence'] = 0.9
            logger.info(f"  Answer generated (LLM)")
        
        except Exception as e:
            logger.warning(f"LLM answer generation failed: {e}")
            state['answer'] = "I encountered an error processing your query."
            state['sources'] = []
            state['confidence'] = 0.0
    
    return state


# ============================================================================
# NODE 3: DIRECT ANSWER (for general questions)
# ============================================================================

def direct_answer_node(state: AssistantState) -> AssistantState:
    """
    For general_question queries (not related to policies):
    
    MOCK MODE (graded baseline):
    - Return fixed canned string
    - No LLM call, no retrieval
    
    REAL MODE (optional):
    - Call LLM directly without retrieval
    """
    logger.info(f"\n[direct_answer] Processing general question...")
    
    if MOCK_LLM:
        # Mock mode: fixed canned response
        logger.info(f"  [MOCK] Returning fixed response...")
        state['answer'] = "I can only answer questions about Zepto policies right now."
        state['sources'] = []
        state['confidence'] = 1.0
        logger.info(f"  Canned response returned")
    
    else:
        # Optional real LLM mode
        logger.info(f"  [REAL LLM] Generating answer via LLM...")
        try:
            from groq import Groq
            client = Groq()
            
            response = client.chat.completions.create(
                model="mixtral-8x7b-32768",
                messages=[{
                    "role": "user",
                    "content": f"""You are Zepto's customer support assistant. You specialize in answering questions about Zepto policies. 

The user asked: {state['query']}

Since this doesn't appear to be related to Zepto policies, politely inform them of your scope and offer to help with policy-related questions."""
                }],
                temperature=0.7,
                max_tokens=150
            )
            
            state['answer'] = response.choices[0].message.content.strip()
            state['sources'] = []
            state['confidence'] = 0.8
            logger.info(f"  Answer generated (LLM)")
        
        except Exception as e:
            logger.warning(f"LLM answer generation failed: {e}")
            state['answer'] = "I can only answer questions about Zepto policies right now."
            state['sources'] = []
            state['confidence'] = 1.0
    
    return state


# ============================================================================
# GRAPH CONSTRUCTION
# ============================================================================

def build_graph(collection: Any = None, embedding_model: SentenceTransformer = None) -> StateGraph:
    """
    Build LangGraph StateGraph with 3 nodes and conditional routing.
    
    Args:
        collection: ChromaDB collection for policy retrieval
        embedding_model: SentenceTransformer model for embedding queries
    
    Returns:
        Compiled StateGraph
    """
    graph = StateGraph(AssistantState)
    
    # Add nodes
    graph.add_node("classify_intent", classify_intent_node)
    
    # create wrapper nodes to pass collection and embedding_model
    def retrieve_and_answer_wrapper(state):
        return retrieve_and_answer_node(state, collection, embedding_model)
    
    def direct_answer_wrapper(state):
        return direct_answer_node(state)
    
    graph.add_node("retrieve_and_answer", retrieve_and_answer_wrapper)
    graph.add_node("direct_answer", direct_answer_wrapper)
    
    # Set entry point
    graph.set_entry_point("classify_intent")
    
    # Add conditional edge from classify_intent
    # Routes to retrieve_and_answer or direct_answer based on intent
    def route_by_intent(state):
        if state['intent'] == Intent.POLICY_QUESTION:
            return "retrieve_and_answer"
        else:
            return "direct_answer"
    
    graph.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "retrieve_and_answer": "retrieve_and_answer",
            "direct_answer": "direct_answer"
        }
    )
    
    # Both answer nodes lead to END
    graph.add_edge("retrieve_and_answer", END)
    graph.add_edge("direct_answer", END)
    
    logger.info("✓ LangGraph StateGraph built successfully")
    logger.info(f"  Nodes: classify_intent, retrieve_and_answer, direct_answer")
    logger.info(f"  Routing: Intent-based conditional edges")
    logger.info(f"  Mock LLM mode: {MOCK_LLM}")
    
    return graph.compile()


# ============================================================================
# EXECUTION
# ============================================================================

def run_pipeline(query: str, collection: Any, embedding_model: SentenceTransformer) -> dict:
    """
    Run the complete pipeline on a single query.
    
    Returns: Pydantic-validated response with answer, sources, confidence
    """
    logger.info(f"\n{'='*80}")
    logger.info(f"Processing query: {query}")
    logger.info(f"{'='*80}")
    
    # Build graph
    graph = build_graph(collection, embedding_model)
    
    # Initialize state
    initial_state = AssistantState(
        query=query,
        intent=None,
        retrieved_chunks=[],
        retrieved_docs=[],
        answer="",
        sources=[],
        confidence=0.0
    )
    
    # Run graph
    final_state = graph.invoke(initial_state)
    
    logger.info(f"\nFinal State:")
    logger.info(f"  Intent: {final_state['intent']}")
    logger.info(f"  Answer: {final_state['answer'][:80]}...")
    logger.info(f"  Sources: {final_state['sources']}")
    logger.info(f"  Confidence: {final_state['confidence']}")
    
    # Return response (will be validated by Pydantic model in FastAPI)
    return {
        'answer': final_state['answer'],
        'sources': final_state['sources'],
        'confidence': final_state['confidence']
    }
