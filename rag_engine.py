"""
rag_engine.py - RAG retrieval and answer generation for NSG data.

Provides:
- retrieve(query, top_k): Semantic search over NSG rules
- answer(query, top_k): RAG-based answer using LLM with retrieved context
"""

import os
import json
import ssl
import warnings
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from dotenv import load_dotenv

# Disable SSL verification for corporate environments - MUST BE FIRST
warnings.filterwarnings('ignore', message='Unverified HTTPS request')
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['SSL_CERT_FILE'] = ''
os.environ['HF_HUB_DISABLE_SSL_VERIFICATION'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '0'

# Patch requests
import requests
old_request = requests.Session.request
def patched_request(self, method, url, **kwargs):
    kwargs['verify'] = False
    return old_request(self, method, url, **kwargs)
requests.Session.request = patched_request

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

import numpy as np
import faiss
import pickle

# Load environment variables
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
EMBEDDINGS_PATH = DATA_DIR / "nsg_embeddings.npy"
CHUNKS_PATH = DATA_DIR / "nsg_chunks.json"
FAISS_INDEX_PATH = DATA_DIR / "nsg_faiss.index"
VECTORIZER_PATH = DATA_DIR / "tfidf_vectorizer.pkl"

# Cache for loaded artifacts
_vectorizer_cache = None
_index_cache: Optional[faiss.IndexFlatIP] = None
_chunks_cache: Optional[List[Dict[str, Any]]] = None


def load_vectorizer():
    """Load and cache the TF-IDF vectorizer."""
    global _vectorizer_cache
    if _vectorizer_cache is None and VECTORIZER_PATH.exists():
        print("Loading TF-IDF vectorizer...")
        with open(VECTORIZER_PATH, 'rb') as f:
            _vectorizer_cache = pickle.load(f)
    return _vectorizer_cache


def load_index_and_chunks() -> Tuple[faiss.IndexFlatIP, List[Dict[str, Any]]]:
    """Load and cache the FAISS index and chunks."""
    global _index_cache, _chunks_cache
    
    if _index_cache is None or _chunks_cache is None:
        if not FAISS_INDEX_PATH.exists():
            raise FileNotFoundError(
                "FAISS index not found. Please run '(Re)build index' first."
            )
        
        print("Loading FAISS index...")
        _index_cache = faiss.read_index(str(FAISS_INDEX_PATH))
        
        print("Loading chunks...")
        with open(CHUNKS_PATH, 'r', encoding='utf-8') as f:
            _chunks_cache = json.load(f)
    
    return _index_cache, _chunks_cache


def clear_cache():
    """Clear all caches (used when rebuilding index)."""
    global _vectorizer_cache, _index_cache, _chunks_cache
    _vectorizer_cache = None
    _index_cache = None
    _chunks_cache = None


def embed_query_tfidf(query: str, vectorizer) -> np.ndarray:
    """Embed a query using TF-IDF vectorizer."""
    embedding = vectorizer.transform([query]).toarray()
    
    # L2 normalize
    norm = np.linalg.norm(embedding, axis=1, keepdims=True)
    if norm[0, 0] == 0:
        norm[0, 0] = 1
    embedding_normalized = embedding / norm
    
    return embedding_normalized.astype('float32')


def retrieve(
    query: str,
    top_k: int = 10
) -> List[Dict[str, Any]]:
    """
    Retrieve top_k most relevant NSG rule chunks for a query.
    
    Args:
        query: Natural language query about NSG rules
        top_k: Number of results to return
        
    Returns:
        List of chunks with scores, sorted by relevance
    """
    # Load index and chunks
    index, chunks = load_index_and_chunks()
    vectorizer = load_vectorizer()
    
    if vectorizer is None:
        raise RuntimeError("TF-IDF vectorizer not found. Please rebuild the index.")
    
    # Embed query using TF-IDF
    query_embedding = embed_query_tfidf(query, vectorizer)
    
    # Search
    scores, indices = index.search(query_embedding, min(top_k, len(chunks)))
    
    # Build results
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks):
            continue
            
        chunk = chunks[idx].copy()
        chunk['score'] = float(score)
        results.append(chunk)
    
    return results


def build_rag_prompt(query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
    """
    Build a prompt for the LLM with retrieved context.
    """
    # Format context from retrieved chunks
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        meta = chunk['metadata']
        context_parts.append(f"""
[Rule {i}]
- Rule Name: {meta.get('rule_name', 'N/A')}
- NSG: {meta.get('nsg_name', 'N/A')}
- Subscription: {meta.get('subscription_name', 'N/A')}
- Direction: {meta.get('direction', 'N/A')}
- Access: {meta.get('access', 'N/A')}
- Priority: {meta.get('priority', 'N/A')}
- Protocol: {meta.get('protocol', 'N/A')}
- Source: {meta.get('source', 'N/A')}:{meta.get('source_port_range', '*')}
- Destination: {meta.get('destination', 'N/A')}:{meta.get('destination_port_range', '*')}
- Description: {meta.get('description', 'N/A')}
""".strip())
    
    context = "\n\n".join(context_parts)
    
    prompt = f"""You are an Azure Network Security Group (NSG) expert assistant. Answer the user's question based ONLY on the provided NSG rules context below. If the information needed to answer the question is not in the context, say so clearly.

=== NSG RULES CONTEXT ===
{context}

=== USER QUESTION ===
{query}

=== INSTRUCTIONS ===
1. Answer based ONLY on the NSG rules provided in the context above.
2. If the question cannot be answered from the context, clearly state that.
3. Be specific about which rules, NSGs, or subscriptions you're referring to.
4. If relevant, mention security implications or best practices.
5. Format your answer clearly with bullet points where appropriate.

=== YOUR ANSWER ===
"""
    
    return prompt


def call_llm(prompt: str) -> str:
    """
    Call the LLM to generate an answer.
    Uses Azure OpenAI if configured, otherwise returns a placeholder.
    """
    # Try Azure OpenAI
    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    azure_key = os.getenv("AZURE_OPENAI_API_KEY")
    azure_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4")
    azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
    
    if azure_endpoint and azure_key:
        try:
            from openai import AzureOpenAI
            
            client = AzureOpenAI(
                azure_endpoint=azure_endpoint,
                api_key=azure_key,
                api_version=azure_api_version
            )
            
            response = client.chat.completions.create(
                model=azure_deployment,
                messages=[
                    {"role": "system", "content": "You are an Azure NSG expert assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=1500
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error calling Azure OpenAI: {str(e)}\n\nPlease check your .env configuration."
    
    # Fallback: return placeholder message
    return """[LLM not configured]

To enable AI-powered answers, please configure Azure OpenAI in your .env file:

AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_DEPLOYMENT=your-deployment-name
AZURE_OPENAI_API_VERSION=2024-02-15-preview

For now, please review the retrieved NSG rules below to find your answer."""


def answer(
    query: str,
    top_k: int = 10
) -> Dict[str, Any]:
    """
    Full RAG pipeline: retrieve relevant chunks and generate an answer.
    
    Args:
        query: Natural language query about NSG rules
        top_k: Number of chunks to retrieve for context
        
    Returns:
        Dict with 'answer' and 'retrieved_chunks'
    """
    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query, top_k)
    
    if not retrieved_chunks:
        return {
            "answer": "No relevant NSG rules found. Please ensure the index has been built.",
            "retrieved_chunks": []
        }
    
    # Build prompt and get LLM answer
    prompt = build_rag_prompt(query, retrieved_chunks)
    llm_answer = call_llm(prompt)
    
    return {
        "answer": llm_answer,
        "retrieved_chunks": retrieved_chunks,
        "prompt": prompt  # Include for debugging
    }


if __name__ == "__main__":
    # Test retrieval
    print("=" * 60)
    print("Testing RAG Engine")
    print("=" * 60)
    
    test_query = "Show me all deny rules for inbound traffic"
    
    print(f"\nQuery: {test_query}")
    print("-" * 40)
    
    try:
        results = retrieve(test_query, top_k=5)
        
        print(f"\nTop {len(results)} Results:")
        for i, chunk in enumerate(results, 1):
            meta = chunk['metadata']
            print(f"\n{i}. {meta['rule_name']} (Score: {chunk['score']:.4f})")
            print(f"   NSG: {meta['nsg_name']}")
            print(f"   Subscription: {meta['subscription_name']}")
            print(f"   Direction: {meta['direction']}, Access: {meta['access']}")
        
        # Test full RAG
        print("\n" + "=" * 60)
        print("Testing Full RAG Answer")
        print("=" * 60)
        
        result = answer(test_query, top_k=5)
        print(f"\nAnswer:\n{result['answer']}")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please build the index first using build_index.py")
