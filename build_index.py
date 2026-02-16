"""
build_index.py - Build FAISS index from NSG chunks using sentence-transformers.

Creates:
- data/nsg_embeddings.npy - numpy array of embeddings
- data/nsg_chunks.json - chunks with id, text, metadata
- data/nsg_faiss.index - FAISS index for similarity search
"""

import os
import json
import ssl
import warnings
import numpy as np
from pathlib import Path
from typing import List, Dict, Any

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

import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

from ingest_nsg import ingest_nsg_data, NSG_DATA_DIR

# Paths for persistent storage
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"

EMBEDDINGS_PATH = DATA_DIR / "nsg_embeddings.npy"
CHUNKS_PATH = DATA_DIR / "nsg_chunks.json"
FAISS_INDEX_PATH = DATA_DIR / "nsg_faiss.index"
VECTORIZER_PATH = DATA_DIR / "tfidf_vectorizer.pkl"

# Embedding mode: 'tfidf' (always works) or 'transformer' (requires model download)
EMBEDDING_MODE = 'tfidf'


def ensure_data_dir():
    """Create data directory if it doesn't exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_embedding_model():
    """Load the embedding model (TF-IDF or Sentence Transformer)."""
    if EMBEDDING_MODE == 'tfidf':
        print("Using TF-IDF embeddings (no external model required)")
        return None  # TF-IDF doesn't need pre-loading
    else:
        print("Loading sentence transformer model...")
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer('all-MiniLM-L6-v2', trust_remote_code=True)
            return model
        except Exception as e:
            print(f"Warning: Could not load transformer model: {e}")
            print("Falling back to TF-IDF embeddings")
            return None


def create_tfidf_embeddings(chunks: List[Dict[str, Any]]) -> tuple:
    """Create TF-IDF embeddings for all chunks."""
    print(f"Creating TF-IDF embeddings for {len(chunks)} chunks...")
    
    texts = [chunk['text'] for chunk in chunks]
    
    vectorizer = TfidfVectorizer(
        max_features=512,
        ngram_range=(1, 2),
        stop_words='english',
        sublinear_tf=True,
        min_df=2,
        max_df=0.95
    )
    
    embeddings = vectorizer.fit_transform(texts).toarray()
    
    # L2 normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    embeddings_normalized = embeddings / norms
    
    print(f"Embeddings shape: {embeddings_normalized.shape}")
    return embeddings_normalized.astype('float32'), vectorizer


def create_embeddings(chunks: List[Dict[str, Any]], model) -> np.ndarray:
    """
    Create embeddings for all chunks.
    Returns L2-normalized embeddings for cosine similarity with IndexFlatIP.
    """
    print(f"Creating embeddings for {len(chunks)} chunks...")
    
    # Extract texts
    texts = [chunk['text'] for chunk in chunks]
    
    # Generate embeddings in batches
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    
    # L2 normalize for cosine similarity with IndexFlatIP
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings_normalized = embeddings / norms
    
    print(f"Embeddings shape: {embeddings_normalized.shape}")
    return embeddings_normalized.astype('float32')


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build a FAISS index using IndexFlatIP (inner product on normalized vectors = cosine similarity).
    """
    dimension = embeddings.shape[1]
    print(f"Building FAISS index with dimension {dimension}...")
    
    # IndexFlatIP with L2-normalized vectors gives cosine similarity
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    
    print(f"Index contains {index.ntotal} vectors")
    return index


def save_artifacts(
    embeddings: np.ndarray,
    chunks: List[Dict[str, Any]],
    index: faiss.IndexFlatIP,
    vectorizer=None
):
    """Save all artifacts to disk."""
    ensure_data_dir()
    
    # Save embeddings
    print(f"Saving embeddings to {EMBEDDINGS_PATH}")
    np.save(str(EMBEDDINGS_PATH), embeddings)
    
    # Save chunks
    print(f"Saving chunks to {CHUNKS_PATH}")
    with open(CHUNKS_PATH, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2)
    
    # Save FAISS index
    print(f"Saving FAISS index to {FAISS_INDEX_PATH}")
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    
    # Save vectorizer if TF-IDF
    if vectorizer is not None:
        print(f"Saving TF-IDF vectorizer to {VECTORIZER_PATH}")
        with open(VECTORIZER_PATH, 'wb') as f:
            pickle.dump(vectorizer, f)
    
    print("All artifacts saved successfully!")


def load_artifacts():
    """Load saved artifacts from disk."""
    if not all(p.exists() for p in [EMBEDDINGS_PATH, CHUNKS_PATH, FAISS_INDEX_PATH]):
        raise FileNotFoundError("Index artifacts not found. Run build_index.py first.")
    
    embeddings = np.load(str(EMBEDDINGS_PATH))
    
    with open(CHUNKS_PATH, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    
    vectorizer = None
    if VECTORIZER_PATH.exists():
        with open(VECTORIZER_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
    
    return embeddings, chunks, index, vectorizer


def build_index(data_dir: str = NSG_DATA_DIR) -> tuple:
    """
    Main function to build the FAISS index from NSG data.
    Returns (chunks, embeddings, index) for immediate use.
    """
    # Step 1: Ingest data
    chunks = ingest_nsg_data(data_dir)
    
    if not chunks:
        raise ValueError("No chunks created from NSG data")
    
    # Step 2: Create embeddings (TF-IDF or transformer)
    model = load_embedding_model()
    
    if model is None:
        # Use TF-IDF
        embeddings, vectorizer = create_tfidf_embeddings(chunks)
    else:
        # Use transformer model
        embeddings = create_embeddings(chunks, model)
        vectorizer = None
    
    # Step 3: Build FAISS index
    index = build_faiss_index(embeddings)
    
    # Step 4: Save everything
    save_artifacts(embeddings, chunks, index, vectorizer)
    
    return chunks, embeddings, index


def get_index_stats() -> Dict[str, Any]:
    """Get statistics about the current index."""
    try:
        _, chunks, index, _ = load_artifacts()
        
        # Gather stats
        subscriptions = set(c['metadata']['subscription_name'] for c in chunks)
        nsgs = set(c['metadata']['nsg_name'] for c in chunks)
        
        stats = {
            "total_rules": len(chunks),
            "total_vectors": index.ntotal,
            "unique_subscriptions": len(subscriptions),
            "unique_nsgs": len(nsgs),
            "subscriptions": sorted(list(subscriptions)),
        }
        return stats
    except FileNotFoundError:
        return {"error": "Index not built yet"}


if __name__ == "__main__":
    print("=" * 60)
    print("Building NSG RAG Index")
    print("=" * 60)
    
    chunks, embeddings, index = build_index()
    
    print("\n" + "=" * 60)
    print("Index Statistics")
    print("=" * 60)
    stats = get_index_stats()
    for key, value in stats.items():
        if key != 'subscriptions':
            print(f"{key}: {value}")
    
    print(f"\nIndex build complete!")
