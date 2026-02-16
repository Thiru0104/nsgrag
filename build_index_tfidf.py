"""
build_index_tfidf.py - Build FAISS index using TF-IDF embeddings (no external model needed)

This is a fallback for when Hugging Face models cannot be downloaded due to SSL/firewall issues.
Uses scikit-learn's TfidfVectorizer to create embeddings locally.
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any

import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

from ingest_nsg import ingest_nsg_data, ingest_asg_data, ingest_all_data, NSG_DATA_DIR, ASG_DATA_DIR

# Paths for persistent storage
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"

EMBEDDINGS_PATH = DATA_DIR / "nsg_embeddings.npy"
CHUNKS_PATH = DATA_DIR / "nsg_chunks.json"
FAISS_INDEX_PATH = DATA_DIR / "nsg_faiss.index"
VECTORIZER_PATH = DATA_DIR / "tfidf_vectorizer.pkl"


def ensure_data_dir():
    """Create data directory if it doesn't exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def create_tfidf_embeddings(chunks: List[Dict[str, Any]]) -> tuple:
    """
    Create TF-IDF embeddings for all chunks.
    Returns (embeddings, vectorizer) tuple.
    """
    print(f"Creating TF-IDF embeddings for {len(chunks)} chunks...")
    
    # Extract texts
    texts = [chunk['text'] for chunk in chunks]
    
    # Create TF-IDF vectorizer with reasonable dimensions
    vectorizer = TfidfVectorizer(
        max_features=384,  # Same dimension as MiniLM for compatibility
        ngram_range=(1, 2),  # Unigrams and bigrams
        stop_words='english',
        sublinear_tf=True,  # Use log(tf) scaling
        min_df=2,  # Ignore very rare terms
        max_df=0.95  # Ignore very common terms
    )
    
    # Fit and transform
    embeddings = vectorizer.fit_transform(texts).toarray()
    
    # L2 normalize for cosine similarity with IndexFlatIP
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1  # Avoid division by zero
    embeddings_normalized = embeddings / norms
    
    print(f"Embeddings shape: {embeddings_normalized.shape}")
    return embeddings_normalized.astype('float32'), vectorizer


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build a FAISS index using IndexFlatIP (inner product on normalized vectors = cosine similarity).
    """
    dimension = embeddings.shape[1]
    print(f"Building FAISS index with dimension {dimension}...")
    
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    
    print(f"Index contains {index.ntotal} vectors")
    return index


def save_artifacts(
    embeddings: np.ndarray,
    chunks: List[Dict[str, Any]],
    index: faiss.IndexFlatIP,
    vectorizer: TfidfVectorizer
):
    """Save all artifacts to disk."""
    ensure_data_dir()
    
    print(f"Saving embeddings to {EMBEDDINGS_PATH}")
    np.save(str(EMBEDDINGS_PATH), embeddings)
    
    print(f"Saving chunks to {CHUNKS_PATH}")
    with open(CHUNKS_PATH, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2)
    
    print(f"Saving FAISS index to {FAISS_INDEX_PATH}")
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    
    print(f"Saving TF-IDF vectorizer to {VECTORIZER_PATH}")
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
    
    print("All artifacts saved successfully!")


def load_artifacts():
    """Load saved artifacts from disk."""
    if not all(p.exists() for p in [EMBEDDINGS_PATH, CHUNKS_PATH, FAISS_INDEX_PATH]):
        raise FileNotFoundError("Index artifacts not found. Run build_index first.")
    
    embeddings = np.load(str(EMBEDDINGS_PATH))
    
    with open(CHUNKS_PATH, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    
    vectorizer = None
    if VECTORIZER_PATH.exists():
        with open(VECTORIZER_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
    
    return embeddings, chunks, index, vectorizer


def build_index(data_dir: str = NSG_DATA_DIR, include_asg: bool = True) -> tuple:
    """
    Main function to build the FAISS index from NSG and ASG data using TF-IDF.
    Returns (chunks, embeddings, index) for immediate use.
    
    Args:
        data_dir: Directory containing NSG data
        include_asg: If True, also include ASG data in the index
    """
    # Step 1: Ingest data
    if include_asg:
        chunks = ingest_all_data(data_dir, ASG_DATA_DIR)
    else:
        chunks = ingest_nsg_data(data_dir)
    
    if not chunks:
        raise ValueError("No chunks created from data")
    
    # Step 2: Create TF-IDF embeddings
    embeddings, vectorizer = create_tfidf_embeddings(chunks)
    
    # Step 3: Build FAISS index
    index = build_faiss_index(embeddings)
    
    # Step 4: Save everything
    save_artifacts(embeddings, chunks, index, vectorizer)
    
    return chunks, embeddings, index


def get_index_stats() -> Dict[str, Any]:
    """Get statistics about the current index."""
    try:
        _, chunks, index, _ = load_artifacts()
        
        # Separate NSG rules and ASG entries
        nsg_chunks = [c for c in chunks if c.get('metadata', {}).get('type') != 'asg']
        asg_chunks = [c for c in chunks if c.get('metadata', {}).get('type') == 'asg']
        
        subscriptions = set()
        nsgs = set()
        asgs = set()
        
        for c in chunks:
            meta = c.get('metadata', {})
            if meta.get('subscription_name'):
                subscriptions.add(meta['subscription_name'])
            if meta.get('nsg_name'):
                nsgs.add(meta['nsg_name'])
            if meta.get('type') == 'asg' and meta.get('asg_name'):
                asgs.add(meta['asg_name'])
        
        stats = {
            "total_chunks": len(chunks),
            "nsg_rules": len(nsg_chunks),
            "asg_entries": len(asg_chunks),
            "total_vectors": index.ntotal,
            "unique_subscriptions": len(subscriptions),
            "unique_nsgs": len(nsgs),
            "unique_asgs": len(asgs),
            "subscriptions": sorted(list(subscriptions)),
        }
        return stats
    except FileNotFoundError:
        return {"error": "Index not built yet"}


if __name__ == "__main__":
    print("=" * 60)
    print("Building NSG + ASG RAG Index (TF-IDF)")
    print("=" * 60)
    
    chunks, embeddings, index = build_index(include_asg=True)
    
    print("\n" + "=" * 60)
    print("Index Statistics")
    print("=" * 60)
    stats = get_index_stats()
    for key, value in stats.items():
        if key != 'subscriptions':
            print(f"{key}: {value}")
    
    print(f"\nIndex build complete!")
