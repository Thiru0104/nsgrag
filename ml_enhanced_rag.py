"""
ML-Enhanced RAG Engine for NSG queries.
Combines embeddings, intent classification, NER, and ranking.
"""

import os
import json
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

# Import ML models
from ml_models.embeddings import NSGEmbeddingModel
from ml_models.intent_classifier import IntentClassifier, QueryIntent
from ml_models.entity_extractor import NSGEntityExtractor, EntityType
from ml_models.ranking_model import NSGRankingModel


class MLEnhancedRAG:
    """
    ML-Enhanced RAG engine for NSG queries.
    """
    
    def __init__(
        self,
        index_path: str = "data",
        models_path: str = "ml_models/trained_models"
    ):
        self.index_path = Path(index_path)
        self.models_path = Path(models_path)
        
        # Load components
        self.chunks: List[Dict[str, Any]] = []
        self.embedding_model: Optional[NSGEmbeddingModel] = None
        self.intent_classifier: Optional[IntentClassifier] = None
        self.entity_extractor: Optional[NSGEntityExtractor] = None
        self.ranking_model: Optional[NSGRankingModel] = None
        
        # Embeddings index
        self.chunk_embeddings = None
        
        self._load_index()
        self._load_models()
    
    def _load_index(self):
        """Load chunks from index."""
        # Try JSON first
        json_file = self.index_path / "nsg_chunks.json"
        if json_file.exists():
            import json
            with open(json_file, 'r', encoding='utf-8') as f:
                self.chunks = json.load(f)
            print(f"Loaded {len(self.chunks)} chunks from JSON index")
            return
        
        # Fallback to pickle
        chunks_file = self.index_path / "chunks.pkl"
        if chunks_file.exists():
            with open(chunks_file, 'rb') as f:
                self.chunks = pickle.load(f)
            print(f"Loaded {len(self.chunks)} chunks from pickle index")
    
    def _load_models(self):
        """Load ML models."""
        # Load embedding model
        embedding_path = self.models_path / "embeddings"
        if embedding_path.exists():
            try:
                self.embedding_model = NSGEmbeddingModel.load(str(embedding_path))
                print("✓ Loaded embedding model")
            except Exception as e:
                print(f"Failed to load embedding model: {e}")
                self.embedding_model = NSGEmbeddingModel()
        else:
            self.embedding_model = NSGEmbeddingModel()
            print("Using default embedding model")
        
        # Load intent classifier
        intent_path = self.models_path / "intent_classifier"
        if intent_path.exists():
            try:
                self.intent_classifier = IntentClassifier(str(intent_path))
                print("✓ Loaded intent classifier")
            except Exception as e:
                print(f"Failed to load intent classifier: {e}")
                self.intent_classifier = IntentClassifier()
        else:
            self.intent_classifier = IntentClassifier()
            print("Using default intent classifier")
        
        # Load known names for entity extractor
        names_file = self.models_path / "known_names.json"
        nsg_names, asg_names = [], []
        if names_file.exists():
            with open(names_file, 'r') as f:
                names = json.load(f)
                nsg_names = names.get('nsg_names', [])
                asg_names = names.get('asg_names', [])
        
        self.entity_extractor = NSGEntityExtractor(nsg_names, asg_names)
        print("✓ Initialized entity extractor")
        
        # Load ranking model
        ranking_path = self.models_path / "ranking"
        if ranking_path.exists():
            try:
                self.ranking_model = NSGRankingModel(str(ranking_path))
                print("✓ Loaded ranking model")
            except Exception as e:
                print(f"Failed to load ranking model: {e}")
                self.ranking_model = NSGRankingModel()
        else:
            self.ranking_model = NSGRankingModel()
            print("Using default ranking model")
    
    def build_embeddings(self, force: bool = False):
        """Build or load chunk embeddings."""
        embeddings_file = self.index_path / "chunk_embeddings.npy"
        
        if not force and embeddings_file.exists():
            import numpy as np
            self.chunk_embeddings = np.load(str(embeddings_file))
            print(f"Loaded embeddings: {self.chunk_embeddings.shape}")
            return
        
        if not self.chunks:
            print("No chunks to embed")
            return
        
        print(f"Building embeddings for {len(self.chunks)} chunks...")
        texts = [c.get('text', '') for c in self.chunks]
        self.chunk_embeddings = self.embedding_model.encode(texts, batch_size=64)
        
        import numpy as np
        np.save(str(embeddings_file), self.chunk_embeddings)
        print(f"Saved embeddings: {self.chunk_embeddings.shape}")
    
    def search(
        self,
        query: str,
        top_k: int = 20,
        use_reranking: bool = True
    ) -> Dict[str, Any]:
        """
        Perform ML-enhanced search.
        
        Returns:
            Dict with 'results', 'intent', 'entities', 'query_analysis'
        """
        result = {
            'query': query,
            'results': [],
            'intent': None,
            'entities': [],
            'query_analysis': {}
        }
        
        # 1. Intent classification
        if self.intent_classifier:
            intent_pred = self.intent_classifier.predict(query)
            result['intent'] = {
                'category': intent_pred.intent.value,
                'confidence': intent_pred.confidence,
                'all_scores': intent_pred.all_scores
            }
        
        # 2. Entity extraction
        if self.entity_extractor:
            extraction = self.entity_extractor.extract(query)
            result['entities'] = [
                {
                    'type': e.type.value,
                    'value': e.value,
                    'normalized': e.normalized_value
                }
                for e in extraction.entities
            ]
            result['query_analysis'] = extraction.parsed_rule
        
        # 3. Semantic search
        if self.chunk_embeddings is None:
            self.build_embeddings()
        
        if self.chunk_embeddings is not None and len(self.chunk_embeddings) > 0:
            import numpy as np
            
            query_embedding = self.embedding_model.encode_query(query)
            
            # Compute similarities
            similarities = np.dot(self.chunk_embeddings, query_embedding)
            
            # Get top results
            top_indices = np.argsort(similarities)[::-1][:top_k * 2]
            
            candidates = []
            scores = []
            for idx in top_indices:
                candidates.append(self.chunks[idx])
                scores.append(float(similarities[idx]))
            
            # 4. Apply filters based on extracted entities
            filtered_candidates, filtered_scores = self._apply_entity_filters(
                candidates, scores, result['entities']
            )
            
            # 5. Re-ranking
            if use_reranking and self.ranking_model and filtered_candidates:
                query_entities = self._entities_to_dict(result['entities'])
                ranked = self.ranking_model.rerank(
                    query, filtered_candidates, filtered_scores, query_entities
                )
                result['results'] = [
                    {'chunk': c, 'score': s}
                    for c, s in ranked[:top_k]
                ]
            else:
                result['results'] = [
                    {'chunk': c, 'score': s}
                    for c, s in zip(filtered_candidates[:top_k], filtered_scores[:top_k])
                ]
        
        return result
    
    def _apply_entity_filters(
        self,
        candidates: List[Dict[str, Any]],
        scores: List[float],
        entities: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[float]]:
        """Apply soft filters based on extracted entities."""
        if not entities:
            return candidates, scores
        
        # Extract filter criteria
        ports = [e['normalized'] or e['value'] for e in entities if e['type'] == 'port']
        protocols = [e['normalized'] or e['value'] for e in entities if e['type'] == 'protocol']
        directions = [e['normalized'] or e['value'] for e in entities if e['type'] == 'direction']
        access_types = [e['normalized'] or e['value'] for e in entities if e['type'] == 'access']
        
        boosted = []
        for chunk, score in zip(candidates, scores):
            meta = chunk.get('metadata', {})
            boost = 1.0
            
            # Boost matching ports
            doc_port = str(meta.get('destination_port_range', ''))
            if ports and any(p in doc_port for p in ports):
                boost *= 1.5
            
            # Boost matching protocol
            doc_protocol = str(meta.get('protocol', '')).upper()
            if protocols and doc_protocol in [p.upper() for p in protocols]:
                boost *= 1.3
            
            # Boost matching direction
            doc_direction = str(meta.get('direction', '')).lower()
            if directions and doc_direction in [d.lower() for d in directions]:
                boost *= 1.2
            
            # Boost matching access
            doc_access = str(meta.get('access', '')).lower()
            if access_types and doc_access in [a.lower() for a in access_types]:
                boost *= 1.2
            
            boosted.append((chunk, score * boost))
        
        # Sort by boosted score
        boosted.sort(key=lambda x: x[1], reverse=True)
        
        return [b[0] for b in boosted], [b[1] for b in boosted]
    
    def _entities_to_dict(self, entities: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Convert entity list to dict for ranking model."""
        result = {
            'ports': [],
            'protocol': '',
            'direction': '',
            'access': '',
            'ips': []
        }
        
        for e in entities:
            etype = e['type']
            val = e['normalized'] or e['value']
            
            if etype == 'port':
                result['ports'].append(val)
            elif etype == 'protocol':
                result['protocol'] = val
            elif etype == 'direction':
                result['direction'] = val
            elif etype == 'access':
                result['access'] = val
            elif etype in ['ip_address', 'ip_cidr']:
                result['ips'].append(val)
        
        return result
    
    def get_intent_specific_response(
        self,
        query: str,
        search_results: Dict[str, Any]
    ) -> str:
        """Generate intent-specific response."""
        intent = search_results.get('intent', {}).get('category', 'general')
        results = search_results.get('results', [])
        entities = search_results.get('entities', [])
        
        if intent == QueryIntent.SECURITY_AUDIT.value:
            return self._security_audit_response(results)
        elif intent == QueryIntent.CHECK_ACCESS.value:
            return self._check_access_response(results, entities)
        elif intent == QueryIntent.FIND_ASG.value:
            return self._find_asg_response(results, entities)
        else:
            return self._default_response(results)
    
    def _security_audit_response(self, results: List[Dict]) -> str:
        """Generate security audit response."""
        risky_rules = []
        for r in results:
            meta = r['chunk'].get('metadata', {})
            if meta.get('access') == 'Allow':
                source = str(meta.get('source', ''))
                if source in ['*', 'Internet', 'Any']:
                    risky_rules.append(r)
        
        if risky_rules:
            return f"Found {len(risky_rules)} potentially risky rules allowing traffic from Internet/Any."
        return "No obvious security issues found in top results."
    
    def _check_access_response(self, results: List[Dict], entities: List[Dict]) -> str:
        """Generate access check response."""
        ports = [e['value'] for e in entities if e['type'] == 'port']
        
        allow_rules = [r for r in results if r['chunk'].get('metadata', {}).get('access') == 'Allow']
        deny_rules = [r for r in results if r['chunk'].get('metadata', {}).get('access') == 'Deny']
        
        if deny_rules and (not allow_rules or deny_rules[0]['score'] > allow_rules[0]['score']):
            return f"Access appears to be DENIED based on matching rules."
        elif allow_rules:
            return f"Access appears to be ALLOWED. Found {len(allow_rules)} matching allow rules."
        return "Could not determine access - no matching rules found."
    
    def _find_asg_response(self, results: List[Dict], entities: List[Dict]) -> str:
        """Generate ASG search response."""
        asgs = set()
        for r in results:
            meta = r['chunk'].get('metadata', {})
            if meta.get('asg_name'):
                asgs.add(meta['asg_name'])
        
        if asgs:
            return f"Found ASGs: {', '.join(list(asgs)[:10])}"
        return "No matching ASGs found."
    
    def _default_response(self, results: List[Dict]) -> str:
        """Generate default search response."""
        if results:
            return f"Found {len(results)} matching rules."
        return "No matching rules found."


def test_ml_rag():
    """Test the ML-enhanced RAG."""
    print("="*60)
    print("Testing ML-Enhanced RAG")
    print("="*60)
    
    rag = MLEnhancedRAG()
    
    test_queries = [
        "find inbound rules allowing SSH",
        "show deny rules for RDP",
        "security audit for internet access",
        "can 10.0.0.5 access port 443",
        "which ASG contains web servers"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print("="*60)
        
        result = rag.search(query, top_k=5)
        
        print(f"Intent: {result['intent']}")
        print(f"Entities: {result['entities']}")
        print(f"Results: {len(result['results'])} found")
        
        if result['results']:
            top = result['results'][0]
            print(f"Top result: {top['chunk'].get('text', '')[:100]}...")
            print(f"Score: {top['score']:.3f}")
        
        response = rag.get_intent_specific_response(query, result)
        print(f"Response: {response}")


if __name__ == "__main__":
    test_ml_rag()
