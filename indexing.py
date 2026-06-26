"""
Task 3: Indexing Service
Builds and manages Inverted Index for fast document retrieval
"""
import pickle
from collections import defaultdict
import json


class IndexingService:
    """
    Service for building and querying inverted index
    Supports:
    - Inverted Index (term -> list of documents)
    - Positional Index (term -> {doc_id: [positions]})
    - Document frequency tracking
    - Term frequency tracking
    """
    
    def __init__(self):
        self.inverted_index = defaultdict(list)  # term -> [doc_ids]
        self.positional_index = defaultdict(lambda: defaultdict(list))  # term -> {doc_id: [positions]}
        self.term_frequency = defaultdict(lambda: defaultdict(int))  # term -> {doc_id: count}
        self.document_frequency = defaultdict(int)  # term -> number of docs containing term
        self.doc_lengths = {}  # doc_id -> number of tokens
        self.avg_doc_length = 0
        self.total_docs = 0
        self.vocabulary = set()
        self.documents = {}  # doc_id -> original doc data
        self.is_built = False
    
    def add_document(self, doc_id, tokens, doc_data=None):
        """Add a single document to the index"""
        self.doc_lengths[doc_id] = len(tokens)
        self.total_docs += 1
        
        if doc_data:
            self.documents[doc_id] = doc_data
        
        # Track unique terms in this document
        unique_terms = set(tokens)
        self.vocabulary.update(unique_terms)
        
        # Build positional index and term frequency
        for position, token in enumerate(tokens):
            self.positional_index[token][doc_id].append(position)
            self.term_frequency[token][doc_id] += 1
        
        # Build document frequency (each unique term appears once per doc)
        for token in unique_terms:
            self.document_frequency[token] += 1
            if doc_id not in self.inverted_index[token]:
                self.inverted_index[token].append(doc_id)
    
    def build_index(self, processed_documents):
        """Build index from preprocessed documents"""
        print(f"Building inverted index for {len(processed_documents)} documents...")
        
        for i, doc in enumerate(processed_documents):
            self.add_document(doc['doc_id'], doc['tokens'], doc)
            
            if (i + 1) % 1000 == 0:
                print(f"  Indexed {i+1} documents...")
        
        # Calculate average document length
        if self.total_docs > 0:
            self.avg_doc_length = sum(self.doc_lengths.values()) / self.total_docs
        
        # Build simple inverted index from positional index
        for term, doc_positions in self.positional_index.items():
            self.inverted_index[term] = list(doc_positions.keys())
        
        self.is_built = True
        
        print(f"\nIndex Statistics:")
        print(f"  Total documents: {self.total_docs}")
        print(f"  Vocabulary size: {len(self.vocabulary)}")
        print(f"  Average document length: {self.avg_doc_length:.2f}")
        
        return self.get_stats()
    
    def get_stats(self):
        """Get index statistics"""
        return {
            'total_docs': self.total_docs,
            'vocabulary_size': len(self.vocabulary),
            'avg_doc_length': self.avg_doc_length,
            'total_terms': sum(self.doc_lengths.values()),
            'is_built': self.is_built
        }
    
    def get_postings(self, term):
        """Get posting list for a term"""
        return self.inverted_index.get(term, [])
    
    def get_term_frequency(self, term, doc_id):
        """Get term frequency in a document"""
        return self.term_frequency.get(term, {}).get(doc_id, 0)
    
    def get_document_frequency(self, term):
        """Get document frequency for a term"""
        return self.document_frequency.get(term, 0)
    
    def get_doc_length(self, doc_id):
        """Get document length"""
        return self.doc_lengths.get(doc_id, 0)
    
    def get_term_positions(self, term, doc_id):
        """Get positions of term in document"""
        return self.positional_index.get(term, {}).get(doc_id, [])
    
    def search_term(self, term):
        """Search for documents containing a term"""
        return {
            'term': term,
            'document_frequency': self.get_document_frequency(term),
            'postings_list': self.get_postings(term)
        }
    
    def boolean_search(self, terms, operator='AND'):
        """
        Boolean search: AND/OR of multiple terms
        """
        if not terms:
            return []
        
        postings = [set(self.get_postings(term)) for term in terms]
        
        if operator == 'AND':
            result = postings[0]
            for p in postings[1:]:
                result = result & p
            return list(result)
        elif operator == 'OR':
            result = postings[0]
            for p in postings[1:]:
                result = result | p
            return list(result)
        else:
            return []
    
    def save(self, filepath):
        """Save index to disk"""
        data = {
            'inverted_index': dict(self.inverted_index),
            'positional_index': {k: dict(v) for k, v in self.positional_index.items()},
            'term_frequency': {k: dict(v) for k, v in self.term_frequency.items()},
            'document_frequency': dict(self.document_frequency),
            'doc_lengths': self.doc_lengths,
            'avg_doc_length': self.avg_doc_length,
            'total_docs': self.total_docs,
            'vocabulary': list(self.vocabulary),
            'documents': self.documents,
            'is_built': self.is_built
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Index saved to {filepath}")
    
    def load(self, filepath):
        """Load index from disk"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.inverted_index = defaultdict(list, data['inverted_index'])
        self.positional_index = defaultdict(lambda: defaultdict(list), 
                                           {k: defaultdict(list, v) for k, v in data['positional_index'].items()})
        self.term_frequency = defaultdict(lambda: defaultdict(int),
                                         {k: defaultdict(int, v) for k, v in data['term_frequency'].items()})
        self.document_frequency = defaultdict(int, data['document_frequency'])
        self.doc_lengths = data['doc_lengths']
        self.avg_doc_length = data['avg_doc_length']
        self.total_docs = data['total_docs']
        self.vocabulary = set(data['vocabulary'])
        self.documents = data['documents']
        self.is_built = data['is_built']
        
        print(f"Index loaded from {filepath}")
        return self.get_stats()
