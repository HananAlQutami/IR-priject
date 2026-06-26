"""
Task 8: Evaluation Service
Implements IR evaluation metrics:
- Precision@K
- Recall
- MAP (Mean Average Precision)
- nDCG (Normalized Discounted Cumulative Gain)
"""
import numpy as np
from collections import defaultdict
import pickle


class EvaluationService:
    """
    Service for evaluating IR system performance
    Computes standard metrics: P@K, Recall, MAP, nDCG
    """
    
    def __init__(self, qrels=None):
        """
        Args:
            qrels: List of dicts with keys: query_id, doc_id, relevance
        """
        self.qrels = qrels or []
        self.relevant_docs = defaultdict(set)  # query_id -> {doc_ids with relevance > 0}
        self.relevance_scores = defaultdict(dict)  # query_id -> {doc_id -> relevance}
        
        # Build lookup structures
        self._build_qrels_lookup()
        
        # Results storage
        self.evaluation_results = {}
    
    def _build_qrels_lookup(self):
        """Build lookup structures from qrels"""
        for qrel in self.qrels:
            query_id = str(qrel['query_id'])
            doc_id = str(qrel['doc_id'])
            relevance = int(qrel['relevance'])
            
            self.relevance_scores[query_id][doc_id] = relevance
            if relevance > 0:
                self.relevant_docs[query_id].add(doc_id)
    
    def precision_at_k(self, retrieved_docs, query_id, k=10):
        """
        Calculate Precision@K
        
        Args:
            retrieved_docs: List of doc IDs (ordered by rank)
            query_id: Query ID
            k: Cutoff rank
        """
        query_id = str(query_id)
        retrieved_at_k = retrieved_docs[:k]
        
        if not retrieved_at_k:
            return 0.0
        
        relevant = self.relevant_docs.get(query_id, set())
        num_relevant_at_k = sum(1 for doc_id in retrieved_at_k if doc_id in relevant)
        
        return num_relevant_at_k / len(retrieved_at_k)
    
    def recall(self, retrieved_docs, query_id):
        """
        Calculate Recall
        """
        query_id = str(query_id)
        relevant = self.relevant_docs.get(query_id, set())
        
        if not relevant:
            return 0.0
        
        num_relevant_retrieved = sum(1 for doc_id in retrieved_docs if doc_id in relevant)
        
        return num_relevant_retrieved / len(relevant)
    
    def recall_at_k(self, retrieved_docs, query_id, k=10):
        """Calculate Recall@K"""
        query_id = str(query_id)
        retrieved_at_k = retrieved_docs[:k]
        relevant = self.relevant_docs.get(query_id, set())
        
        if not relevant:
            return 0.0
        
        num_relevant_at_k = sum(1 for doc_id in retrieved_at_k if doc_id in relevant)
        
        return num_relevant_at_k / len(relevant)
    
    def average_precision(self, retrieved_docs, query_id):
        """
        Calculate Average Precision for a single query
        """
        query_id = str(query_id)
        relevant = self.relevant_docs.get(query_id, set())
        
        if not relevant:
            return 0.0
        
        num_relevant_so_far = 0
        sum_precisions = 0.0
        
        for i, doc_id in enumerate(retrieved_docs):
            if doc_id in relevant:
                num_relevant_so_far += 1
                precision_at_i = num_relevant_so_far / (i + 1)
                sum_precisions += precision_at_i
        
        if num_relevant_so_far == 0:
            return 0.0
        
        return sum_precisions / len(relevant)
    
    def mean_average_precision(self, results_dict):
        """
        Calculate MAP across multiple queries
        
        Args:
            results_dict: {query_id -> [ordered doc_ids]}
        """
        ap_scores = []
        
        for query_id, retrieved_docs in results_dict.items():
            ap = self.average_precision(retrieved_docs, query_id)
            ap_scores.append(ap)
        
        if not ap_scores:
            return 0.0
        
        return np.mean(ap_scores)
    
    def dcg_at_k(self, retrieved_docs, query_id, k=10):
        """
        Calculate DCG@K
        """
        query_id = str(query_id)
        retrieved_at_k = retrieved_docs[:k]
        
        if not retrieved_at_k:
            return 0.0
        
        dcg = 0.0
        for i, doc_id in enumerate(retrieved_at_k):
            relevance = self.relevance_scores.get(query_id, {}).get(doc_id, 0)
            # DCG formula: rel_1 + sum(rel_i / log2(i+1))
            if i == 0:
                dcg += relevance
            else:
                dcg += relevance / np.log2(i + 1)
        
        return dcg
    
    def ideal_dcg_at_k(self, query_id, k=10):
        """
        Calculate ideal DCG@K (for nDCG normalization)
        """
        query_id = str(query_id)
        relevance_scores = self.relevance_scores.get(query_id, {})
        
        # Sort by relevance descending
        sorted_relevances = sorted(relevance_scores.values(), reverse=True)[:k]
        
        if not sorted_relevances:
            return 0.0
        
        idcg = 0.0
        for i, rel in enumerate(sorted_relevances):
            if i == 0:
                idcg += rel
            else:
                idcg += rel / np.log2(i + 1)
        
        return idcg
    
    def ndcg_at_k(self, retrieved_docs, query_id, k=10):
        """
        Calculate nDCG@K
        """
        dcg = self.dcg_at_k(retrieved_docs, query_id, k)
        idcg = self.ideal_dcg_at_k(query_id, k)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def evaluate(self, results_dict, k_values=[5, 10, 20]):
        """
        Comprehensive evaluation
        
        Args:
            results_dict: {query_id -> [ordered doc_ids]}
            k_values: List of K values for P@K and nDCG@K
        Returns:
            Dict with all metrics
        """
        metrics = {
            'per_query': {},
            'overall': {}
        }
        
        # Per-query metrics
        map_scores = []
        
        for query_id, retrieved_docs in results_dict.items():
            query_metrics = {}
            
            # Precision@K
            for k in k_values:
                query_metrics[f'P@{k}'] = self.precision_at_k(retrieved_docs, query_id, k)
            
            # Recall
            query_metrics['Recall'] = self.recall(retrieved_docs, query_id)
            
            # Recall@K
            for k in k_values:
                query_metrics[f'Recall@{k}'] = self.recall_at_k(retrieved_docs, query_id, k)
            
            # Average Precision
            ap = self.average_precision(retrieved_docs, query_id)
            query_metrics['AP'] = ap
            map_scores.append(ap)
            
            # nDCG@K
            for k in k_values:
                query_metrics[f'nDCG@{k}'] = self.ndcg_at_k(retrieved_docs, query_id, k)
            
            # Number of relevant docs
            query_metrics['num_relevant'] = len(self.relevant_docs.get(str(query_id), set()))
            query_metrics['num_retrieved'] = len(retrieved_docs)
            
            metrics['per_query'][str(query_id)] = query_metrics
        
        # Overall metrics
        metrics['overall']['MAP'] = np.mean(map_scores) if map_scores else 0.0
        
        for k in k_values:
            p_at_k_scores = [m[f'P@{k}'] for m in metrics['per_query'].values()]
            metrics['overall'][f'MeanP@{k}'] = np.mean(p_at_k_scores) if p_at_k_scores else 0.0
        
        recall_scores = [m['Recall'] for m in metrics['per_query'].values()]
        metrics['overall']['MeanRecall'] = np.mean(recall_scores) if recall_scores else 0.0
        
        for k in k_values:
            ndcg_scores = [m[f'nDCG@{k}'] for m in metrics['per_query'].values()]
            metrics['overall'][f'MeannDCG@{k}'] = np.mean(ndcg_scores) if ndcg_scores else 0.0
        
        # Store results
        self.evaluation_results = metrics
        
        return metrics
    
    def compare_models(self, results_dict_list, model_names, k_values=[5, 10, 20]):
        """
        Compare multiple models
        
        Args:
            results_dict_list: List of {query_id -> [doc_ids]} for each model
            model_names: List of model names
        """
        comparison = {}
        
        for name, results in zip(model_names, results_dict_list):
            metrics = self.evaluate(results, k_values)
            comparison[name] = metrics['overall']
        
        return comparison
    
    def generate_report(self, metrics, output_format='text'):
        """Generate evaluation report"""
        if output_format == 'text':
            lines = []
            lines.append("=" * 60)
            lines.append("INFORMATION RETRIEVAL EVALUATION REPORT")
            lines.append("=" * 60)
            lines.append("")
            
            # Overall metrics
            lines.append("OVERALL METRICS:")
            lines.append("-" * 40)
            for metric, value in metrics['overall'].items():
                lines.append(f"  {metric}: {value:.4f}")
            lines.append("")
            
            # Per-query summary
            lines.append(f"PER-QUERY SUMMARY ({len(metrics['per_query'])} queries):")
            lines.append("-" * 40)
            
            # Show top 10 queries by MAP
            sorted_queries = sorted(
                metrics['per_query'].items(),
                key=lambda x: x[1].get('AP', 0),
                reverse=True
            )[:10]
            
            for query_id, q_metrics in sorted_queries:
                lines.append(f"  Query {query_id}:")
                lines.append(f"    AP: {q_metrics.get('AP', 0):.4f}")
                lines.append(f"    P@10: {q_metrics.get('P@10', 0):.4f}")
                lines.append(f"    nDCG@10: {q_metrics.get('nDCG@10', 0):.4f}")
            
            lines.append("")
            lines.append("=" * 60)
            
            return '\n'.join(lines)
        
        elif output_format == 'json':
            import json
            return json.dumps(metrics, indent=2)
        
        else:
            return metrics
    
    def get_stats(self):
        """Get evaluation statistics"""
        return {
            'num_qrels': len(self.qrels),
            'num_queries': len(self.relevant_docs),
            'total_relevant_pairs': sum(len(docs) for docs in self.relevant_docs.values())
        }
    
    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'qrels': self.qrels,
                'evaluation_results': self.evaluation_results
            }, f)
    
    def load(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.qrels = data['qrels']
        self.evaluation_results = data.get('evaluation_results', {})
        self._build_qrels_lookup()
