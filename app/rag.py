"""""import torch

if "weights_only" not in torch.load.__code__.co_varnames:
    old_load = torch.load

    def safe_load(*args, **kwargs):
        kwargs.pop("weights_only", None)
        return old_load(*args, **kwargs)

    torch.load = safe_load
# ----------------------------------
import os
import pickle
import faiss
from sentence_transformers import SentenceTransformer


class RAGRetriever:
    def __init__(self,
                 embed_model_name="BAAI/bge-m3",
                 index_dir="knowledge",
                 top_k=3):

        print("🔍 [Init] Load embedding model...")
        self.embedder = SentenceTransformer(embed_model_name)

        # Đường dẫn index và metadata
        self.index_path = os.path.join(index_dir, "rag_index.faiss")
        self.meta_path = os.path.join(index_dir, "rag_knowledge.pkl")

        if not os.path.exists(self.index_path) or not os.path.exists(self.meta_path):
            raise RuntimeError("❌ Không tìm thấy FAISS index hoặc metadata. Hãy chạy build_index trước.")

        print("📦 [Init] Load FAISS index & metadata...")
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, "rb") as f:
            self.metadata = pickle.load(f)

        self.top_k = top_k

    def query_rag(self, user_question: str) -> str:
        print(f"🔍 [Search] Tìm context cho câu hỏi: {user_question}")

        # Tạo embedding cho câu hỏi
        query_embed = self.embedder.encode(user_question, convert_to_numpy=True, normalize_embeddings=True)
        D, I = self.index.search(query_embed.reshape(1, -1), self.top_k)

        seen_answers = set()
        answers = []

        for score, idx in zip(D[0], I[0]):
            if 0 <= idx < len(self.metadata["chunks"]):
                content = self.metadata["chunks"][idx].strip()

                # Tách phần câu trả lời
                if "?" in content:
                    answer_part = content.split("?", 1)[1].strip()
                elif ":" in content:
                    answer_part = content.split(":", 1)[1].strip()
                else:
                    answer_part = content

                # Tránh trùng lặp
                if answer_part and answer_part not in seen_answers:
                    seen_answers.add(answer_part)
                    answers.append(answer_part)

        # Gộp lại thành 1 đoạn trả lời hoàn chỉnh
        answer = " ".join(answers)
        if answer and not answer.endswith('.'):
            answer += '.'

        if not answer:
            answer = "Xin lỗi, tôi chưa có thông tin cho câu hỏi này."

        return answer
    def rerank_contexts(self, question: str, contexts: list) -> list:

        model = SentenceTransformer("BAAI/bge-reranker-v2-m3")
        question_embed = self.embedder.encode(question, convert_to_numpy=True, normalize_embeddings=True)
        context_embeds = self.embedder.encode(contexts, convert_to_numpy=True, normalize_embeddings=True)

        scores = (context_embeds @ question_embed.T).flatten()
        ranked_contexts = [context for _, context in sorted(zip(scores, contexts), reverse=True)]

        return ranked_contexts

# Khởi tạo retriever toàn cục
retriever = RAGRetriever(
    embed_model_name="BAAI/bge-m3",
    index_dir="knowledge",
    top_k=1
)


def query_rag(question: str) -> str:

    return retriever.query_rag(question)
"""""
"""
Enhanced RAG System with Clean Architecture
Cải tiến: Modular design, better error handling, caching, logging
"""

import os
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

import torch
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class RAGConfig:
    """Cấu hình tập trung cho RAG system"""
    embed_model_name: str = "BAAI/bge-m3"
    rerank_model_name: str = "BAAI/bge-reranker-v2-m3"
    index_dir: str = "knowledge"
    index_filename: str = "rag_index.faiss"
    metadata_filename: str = "rag_knowledge.pkl"
    top_k: int = 3
    similarity_threshold: float = 0.5
    max_context_length: int = 2000
    use_reranking: bool = False
    cache_embeddings: bool = True
    log_level: str = "INFO"


# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Thiết lập logger với format đẹp"""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(message)s',
            datefmt='%H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


# ============================================================================
# PYTORCH COMPATIBILITY FIX
# ============================================================================

def patch_torch_load():
    """Vá lỗi weights_only cho PyTorch cũ"""
    if "weights_only" not in torch.load.__code__.co_varnames:
        old_load = torch.load
        def safe_load(*args, **kwargs):
            kwargs.pop("weights_only", None)
            return old_load(*args, **kwargs)
        torch.load = safe_load

patch_torch_load()


# ============================================================================
# EMBEDDING MANAGER
# ============================================================================

class EmbeddingManager:
    """Quản lý các model embedding với caching"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.logger = setup_logger("EmbeddingManager", config.log_level)
        self._embed_model = None
        self._rerank_model = None
        self._embedding_cache = {} if config.cache_embeddings else None
    
    @property
    def embed_model(self) -> SentenceTransformer:
        """Lazy load embedding model"""
        if self._embed_model is None:
            self.logger.info(f"Loading embedding model: {self.config.embed_model_name}")
            self._embed_model = SentenceTransformer(self.config.embed_model_name)
        return self._embed_model
    
    @property
    def rerank_model(self) -> SentenceTransformer:
        """Lazy load reranking model"""
        if self._rerank_model is None and self.config.use_reranking:
            self.logger.info(f"Loading reranking model: {self.config.rerank_model_name}")
            self._rerank_model = SentenceTransformer(self.config.rerank_model_name)
        return self._rerank_model
    
    def encode(self, text: str, use_cache: bool = True) -> np.ndarray:
        """Encode text với optional caching"""
        if use_cache and self._embedding_cache is not None:
            if text in self._embedding_cache:
                return self._embedding_cache[text]
        
        embedding = self.embed_model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        if use_cache and self._embedding_cache is not None:
            self._embedding_cache[text] = embedding
        
        return embedding
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """Encode nhiều texts cùng lúc"""
        return self.embed_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=32
        )


# ============================================================================
# INDEX MANAGER
# ============================================================================

class IndexManager:
    """Quản lý FAISS index và metadata"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.logger = setup_logger("IndexManager", config.log_level)
        self.index_path = Path(config.index_dir) / config.index_filename
        self.meta_path = Path(config.index_dir) / config.metadata_filename
        
        self.index: Optional[faiss.Index] = None
        self.metadata: Optional[Dict] = None
    
    def load(self):
        """Load index và metadata từ disk"""
        if not self.index_path.exists():
            raise FileNotFoundError(f"Index not found: {self.index_path}")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Metadata not found: {self.meta_path}")
        
        self.logger.info(f"Loading FAISS index from {self.index_path}")
        self.index = faiss.read_index(str(self.index_path))
        
        self.logger.info(f"Loading metadata from {self.meta_path}")
        with open(self.meta_path, "rb") as f:
            self.metadata = pickle.load(f)
        
        self.logger.info(f"✓ Loaded {self.index.ntotal} vectors")
    
    def search(self, query_vector: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Tìm kiếm k nearest neighbors"""
        if self.index is None:
            raise RuntimeError("Index not loaded. Call load() first.")
        
        query_vector = query_vector.reshape(1, -1).astype('float32')
        distances, indices = self.index.search(query_vector, k)
        return distances[0], indices[0]
    
    def get_chunk(self, idx: int) -> Optional[str]:
        """Lấy chunk text theo index"""
        if self.metadata is None or idx < 0 or idx >= len(self.metadata.get("chunks", [])):
            return None
        return self.metadata["chunks"][idx]
    
    def get_metadata_for_chunk(self, idx: int) -> Optional[Dict]:
        """Lấy metadata cho chunk (source, page, etc.)"""
        if self.metadata is None:
            return None
        
        sources = self.metadata.get("sources", [])
        if idx < len(sources):
            return {"source": sources[idx]}
        return None


# ============================================================================
# CONTEXT PROCESSOR
# ============================================================================

class ContextProcessor:
    """Xử lý và tối ưu contexts trả về"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.logger = setup_logger("ContextProcessor", config.log_level)
    
    def extract_answer(self, content: str) -> str:
        """Trích xuất phần answer từ QA pair"""
        content = content.strip()
        
        # Tách theo dấu ?
        if "?" in content:
            return content.split("?", 1)[1].strip()
        
        # Tách theo dấu :
        if ":" in content:
            return content.split(":", 1)[1].strip()
        
        return content
    
    def deduplicate(self, texts: List[str]) -> List[str]:
        """Loại bỏ duplicate contexts"""
        seen = set()
        unique = []
        
        for text in texts:
            normalized = text.lower().strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                unique.append(text)
        
        return unique
    
    def format_context(self, contexts: List[str]) -> str:
        """Format contexts thành string output"""
        if not contexts:
            return "Xin lỗi, tôi chưa có thông tin cho câu hỏi này."
        
        # Gộp contexts
        answer = " ".join(contexts)
        
        # Đảm bảo kết thúc bằng dấu chấm
        if answer and not answer.endswith('.'):
            answer += '.'
        
        # Giới hạn độ dài
        if len(answer) > self.config.max_context_length:
            answer = answer[:self.config.max_context_length].rsplit('.', 1)[0] + '.'
        
        return answer
    
    def rerank(self, query: str, contexts: List[str], 
               embedding_manager: EmbeddingManager) -> List[str]:
        """Rerank contexts theo relevance score"""
        if not contexts or not self.config.use_reranking:
            return contexts
        
        self.logger.info(f"Reranking {len(contexts)} contexts")
        
        query_embed = embedding_manager.encode(query, use_cache=False)
        context_embeds = embedding_manager.encode_batch(contexts)
        
        # Tính similarity scores
        scores = context_embeds @ query_embed.T
        
        # Sort theo scores giảm dần
        ranked_indices = np.argsort(scores)[::-1]
        ranked_contexts = [contexts[i] for i in ranked_indices]
        
        return ranked_contexts


# ============================================================================
# MAIN RAG RETRIEVER
# ============================================================================

class RAGRetriever:
    """
    RAG Retriever với kiến trúc modular và clean code
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        """
        Args:
            config: RAGConfig object hoặc None để dùng default
        """
        self.config = config or RAGConfig()
        self.logger = setup_logger("RAGRetriever", self.config.log_level)
        
        # Initialize components
        self.embedding_manager = EmbeddingManager(self.config)
        self.index_manager = IndexManager(self.config)
        self.context_processor = ContextProcessor(self.config)
        
        # Load index
        self.logger.info("Initializing RAG Retriever...")
        self.index_manager.load()
        self.logger.info("✓ RAG Retriever ready!")
    
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, any]]:
        """
        Retrieve relevant contexts cho query
        
        Returns:
            List of dicts với keys: text, score, metadata
        """
        k = top_k or self.config.top_k
        
        self.logger.info(f"Retrieving top-{k} contexts for: {query[:50]}...")
        
        # Encode query
        query_embed = self.embedding_manager.encode(query)
        
        # Search in index
        distances, indices = self.index_manager.search(query_embed, k)
        
        # Collect results
        results = []
        for score, idx in zip(distances, indices):
            if idx < 0:  # Invalid index
                continue
            
            chunk = self.index_manager.get_chunk(idx)
            if chunk is None:
                continue
            
            # Filter by similarity threshold
            if score < self.config.similarity_threshold:
                continue
            
            metadata = self.index_manager.get_metadata_for_chunk(idx)
            
            results.append({
                "text": chunk,
                "score": float(score),
                "index": int(idx),
                "metadata": metadata or {}
            })
        
        self.logger.info(f"Found {len(results)} relevant contexts")
        return results
    
    def query(self, question: str, top_k: Optional[int] = None) -> str:
        """
        Query RAG system và trả về câu trả lời
        
        Args:
            question: Câu hỏi của user
            top_k: Số lượng contexts cần lấy
        
        Returns:
            Câu trả lời được format
        """
        # Retrieve contexts
        results = self.retrieve(question, top_k)
        
        if not results:
            return "Xin lỗi, tôi chưa có thông tin cho câu hỏi này."
        
        # Extract answers
        contexts = [self.context_processor.extract_answer(r["text"]) for r in results]
        
        # Deduplicate
        contexts = self.context_processor.deduplicate(contexts)
        
        # Rerank if enabled
        if self.config.use_reranking and len(contexts) > 1:
            contexts = self.context_processor.rerank(
                question, contexts, self.embedding_manager
            )
        
        # Format final answer
        answer = self.context_processor.format_context(contexts)
        
        return answer
    
    def query_with_sources(self, question: str, top_k: Optional[int] = None) -> Dict[str, any]:
        """
        Query với cả sources/citations
        
        Returns:
            Dict với keys: answer, sources, contexts
        """
        results = self.retrieve(question, top_k)
        
        if not results:
            return {
                "answer": "Xin lỗi, tôi chưa có thông tin cho câu hỏi này.",
                "sources": [],
                "contexts": []
            }
        
        # Process contexts
        contexts = [self.context_processor.extract_answer(r["text"]) for r in results]
        contexts = self.context_processor.deduplicate(contexts)
        
        if self.config.use_reranking:
            contexts = self.context_processor.rerank(
                question, contexts, self.embedding_manager
            )
        
        # Extract sources
        sources = []
        for r in results:
            source = r.get("metadata", {}).get("source")
            if source and source not in sources:
                sources.append(source)
        
        answer = self.context_processor.format_context(contexts)
        
        return {
            "answer": answer,
            "sources": sources,
            "contexts": contexts,
            "scores": [r["score"] for r in results]
        }


# ============================================================================
# GLOBAL INSTANCE & HELPER FUNCTIONS
# ============================================================================

# Global retriever instance
_global_retriever: Optional[RAGRetriever] = None


def get_retriever(config: Optional[RAGConfig] = None) -> RAGRetriever:
    """Get or create global retriever instance"""
    global _global_retriever
    
    if _global_retriever is None:
        _global_retriever = RAGRetriever(config)
    
    return _global_retriever


def query_rag(question: str, top_k: int = 3) -> str:
    """
    Convenience function để query RAG
    
    Args:
        question: Câu hỏi
        top_k: Số contexts cần lấy
    
    Returns:
        Câu trả lời
    """
    retriever = get_retriever()
    return retriever.query(question, top_k)


# ============================================================================
# AUTO-INITIALIZE GLOBAL RETRIEVER
# ============================================================================

# Tự động khởi tạo retriever với config mặc định khi import module
try:
    _global_retriever = RAGRetriever(RAGConfig(
        embed_model_name="BAAI/bge-m3",
        top_k=3,
        use_reranking=False,
        similarity_threshold=0.5,
        log_level="INFO"
    ))
    print("✓ RAG System initialized and ready to use!")
except Exception as e:
    print(f"⚠ Warning: Could not initialize RAG system: {e}")
    _global_retriever = None