from typing import List
from collections import defaultdict
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from src.core.vectorstore import VectorStoreManager
from src.core.reranker import Reranker
from config import settings


class HybridRetriever:
    """混合检索器：全库向量检索 + 全库BM25关键词检索 + RRF融合重排序"""
    
    def __init__(self, kb_id: str = "default"):
        self.vector_store = VectorStoreManager(kb_id)
        self.bm25_retriever = None
        self.reranker = Reranker()
        self._init_bm25()
    
    def _init_bm25(self):
        """基于全库文档构建 BM25 索引"""
        docs = self.vector_store.get_all_documents()
        if len(docs) >= 2:
            self.bm25_retriever = BM25Retriever.from_documents(
                docs, k=min(settings.KEYWORD_TOP_K, len(docs))
            )
    
    def _vector_search(self, query: str, k: int = None) -> List[Document]:
        """全库向量语义检索，同时把相似度分数写入 metadata"""
        results = self.vector_store.similarity_search_with_score(
            query, k=k or settings.RETRIEVE_TOP_K
        )
        docs = []
        for doc, score in results:
            # Chroma 返回的是 L2 距离，越小越相似；转换为 0~1 的相似度分数
            doc.metadata["vector_score"] = float(score)
            docs.append(doc)
        return docs
    
    def _keyword_search(self, query: str, k: int = None) -> List[Document]:
        """全库 BM25 关键词检索，把排名写入 metadata"""
        if self.bm25_retriever is None:
            return []
        
        self.bm25_retriever.k = min(k or settings.KEYWORD_TOP_K, len(self.bm25_retriever.docs))
        results = self.bm25_retriever.invoke(query)
        for rank, doc in enumerate(results, 1):
            doc.metadata["keyword_rank"] = rank
        return results
    
    def _reciprocal_rank_fusion(self, vector_results: List[Document], keyword_results: List[Document], k: int = 60) -> List[Document]:
        """
        RRF 重排序融合
        对向量检索和关键词检索的结果进行融合排序，并把 RRF 分数写入 metadata
        """
        scores = defaultdict(float)
        doc_map = {}

        for rank, doc in enumerate(vector_results):
            # 优先使用chunk_id，没有就 source + 片段哈希
            doc_id = doc.metadata.get("chunk_id", f"{doc.metadata.get('source','')}_{doc.page_content[:80]}")
            scores[doc_id] += 1.0 / (k + rank + 1)
            doc_map[doc_id] = doc

        for rank, doc in enumerate(keyword_results):
            doc_id = doc.metadata.get("chunk_id", f"{doc.metadata.get('source','')}_{doc.page_content[:80]}")
            scores[doc_id] += 1.0 / (k + rank + 1)
            doc_map[doc_id] = doc

        # 按分数排序
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        final_docs = []
        for doc_id, rrf_score in sorted_results[:settings.RERANK_TOP_K]:
            doc = doc_map[doc_id]
            doc.metadata["rrf_score"] = float(rrf_score)
            final_docs.append(doc)
        return final_docs

    
    def retrieve(self, query: str) -> List[Document]:
        """
        混合检索主入口

        1. 全库向量检索召回更多候选
        2. 全库BM25关键词检索召回更多候选
        3. 用RRF融合两种结果
        4. 用Rerank模型对候选进行二次精排，返回最相关的topK
        """
        # 1. 全库向量检索：召回较多候选供 Rerank 精排
        candidate_k = max(settings.RETRIEVE_TOP_K * 2, 10)
        vector_results = self._vector_search(query, k=candidate_k)

        # 2. 全库BM25关键词检索
        keyword_results = self._keyword_search(query, k=candidate_k)

        # 3. RRF融合重排序，取更多候选给 Rerank
        fused_chunks = self._reciprocal_rank_fusion(vector_results, keyword_results)

        # 4. Rerank 模型精排，过滤噪声
        final_chunks = self.reranker.rerank(query, fused_chunks, top_k=settings.RERANK_TOP_K)

        # ==========在这里加调试打印==========
        print("==========检索返回的本地chunk列表==========")
        for idx, chunk in enumerate(final_chunks):
            source = chunk.metadata.get("source", "unknown")
            score = chunk.metadata.get("rerank_score", "N/A")
            print(f"chunk{idx}: source={source}, rerank_score={score}")
            print(f"content: {chunk.page_content[:200]}...\n")
        print("========================================")
        # ====================================

        return final_chunks

