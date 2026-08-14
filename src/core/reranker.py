from typing import List

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from config import settings


class Reranker:
    """基于 CrossEncoder 的 Rerank 重排序模型"""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.RERANK_MODEL
        self.enabled = settings.RERANK_ENABLED
        self.threshold = settings.RERANK_THRESHOLD
        self._model = None

    def _load_model(self):
        if self._model is None:
            self._model = CrossEncoder(
                self.model_name,
                max_length=512,
                device="cpu",
            )
        return self._model

    def rerank(self, query: str, docs: List[Document], top_k: int = None) -> List[Document]:
        """
        对候选文档进行重排序

        Args:
            query: 用户问题
            docs: 候选文档列表
            top_k: 返回前 top_k 个

        Returns:
            按相关性排序后的文档列表，metadata 中包含 rerank_score
        """
        if not self.enabled or not docs:
            return docs

        try:
            model = self._load_model()
        except Exception as e:
            print(f"[Reranker] 模型加载失败，跳过重排序: {e}")
            return docs

        top_k = top_k or settings.RERANK_TOP_K

        # 构造 (query, doc) 对
        pairs = [(query, doc.page_content) for doc in docs]

        # 批量计算相关性分数
        scores = model.predict(pairs, batch_size=8, show_progress_bar=False)

        # 把分数写入 metadata
        for doc, score in zip(docs, scores):
            doc.metadata["rerank_score"] = float(score)

        # 按分数降序排序
        sorted_docs = sorted(docs, key=lambda x: x.metadata.get("rerank_score", 0), reverse=True)

        # 阈值过滤：过滤掉低于阈值的
        filtered_docs = [doc for doc in sorted_docs if doc.metadata.get("rerank_score", 0) >= self.threshold]

        # 如果全部过滤掉了，至少保留 top1，避免无结果
        if not filtered_docs and sorted_docs:
            filtered_docs = sorted_docs[:1]

        return filtered_docs[:top_k]
