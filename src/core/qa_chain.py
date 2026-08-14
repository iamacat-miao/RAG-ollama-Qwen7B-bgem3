from typing import List
from langchain_core.documents import Document
from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate
from src.core.llm import get_llm
from src.core.retriever import HybridRetriever
from config import settings


KNOWLEDGE_BASE_PROMPT_TEMPLATE = """你是企业知识库问答助手，请严格基于下方提供的企业内部资料回答用户问题。

要求：
1. 如果参考资料中没有对应信息，直接回复：【知识库中未找到相关内容】
2. 回答必须基于参考资料，不得编造、推测或引用外部知识
3. 回答时清晰引用对应资料来源，格式为：[来源：文件名，第X页]（如果资料中标注了页码）
4. 保持专业、简洁、准确的语气

【参考资料】
{context}

【用户问题】
{question}

请基于以上资料给出专业回答："""


class QAChain:
    """企业知识库问答链"""
    
    def __init__(self, kb_id: str = "default"):
        self.kb_id = kb_id
        self.retriever = HybridRetriever(kb_id)
        self.prompt = PromptTemplate(
            template=KNOWLEDGE_BASE_PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )
        self.chain = None
    
    def answer(self, question: str, chat_history: str = "") -> dict:
        """回答问题"""
        # 获取相关文档
        docs = self.retriever.retrieve(question)
        
        # 组装上下文
        context = self._format_context(docs)
        
        # 构建完整prompt
        prompt = self.prompt.format(context=context, question=question)
        
        # 调用LLM
        llm = get_llm()
        answer = llm.invoke(prompt)
        
        # 兼容不同LLM返回类型：AIMessage 对象或字符串
        if hasattr(answer, "content"):
            answer = answer.content
        elif not isinstance(answer, str):
            answer = str(answer)
        
        return {
            "answer": answer,
            "sources": [self._format_source(doc) for doc in docs],
        }
    
    def _format_context(self, docs: List[Document]) -> str:
        """格式化参考资料，包含页码信息供 LLM 引用"""
        contexts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("filename", "未知来源")
            page = doc.metadata.get("page")
            page_info = f"，第{page}页" if page else ""
            contexts.append(f"[片段{i}] 来源：{source}{page_info}\n{doc.page_content}\n")
        return "\n".join(contexts)
    
    def _format_source(self, doc: Document) -> dict:
        """格式化来源信息，包含完整原文、页码、相似度分数"""
        return {
            "filename": doc.metadata.get("filename", "未知来源"),
            "source": doc.metadata.get("source", ""),
            "page": doc.metadata.get("page"),
            "content": doc.page_content,
            "vector_score": doc.metadata.get("vector_score"),
            "keyword_rank": doc.metadata.get("keyword_rank"),
            "rrf_score": doc.metadata.get("rrf_score"),
            "rerank_score": doc.metadata.get("rerank_score"),
        }
