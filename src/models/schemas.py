from typing import List, Optional
from pydantic import BaseModel


class ChatRequest(BaseModel):
    """聊天请求"""
    question: str
    kb_id: str = "default"
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    """聊天响应"""
    answer: str
    sources: List[dict]
    session_id: str


class DocumentUploadResponse(BaseModel):
    """文档上传响应"""
    kb_id: str
    filename: str
    chunk_count: int
    message: str


class KnowledgeBaseInfo(BaseModel):
    """知识库信息"""
    kb_id: str
    document_count: int


class SessionHistoryItem(BaseModel):
    """会话历史记录项"""
    id: int
    question: str
    answer: str
    created_at: str
