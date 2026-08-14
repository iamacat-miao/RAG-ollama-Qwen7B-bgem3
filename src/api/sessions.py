from fastapi import APIRouter, HTTPException
from src.models.database import chat_db


router = APIRouter(prefix="/sessions", tags=["会话管理"])


@router.post("/new")
async def create_session():
    """创建新会话"""
    session_id = chat_db.create_session()
    return {"session_id": session_id}


@router.get("/{session_id}/history")
async def get_session_history(session_id: str):
    """获取会话历史"""
    history = chat_db.get_session_history(session_id)
    return {"session_id": session_id, "history": history}


@router.get("/")
async def list_sessions(kb_id: str = None):
    """列出会话列表"""
    sessions = chat_db.list_sessions(kb_id)
    return {"sessions": sessions}
