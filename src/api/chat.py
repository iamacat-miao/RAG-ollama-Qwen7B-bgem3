from fastapi import APIRouter, HTTPException
from src.models.schemas import ChatRequest, ChatResponse
from src.services.chat_service import ChatService


router = APIRouter(prefix="/chat", tags=["问答"])


@router.post("/ask", response_model=ChatResponse)
async def ask_question(request: ChatRequest):
    """提问接口"""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    
    try:
        result = ChatService.chat(
            question=request.question,
            kb_id=request.kb_id,
            session_id=request.session_id,
        )
        return ChatResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"问答失败: {str(e)}")
