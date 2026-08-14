import json
from typing import Optional
from src.core.qa_chain import QAChain
from src.models.database import chat_db


class ChatService:
    """聊天服务"""
    
    @staticmethod
    def chat(
        question: str,
        kb_id: str = "default",
        session_id: Optional[str] = None,
    ) -> dict:
        """
        处理问答请求
        
        Args:
            question: 用户问题
            kb_id: 知识库ID
            session_id: 会话ID，为空则创建新会话
        """
        # 创建或复用会话
        if not session_id:
            session_id = chat_db.create_session()
        
        # 获取会话历史
        history = chat_db.format_history_for_prompt(session_id)
        
        # 构造增强问题（结合历史上下文）
        enhanced_question = question
        if history:
            enhanced_question = f"【历史对话】\n{history}\n\n【当前问题】\n{question}"
        
        # 调用问答链
        qa_chain = QAChain(kb_id)
        result = qa_chain.answer(enhanced_question)
        
        # 保存聊天记录
        chat_db.save_message(
            session_id=session_id,
            kb_id=kb_id,
            question=question,
            answer=result["answer"],
            sources=json.dumps(result["sources"], ensure_ascii=False),
        )
        
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "session_id": session_id,
        }
    
    @staticmethod
    def get_history(session_id: str):
        """获取会话历史"""
        return chat_db.get_session_history(session_id)
    
    @staticmethod
    def list_sessions(kb_id: Optional[str] = None):
        """列会话列表"""
        return chat_db.list_sessions(kb_id)
