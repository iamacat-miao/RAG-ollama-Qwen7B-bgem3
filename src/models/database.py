import sqlite3
import uuid
from datetime import datetime
from typing import List, Optional
from config import settings


class ChatDatabase:
    """聊天记录数据库"""
    
    def __init__(self):
        self.db_path = settings.DB_PATH
        self._init_db()
    
    def _init_db(self):
        """初始化数据库表"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    kb_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    sources TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()
    
    def create_session(self) -> str:
        """创建新会话"""
        return str(uuid.uuid4())
    
    def save_message(
        self,
        session_id: str,
        kb_id: str,
        question: str,
        answer: str,
        sources: str = ""
    ) -> None:
        """保存聊天记录"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO chat_history (session_id, kb_id, question, answer, sources)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, kb_id, question, answer, sources),
            )
            conn.commit()
    
    def get_session_history(self, session_id: str, limit: int = 20) -> List[dict]:
        """获取会话历史"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                """
                SELECT id, question, answer, created_at
                FROM chat_history
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (session_id, limit),
            )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    
    def format_history_for_prompt(self, session_id: str, limit: int = 5) -> str:
        """将会话历史格式化为prompt上下文"""
        history = self.get_session_history(session_id, limit)
        if not history:
            return ""
        
        parts = []
        for item in reversed(history):
            parts.append(f"用户：{item['question']}")
            parts.append(f"助手：{item['answer']}")
        return "\n".join(parts)
    
    def list_sessions(self, kb_id: Optional[str] = None) -> List[dict]:
        """列出所有会话"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            if kb_id:
                cursor = conn.execute(
                    """
                    SELECT session_id, kb_id, MAX(created_at) as last_time,
                           (SELECT question FROM chat_history h2 
                            WHERE h2.session_id = h1.session_id 
                            ORDER BY created_at DESC LIMIT 1) as last_question
                    FROM chat_history h1
                    WHERE kb_id = ?
                    GROUP BY session_id
                    ORDER BY last_time DESC
                    """,
                    (kb_id,),
                )
            else:
                cursor = conn.execute(
                    """
                    SELECT session_id, kb_id, MAX(created_at) as last_time,
                           (SELECT question FROM chat_history h2 
                            WHERE h2.session_id = h1.session_id 
                            ORDER BY created_at DESC LIMIT 1) as last_question
                    FROM chat_history h1
                    GROUP BY session_id
                    ORDER BY last_time DESC
                    """
                )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]


chat_db = ChatDatabase()
