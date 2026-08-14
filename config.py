import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent

class Settings:
    """应用配置集中管理"""
    
    # 模型提供商: zhipuai 或 ollama
    MODEL_PROVIDER: str = os.getenv("MODEL_PROVIDER", "zhipuai")
    
    # 智谱AI配置
    ZHIPU_API_KEY: str = os.getenv("ZHIPU_API_KEY", "")
    ZHIPU_BASE_URL: str = os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
    ZHIPU_EMBEDDING_MODEL: str = os.getenv("ZHIPU_EMBEDDING_MODEL", "embedding-3")
    ZHIPU_LLM_MODEL: str = os.getenv("ZHIPU_LLM_MODEL", "glm-4.6v")
    
    # Ollama本地模型配置
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_EMBEDDING_MODEL: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "bge-m3:latest")
    OLLAMA_LLM_MODEL: str = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:14b-instruct")
    
    @property
    def EMBEDDING_MODEL(self) -> str:
        if self.MODEL_PROVIDER == "ollama":
            return self.OLLAMA_EMBEDDING_MODEL
        return self.ZHIPU_EMBEDDING_MODEL
    
    @property
    def LLM_MODEL(self) -> str:
        if self.MODEL_PROVIDER == "ollama":
            return self.OLLAMA_LLM_MODEL
        return self.ZHIPU_LLM_MODEL
    
    # 文本分块配置
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "600"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    
    # 检索配置
    RETRIEVE_TOP_K: int = int(os.getenv("RETRIEVE_TOP_K", "5"))
    KEYWORD_TOP_K: int = int(os.getenv("KEYWORD_TOP_K", "5"))
    RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "4"))
    
    # Rerank 重排序配置
    RERANK_ENABLED: bool = os.getenv("RERANK_ENABLED", "true").lower() == "true"
    RERANK_MODEL: str = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
    RERANK_THRESHOLD: float = float(os.getenv("RERANK_THRESHOLD", "-8.0"))
    
    # 路径配置
    UPLOAD_DIR: Path = BASE_DIR / "uploads"
    DATA_DIR: Path = BASE_DIR / "data"
    VECTOR_STORE_DIR: Path = DATA_DIR / "vector_stores"
    DB_PATH: Path = DATA_DIR / "chat_history.db"
    
    # 应用配置
    APP_NAME: str = "企业知识库问答系统"
    APP_VERSION: str = "1.0.0"
    CORS_ORIGINS: list = ["*"]

settings = Settings()

for p in [settings.UPLOAD_DIR, settings.DATA_DIR, settings.VECTOR_STORE_DIR]:
    p.mkdir(parents=True, exist_ok=True)
