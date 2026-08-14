from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from config import settings


def get_embedding_model():
    """获取Embedding模型（支持智谱AI和Ollama本地模型）"""
    if settings.MODEL_PROVIDER == "ollama":
        return OllamaEmbeddings(
            model=settings.OLLAMA_EMBEDDING_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
        )
    
    if not settings.ZHIPU_API_KEY:
        raise ValueError("未配置 ZHIPU_API_KEY，请在 .env 文件中设置")
    
    return ZhipuAIEmbeddings(
        model=settings.ZHIPU_EMBEDDING_MODEL,
        api_key=settings.ZHIPU_API_KEY,
    )
