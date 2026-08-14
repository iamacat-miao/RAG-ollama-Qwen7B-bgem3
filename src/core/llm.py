from typing import Optional, List, Any
from langchain_core.language_models.llms import LLM
from langchain_ollama import ChatOllama
from zhipuai import ZhipuAI
from config import settings


class ZhipuAILM(LLM):
    """自定义智谱AI LLM包装器"""
    
    model: str = settings.ZHIPU_LLM_MODEL
    temperature: float = 0.1
    max_tokens: int = 2000
    api_key: Optional[str] = settings.ZHIPU_API_KEY
    base_url: Optional[str] = settings.ZHIPU_BASE_URL
    
    @property
    def _llm_type(self) -> str:
        return "zhipuai"
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any
    ) -> str:
        if not self.api_key:
            raise ValueError("未配置 ZHIPU_API_KEY")
        
        client = ZhipuAI(api_key=self.api_key, base_url=self.base_url)
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content
    
    @property
    def _identifying_params(self) -> dict:
        return {"model": self.model, "temperature": self.temperature}


def get_llm():
    """获取LLM实例（支持智谱AI和Ollama本地模型）"""
    if settings.MODEL_PROVIDER == "ollama":
        return ChatOllama(
            model=settings.OLLAMA_LLM_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0.1,
        )
    
    return ZhipuAILM()
