import shutil
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from src.core.loader import load_document, SUPPORTED_EXTENSIONS
from src.core.splitter import split_documents, TextSplitStrategy
from src.core.vectorstore import VectorStoreManager
from config import settings


class DocumentService:
    """文档服务：处理上传、解析、分块、入库"""
    
    @staticmethod
    def validate_file(file_path: str) -> bool:
        """验证文件格式"""
        return Path(file_path).suffix.lower() in SUPPORTED_EXTENSIONS
    
    @staticmethod
    def save_uploaded_file(file_content: bytes, filename: str, kb_id: str = "default") -> str:
        """保存上传的文件"""
        kb_upload_dir = settings.UPLOAD_DIR / kb_id
        kb_upload_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = kb_upload_dir / filename
        with open(file_path, "wb") as f:
            f.write(file_content)
        return str(file_path)
    
    @classmethod
    def process_document(
        cls,
        file_path: str,
        kb_id: str = "default",
        strategy: str = TextSplitStrategy.RECURSIVE,
    ) -> int:
        """
        处理文档：加载 -> 分块 -> 向量化入库
        
        Returns:
            分块数量
        """
        # 1. 加载文档
        docs = load_document(file_path)

        # 检查是否成功提取到文本
        non_empty_docs = [d for d in docs if d.page_content and d.page_content.strip()]
        if not non_empty_docs:
            raise ValueError("未能从文档中提取到有效文本，可能是扫描版/图片版 PDF，请先 OCR 或转换成文本格式")

        docs = non_empty_docs

        # 2. 文本分块
        chunks = split_documents(docs, strategy=strategy)
        
        if not chunks:
            return 0
        
        # 3. 存入向量库
        vector_store = VectorStoreManager(kb_id)
        vector_store.add_documents(chunks)
        
        return len(chunks)
    
    @staticmethod
    def list_uploaded_files(kb_id: str = "default") -> List[str]:
        """列出已上传的文件"""
        kb_upload_dir = settings.UPLOAD_DIR / kb_id
        if not kb_upload_dir.exists():
            return []
        return [f.name for f in kb_upload_dir.iterdir() if f.is_file()]
    
    @staticmethod
    def clear_knowledge_base(kb_id: str = "default") -> bool:
        """清空知识库"""
        # 删除向量库
        vector_store = VectorStoreManager(kb_id)
        deleted = vector_store.delete_knowledge_base()
        if not deleted:
            raise RuntimeError(f"知识库 {kb_id} 删除失败，可能是向量库文件被占用")
        
        # 删除上传文件
        kb_upload_dir = settings.UPLOAD_DIR / kb_id
        if kb_upload_dir.exists():
            shutil.rmtree(kb_upload_dir)
        
        return True
