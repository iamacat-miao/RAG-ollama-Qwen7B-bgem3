import os
import re
from typing import List
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_community.document_loaders.word_document import UnstructuredWordDocumentLoader

try:
    from langchain_community.document_loaders import PyMuPDFLoader
    _PYMUPDF_AVAILABLE = True
except Exception:
    _PYMUPDF_AVAILABLE = False


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".doc"}


def is_mostly_chinese(text: str, threshold: float = 0.05) -> bool:
    """
    判断文本是否主要为中文
    
    Args:
        text: 文本内容
        threshold: 中文字符占比阈值，默认 0.3
    
    Returns:
        True 表示中文占比达到阈值
    """
    if not text or not text.strip():
        return False
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    total_chars = len(text.strip())
    return chinese_chars / total_chars >= threshold


def load_document(file_path: str) -> List[Document]:
    """
    加载多种格式文档
    
    支持: txt, md, pdf, docx, doc
    """
    path = Path(file_path)
    ext = path.suffix.lower()
    
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"不支持的文件格式: {ext}，仅支持 {SUPPORTED_EXTENSIONS}")
    
    if ext in (".txt", ".md"):
        loader = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True)
    elif ext == ".pdf":
        # 优先使用 PyMuPDF，对中文/复杂 PDF 的文本提取效果更好
        if _PYMUPDF_AVAILABLE:
            loader = PyMuPDFLoader(str(path))
        else:
            loader = PyPDFLoader(str(path))
    elif ext in (".docx", ".doc"):
        loader = UnstructuredWordDocumentLoader(str(path))
    else:
        raise ValueError(f"未实现该格式的加载器: {ext}")
    
    docs = loader.load()
    
    # 添加元数据，PDF 保留页码（转为 1-based）
    for i, doc in enumerate(docs):
        doc.metadata.update({
            "source": str(path),
            "filename": path.name,
            "extension": ext,
        })
        if ext == ".pdf":
            # PyPDFLoader 默认 page 从 0 开始，展示时转为 1-based
            page = doc.metadata.get("page")
            if page is not None:
                doc.metadata["page"] = int(page) + 1
        else:
            doc.metadata.setdefault("page", None)
    
    return docs


def load_directory(dir_path: str) -> List[Document]:
    """加载目录下所有支持的文档"""
    all_docs = []
    for file in Path(dir_path).rglob("*"):
        if file.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                docs = load_document(str(file))
                all_docs.extend(docs)
            except Exception as e:
                print(f"加载文件失败 {file}: {e}")
    return all_docs
