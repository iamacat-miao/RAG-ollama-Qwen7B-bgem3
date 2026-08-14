from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    CharacterTextSplitter,
)
from config import settings


class TextSplitStrategy:
    """文本分块策略枚举"""
    RECURSIVE = "recursive"
    MARKDOWN = "markdown"
    CHARACTER = "character"


def split_documents(
    docs: List[Document],
    strategy: str = TextSplitStrategy.RECURSIVE,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[Document]:
    """
    多策略文本分块
    
    Args:
        docs: 原始文档列表
        strategy: 分块策略
        chunk_size: 块大小
        chunk_overlap: 块重叠大小
    """
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
    
    if strategy == TextSplitStrategy.RECURSIVE:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],
            length_function=len,
        )
        return splitter.split_documents(docs)
    
    elif strategy == TextSplitStrategy.MARKDOWN:
        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
        
        # MarkdownHeaderTextSplitter 使用 split_text 而非 split_documents
        result_docs = []
        for doc in docs:
            chunks = splitter.split_text(doc.page_content)
            for chunk in chunks:
                chunk.metadata.update(doc.metadata)
            result_docs.extend(chunks)
        return result_docs
    
    elif strategy == TextSplitStrategy.CHARACTER:
        splitter = CharacterTextSplitter(
            separator="\n\n",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        return splitter.split_documents(docs)
    
    else:
        raise ValueError(f"未知的分块策略: {strategy}")
