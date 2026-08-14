import gc
import os
import shutil
import time
import weakref
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from src.core.embeddings import get_embedding_model
from config import settings


class VectorStoreManager:
    """向量数据库管理器，支持多知识库隔离"""

    # 按 kb_id 记录所有实例的弱引用，删除知识库前可统一释放连接
    _registry: dict = {}

    def __init__(self, kb_id: str = "default"):
        self.kb_id = kb_id
        self.persist_directory = settings.VECTOR_STORE_DIR / kb_id
        self.embedding = get_embedding_model()
        self.db = None
        VectorStoreManager._registry.setdefault(kb_id, []).append(weakref.ref(self))
    
    def _get_db(self):
        """懒加载向量数据库"""
        if self.db is None:
            self.db = Chroma(
                persist_directory=str(self.persist_directory),
                embedding_function=self.embedding,
            )
        return self.db
    
    def add_documents(self, docs: List[Document]) -> None:
        """添加文档到向量库"""
        if not docs:
            return
        
        db = self._get_db()
        db.add_documents(docs)
        db.persist()
    
    def _close_db(self):
        """释放当前实例的向量库连接"""
        if self.db is not None:
            # 尝试关闭底层 Chroma 客户端，释放文件句柄
            try:
                client = getattr(self.db, "_client", None)
                if client is not None:
                    for method_name in ("close", "stop", "reset"):
                        method = getattr(client, method_name, None)
                        if method:
                            try:
                                method()
                            except Exception:
                                pass
            except Exception:
                pass
            self.db = None

    @classmethod
    def _close_all_db(cls, kb_id: str):
        """关闭指定知识库在所有 VectorStoreManager 实例中的连接"""
        refs = cls._registry.get(kb_id, [])
        for ref in refs:
            instance = ref()
            if instance is not None:
                instance._close_db()

    def _robust_rmtree(self, path, retries=3, delay=0.5):
        """在 Windows 下尝试释放句柄后删除目录"""
        for attempt in range(retries):
            gc.collect()
            try:
                shutil.rmtree(path)
                return True
            except PermissionError:
                if attempt < retries - 1:
                    time.sleep(delay)
                else:
                    raise
        return False

    @staticmethod
    def _deleted_marker(path) -> Path:
        """知识库删除标记文件"""
        return path / ".deleted"

    @classmethod
    def _mark_deleted(cls, path):
        """创建删除标记，让 list_knowledge_bases 不再显示"""
        try:
            cls._deleted_marker(path).write_text("", encoding="utf-8")
        except Exception as e:
            print(f"[VectorStoreManager] 创建删除标记失败: {e}")

    def create_from_documents(self, docs: List[Document]) -> None:
        """从文档创建新的向量库"""
        if not docs:
            raise ValueError("文档不能为空")
        
        # 清空旧数据
        if self.persist_directory.exists():
            # 如果之前被逻辑删除，先移除标记
            marker = VectorStoreManager._deleted_marker(self.persist_directory)
            if marker.exists():
                try:
                    marker.unlink()
                except Exception:
                    pass
            self._close_db()
            VectorStoreManager._close_all_db(self.kb_id)
            try:
                self._robust_rmtree(self.persist_directory)
            except OSError:
                # 旧目录仍被占用，重命名后继续使用原路径创建新库
                timestamp = str(int(time.time()))
                fallback = self.persist_directory.with_name(f"{self.kb_id}.__deleted__.{timestamp}")
                try:
                    self.persist_directory.rename(fallback)
                except OSError as e:
                    raise RuntimeError(f"无法清理旧知识库目录: {e}")
        
        self.db = Chroma.from_documents(
            documents=docs,
            embedding=self.embedding,
            persist_directory=str(self.persist_directory),
        )
        self.db.persist()
    
    def similarity_search(self, query: str, k: int = None) -> List[Document]:
        """向量相似度检索"""
        k = k or settings.RETRIEVE_TOP_K
        db = self._get_db()
        return db.similarity_search(query, k=k)
    
    def similarity_search_with_score(self, query: str, k: int = None) -> List[tuple]:
        """向量相似度检索，同时返回相似度分数"""
        k = k or settings.RETRIEVE_TOP_K
        db = self._get_db()
        return db.similarity_search_with_score(query, k=k)
    
    def get_collection_count(self) -> int:
        """获取向量库中文档数量"""
        db = self._get_db()
        return db._collection.count()
    
    def get_all_documents(self) -> List[Document]:
        """获取向量库中所有文档（用于构建全库 BM25 索引）"""
        db = self._get_db()
        result = db._collection.get()
        docs = []
        for i in range(len(result["ids"])):
            docs.append(Document(
                page_content=result["documents"][i],
                metadata=result["metadatas"][i] or {},
            ))
        return docs
    
    def list_knowledge_bases(self) -> List[str]:
        """列出所有知识库（跳过带删除标记的目录）"""
        if not settings.VECTOR_STORE_DIR.exists():
            return []
        return [
            d.name for d in settings.VECTOR_STORE_DIR.iterdir()
            if d.is_dir() and not self._deleted_marker(d).exists()
        ]

    @classmethod
    def cleanup_deleted_knowledge_bases(cls):
        """启动时清理上次未能物理删除的残留目录"""
        if not settings.VECTOR_STORE_DIR.exists():
            return
        for item in settings.VECTOR_STORE_DIR.iterdir():
            if not item.is_dir():
                continue
            if cls._deleted_marker(item).exists() or ".__deleted__." in item.name:
                try:
                    shutil.rmtree(item)
                    print(f"[VectorStoreManager] 已清理残留目录: {item}")
                except Exception as e:
                    print(f"[VectorStoreManager] 残留目录清理失败: {item}, {e}")
    
    def delete_knowledge_base(self) -> bool:
        """删除当前知识库"""
        if not self.persist_directory.exists():
            return False

        # 1. 先通过 Chroma 接口删除集合数据，保证数据层面已清空
        try:
            db = self._get_db()
            db.delete_collection()
        except Exception as e:
            print(f"[VectorStoreManager] 删除集合失败: {e}")

        # 2. 释放所有可能持有该知识库文件锁的连接
        self._close_db()
        VectorStoreManager._close_all_db(self.kb_id)
        gc.collect()
        time.sleep(0.3)

        # 3. 尝试直接删除目录
        try:
            self._robust_rmtree(self.persist_directory)
            return True
        except OSError:
            pass

        # 4. 直接删除失败则重命名，使原知识库从列表中消失
        timestamp = str(int(time.time()))
        fallback = self.persist_directory.with_name(f"{self.kb_id}.__deleted__.{timestamp}")
        try:
            self.persist_directory.rename(fallback)
            try:
                self._robust_rmtree(fallback)
            except OSError as e:
                print(f"[VectorStoreManager] 清理残留目录失败: {e}")
            return True
        except OSError:
            pass

        # 5. 连重命名都被锁，创建删除标记，逻辑上视为已删除
        self._mark_deleted(self.persist_directory)
        return True
