"""
技能索引构建模块 - 负责向量化和索引构建
"""

import logging
from typing import List
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class SkillIndexBuilder:
    """技能索引构建模块"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", index_save_path: str = "./skills/vector_index"):
        """
        初始化技能索引构建模块

        Args:
            model_name: 嵌入模型名称
            index_save_path: 索引保存路径
        """
        self.model_name = model_name
        self.index_save_path = index_save_path
        self.embeddings = None
        self.vectorstore = None
        self.setup_embeddings()

    def setup_embeddings(self):
        """初始化嵌入模型"""
        logger.info(f"正在初始化嵌入模型: {self.model_name}")

        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            logger.info("嵌入模型初始化完成")
        except Exception as e:
            logger.error(f"嵌入模型初始化失败: {e}")
            raise

    def build_vector_index(self, chunks: List[Document]) -> FAISS:
        """
        构建向量索引

        Args:
            chunks: 文档块列表

        Returns:
            FAISS向量存储对象
        """
        logger.info("正在构建技能向量索引...")

        if not chunks:
            raise ValueError("技能文档块列表不能为空")

        try:
            # 构建FAISS向量存储
            self.vectorstore = FAISS.from_documents(
                documents=chunks,
                embedding=self.embeddings
            )

            logger.info(f"技能向量索引构建完成，包含 {len(chunks)} 个向量")
            return self.vectorstore

        except Exception as e:
            logger.error(f"构建技能向量索引失败: {e}")
            raise

    def add_skills(self, new_chunks: List[Document]):
        """
        向现有索引添加新技能

        Args:
            new_chunks: 新的技能文档块列表
        """
        if not self.vectorstore:
            raise ValueError("请先构建技能向量索引")

        logger.info(f"正在添加 {len(new_chunks)} 个新技能到索引...")
        try:
            self.vectorstore.add_documents(new_chunks)
            logger.info("新技能添加完成")
        except Exception as e:
            logger.error(f"添加新技能失败: {e}")
            raise

    def save_index(self):
        """
        保存向量索引到配置的路径
        """
        if not self.vectorstore:
            raise ValueError("请先构建技能向量索引")

        try:
            # 确保保存目录存在
            Path(self.index_save_path).mkdir(parents=True, exist_ok=True)

            self.vectorstore.save_local(self.index_save_path)
            logger.info(f"技能向量索引已保存到: {self.index_save_path}")
        except Exception as e:
            logger.error(f"保存技能向量索引失败: {e}")
            raise

    def load_index(self) -> FAISS:
        """
        从配置的路径加载向量索引

        Returns:
            加载的向量存储对象，如果加载失败返回None
        """
        if not self.embeddings:
            self.setup_embeddings()

        if not Path(self.index_save_path).exists():
            logger.info(f"技能索引路径不存在: {self.index_save_path}，将构建新索引")
            return None

        try:
            self.vectorstore = FAISS.load_local(
                self.index_save_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            logger.info(f"技能向量索引已从 {self.index_save_path} 加载")
            return self.vectorstore
        except Exception as e:
            logger.warning(f"加载技能向量索引失败: {e}，将构建新索引")
            return None

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """
        技能相似度搜索

        Args:
            query: 查询文本
            k: 返回结果数量

        Returns:
            相似技能文档列表
        """
        if not self.vectorstore:
            raise ValueError("请先构建或加载技能向量索引")

        try:
            return self.vectorstore.similarity_search(query, k=k)
        except Exception as e:
            logger.error(f"技能相似度搜索失败: {e}")
            return []

    def semantic_search_with_filter(self, query: str, filters: dict = None, k: int = 5) -> List[Document]:
        """
        带元数据过滤的语义搜索

        Args:
            query: 查询文本
            filters: 元数据过滤条件
            k: 返回结果数量

        Returns:
            过滤后的技能文档列表
        """
        if not self.vectorstore:
            raise ValueError("请先构建或加载技能向量索引")

        try:
            if filters:
                # 使用相似度搜索和手动过滤
                docs = self.vectorstore.similarity_search(query, k=k * 3)  # 获取更多结果用于过滤
                filtered_docs = []

                for doc in docs:
                    match = True
                    for key, value in filters.items():
                        if key in doc.metadata:
                            if isinstance(value, list):
                                if doc.metadata[key] not in value:
                                    match = False
                                    break
                            else:
                                if doc.metadata[key] != value:
                                    match = False
                                    break
                        else:
                            match = False
                            break

                    if match:
                        filtered_docs.append(doc)
                        if len(filtered_docs) >= k:
                            break

                return filtered_docs[:k]
            else:
                return self.similarity_search(query, k=k)

        except Exception as e:
            logger.error(f"带过滤的语义搜索失败: {e}")
            return []

    def get_index_stats(self) -> dict:
        """
        获取索引统计信息

        Returns:
            索引统计信息字典
        """
        if not self.vectorstore:
            return {"status": "not_initialized"}

        try:
            # FAISS索引信息
            index = self.vectorstore.index
            if hasattr(index, 'ntotal'):
                total_vectors = index.ntotal
            else:
                total_vectors = len(self.vectorstore.docstore._dict)

            return {
                "status": "initialized",
                "total_vectors": total_vectors,
                "index_path": self.index_save_path,
                "embedding_model": self.model_name,
                "index_exists": Path(self.index_save_path).exists()
            }
        except Exception as e:
            logger.warning(f"获取索引统计信息失败: {e}")
            return {"status": "error", "error": str(e)}

    def delete_skill(self, skill_id: str) -> bool:
        """
        从索引中删除特定技能

        Args:
            skill_id: 技能ID

        Returns:
            是否删除成功
        """
        if not self.vectorstore:
            logger.warning("向量索引未初始化")
            return False

        try:
            # 查找包含该技能的文档
            docs_to_remove = []
            for doc_id, doc in self.vectorstore.docstore._dict.items():
                if doc.metadata.get('skill_id') == skill_id:
                    docs_to_remove.append(doc_id)

            # 从索引中删除
            if docs_to_remove:
                self.vectorstore.delete(docs_to_remove)
                logger.info(f"已从索引中删除技能 {skill_id}，共删除 {len(docs_to_remove)} 个文档块")
                return True
            else:
                logger.warning(f"未找到技能 {skill_id} 的文档")
                return False

        except Exception as e:
            logger.error(f"删除技能失败: {e}")
            return False