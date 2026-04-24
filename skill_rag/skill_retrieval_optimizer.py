"""
技能检索优化模块 - 负责混合检索、重排和过滤
"""

import logging
from typing import List, Dict, Any

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class SkillRetrievalOptimizer:
    """技能检索优化模块"""

    def __init__(self, vectorstore: FAISS, chunks: List[Document]):
        """
        初始化技能检索优化模块

        Args:
            vectorstore: FAISS向量存储
            chunks: 技能文档块列表
        """
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.setup_retrievers()

    def setup_retrievers(self):
        """设置向量检索器和BM25检索器"""
        logger.info("正在设置技能检索器...")

        try:
            # 向量检索器
            self.vector_retriever = self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 10}  # 获取更多结果用于重排
            )

            # BM25检索器
            self.bm25_retriever = BM25Retriever.from_documents(
                self.chunks,
                k=10
            )

            logger.info("技能检索器设置完成")
        except Exception as e:
            logger.error(f"设置技能检索器失败: {e}")
            raise

    def hybrid_search(self, query: str, top_k: int = 5, filters: Dict[str, Any] = None) -> List[Document]:
        """
        混合检索 - 结合向量检索和BM25检索，使用RRF重排

        Args:
            query: 查询文本
            top_k: 返回结果数量
            filters: 元数据过滤条件

        Returns:
            检索到的技能文档列表
        """
        # 分别获取向量检索和BM25检索结果
        try:
            vector_docs = self.vector_retriever.invoke(query)
        except Exception as e:
            logger.warning(f"向量检索失败: {str(e)}")
            vector_docs = []

        try:
            bm25_docs = self.bm25_retriever.invoke(query)
        except Exception as e:
            logger.warning(f"BM25检索失败: {e}")
            bm25_docs = []

        # 使用RRF重排
        reranked_docs = self._rrf_rerank(vector_docs, bm25_docs)

        # 应用元数据过滤
        if filters:
            filtered_docs = self._apply_filters(reranked_docs, filters)
            return filtered_docs[:top_k]

        return reranked_docs[:top_k]

    def semantic_search(self, query: str, top_k: int = 5, filters: Dict[str, Any] = None) -> List[Document]:
        """
        纯向量检索

        Args:
            query: 查询文本
            top_k: 返回结果数量
            filters: 元数据过滤条件

        Returns:
            检索到的技能文档列表
        """
        try:
            docs = self.vector_retriever.invoke(query)
        except Exception as e:
            logger.error(f"语义搜索失败: {e}")
            docs = []

        if filters:
            docs = self._apply_filters(docs, filters)

        return docs[:top_k]

    def keyword_search(self, query: str, top_k: int = 5, filters: Dict[str, Any] = None) -> List[Document]:
        """
        纯关键词检索

        Args:
            query: 查询文本
            top_k: 返回结果数量
            filters: 元数据过滤条件

        Returns:
            检索到的技能文档列表
        """
        try:
            docs = self.bm25_retriever.invoke(query)
        except Exception as e:
            logger.error(f"关键词搜索失败: {e}")
            docs = []

        if filters:
            docs = self._apply_filters(docs, filters)

        return docs[:top_k]

    def advanced_search(self, query: str, search_type: str = "hybrid",
                        top_k: int = 5, filters: Dict[str, Any] = None,
                        weight_vector: float = 0.6, weight_bm25: float = 0.4) -> List[Document]:
        """
        高级搜索 - 支持多种搜索策略和权重调整

        Args:
            query: 查询文本
            search_type: 搜索类型 ('hybrid', 'semantic', 'keyword')
            top_k: 返回结果数量
            filters: 元数据过滤条件
            weight_vector: 向量搜索权重
            weight_bm25: BM25搜索权重

        Returns:
            检索到的技能文档列表
        """
        if search_type == "semantic":
            docs = self.semantic_search(query, top_k * 3)
        elif search_type == "keyword":
            docs = self.keyword_search(query, top_k * 3)
        else:  # hybrid
            vector_docs = self.semantic_search(query, top_k * 3)
            bm25_docs = self.keyword_search(query, top_k * 3)
            docs = self._weighted_fusion_rerank(vector_docs, bm25_docs, weight_vector, weight_bm25)

        if filters:
            docs = self._apply_filters(docs, filters)

        return docs[:top_k]

    def search_by_type(self, skill_type: str, query: str = "", top_k: int = 5) -> List[Document]:
        """
        按技能类型搜索

        Args:
            skill_type: 技能类型
            query: 可选查询文本
            top_k: 返回结果数量

        Returns:
            检索到的技能文档列表
        """
        filters = {"skill_type": skill_type}
        if query:
            return self.hybrid_search(query, top_k, filters)
        else:
            # 如果没有查询文本，返回该类型的所有技能
            all_docs = self._apply_filters(self.chunks, filters)
            return sorted(all_docs,
                         key=lambda x: x.metadata.get('complexity_score', 0),
                         reverse=True)[:top_k]

    def search_by_complexity(self, complexity: str, query: str = "", top_k: int = 5) -> List[Document]:
        """
        按复杂度搜索

        Args:
            complexity: 复杂度级别 ('easy', 'medium', 'hard')
            query: 可选查询文本
            top_k: 返回结果数量

        Returns:
            检索到的技能文档列表
        """
        filters = {"complexity": complexity}
        if query:
            return self.hybrid_search(query, top_k, filters)
        else:
            all_docs = self._apply_filters(self.chunks, filters)
            return all_docs[:top_k]

    def search_by_tag(self, tag: str, query: str = "", top_k: int = 5) -> List[Document]:
        """
        按标签搜索

        Args:
            tag: 标签
            query: 可选查询文本
            top_k: 返回结果数量

        Returns:
            检索到的技能文档列表
        """
        filters = {"tags": [tag]}
        if query:
            return self.hybrid_search(query, top_k, filters)
        else:
            all_docs = self._apply_filters(self.chunks, filters)
            return all_docs[:top_k]

    def _rrf_rerank(self, vector_docs: List[Document], bm25_docs: List[Document], k: int = 60) -> List[Document]:
        """
        使用RRF (Reciprocal Rank Fusion) 算法重排文档

        Args:
            vector_docs: 向量检索结果
            bm25_docs: BM25检索结果
            k: RRF参数，用于平滑排名

        Returns:
            重排后的文档列表
        """
        doc_scores = {}
        doc_objects = {}

        # 计算向量检索结果的RRF分数
        for rank, doc in enumerate(vector_docs):
            # 使用文档内容的哈希作为唯一标识
            doc_id = hash(doc.page_content)
            doc_objects[doc_id] = doc

            # RRF公式: 1 / (k + rank)
            rrf_score = 1.0 / (k + rank + 1)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score

            logger.debug(f"向量检索 - 文档{rank+1}: RRF分数 = {rrf_score:.4f}")

        # 计算BM25检索结果的RRF分数
        for rank, doc in enumerate(bm25_docs):
            doc_id = hash(doc.page_content)
            doc_objects[doc_id] = doc

            rrf_score = 1.0 / (k + rank + 1)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score

            logger.debug(f"BM25检索 - 文档{rank+1}: RRF分数 = {rrf_score:.4f}")

        # 按最终RRF分数排序
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        # 构建最终结果
        reranked_docs = []
        for doc_id, final_score in sorted_docs:
            if doc_id in doc_objects:
                doc = doc_objects[doc_id]
                # 将RRF分数添加到文档元数据中
                doc.metadata['rrf_score'] = final_score
                # 计算复杂度分数（用于排序）
                complexity_score = self._calculate_complexity_score(doc)
                doc.metadata['complexity_score'] = complexity_score
                reranked_docs.append(doc)

        logger.info(f"RRF重排完成: 向量检索{len(vector_docs)}个文档, BM25检索{len(bm25_docs)}个文档, 合并后{len(reranked_docs)}个文档")
        return reranked_docs

    def _weighted_fusion_rerank(self, vector_docs: List[Document], bm25_docs: List[Document],
                                weight_vector: float = 0.6, weight_bm25: float = 0.4) -> List[Document]:
        """
        加权融合重排

        Args:
            vector_docs: 向量检索结果
            bm25_docs: BM25检索结果
            weight_vector: 向量搜索权重
            weight_bm25: BM25搜索权重

        Returns:
            重排后的文档列表
        """
        doc_scores = {}
        doc_objects = {}

        # 计算向量检索结果的分数
        for rank, doc in enumerate(vector_docs):
            doc_id = hash(doc.page_content)
            doc_objects[doc_id] = doc
            # 归一化排名分数
            vector_score = weight_vector * (1.0 / (rank + 1))
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + vector_score

        # 计算BM25检索结果的分数
        for rank, doc in enumerate(bm25_docs):
            doc_id = hash(doc.page_content)
            doc_objects[doc_id] = doc
            bm25_score = weight_bm25 * (1.0 / (rank + 1))
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + bm25_score

        # 按最终分数排序
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        # 构建最终结果
        reranked_docs = []
        for doc_id, final_score in sorted_docs:
            if doc_id in doc_objects:
                doc = doc_objects[doc_id]
                doc.metadata['fusion_score'] = final_score
                reranked_docs.append(doc)

        return reranked_docs

    def _apply_filters(self, docs: List[Document], filters: Dict[str, Any]) -> List[Document]:
        """
        应用元数据过滤

        Args:
            docs: 文档列表
            filters: 过滤条件

        Returns:
            过滤后的文档列表
        """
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

        return filtered_docs

    def _calculate_complexity_score(self, doc: Document) -> float:
        """
        计算技能复杂度分数

        Args:
            doc: 技能文档

        Returns:
            复杂度分数 (0.0-1.0)
        """
        complexity = doc.metadata.get('complexity', 'medium').lower()

        if complexity == 'easy':
            return 0.3
        elif complexity == 'hard':
            return 0.9
        else:  # medium
            return 0.6

    def get_search_stats(self) -> Dict[str, Any]:
        """
        获取检索统计信息

        Returns:
            检索统计信息字典
        """
        return {
            'total_chunks': len(self.chunks),
            'vector_retriever_configured': self.vector_retriever is not None,
            'bm25_retriever_configured': self.bm25_retriever is not None,
            'vectorstore_status': 'initialized' if self.vectorstore else 'not_initialized'
        }