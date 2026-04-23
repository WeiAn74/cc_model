"""
技能检索系统主类 - 集成所有组件并提供统一API
"""

import os
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from .config import SkillRAGConfig, DEFAULT_CONFIG
from .skill_data_preparation import SkillDataPreparation, SkillMetadata
from .skill_index_builder import SkillIndexBuilder
from .skill_retrieval_optimizer import SkillRetrievalOptimizer
from .skill_generation_integrator import SkillGenerationIntegrator
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class SkillRAGSystem:
    """技能RAG系统主类"""

    def __init__(self, config: SkillRAGConfig = None):
        """
        初始化技能RAG系统

        Args:
            config: 技能RAG系统配置，默认使用DEFAULT_CONFIG
        """
        self.config = config or DEFAULT_CONFIG
        self.data_module = None
        self.index_module = None
        self.retrieval_module = None
        self.generation_module = None
        self.initialized = False

        # 检查技能路径
        if not Path(self.config.skills_path).exists():
            raise FileNotFoundError(f"技能路径不存在: {self.config.skills_path}")

        # 检查API密钥
        if not os.getenv("MOONSHOT_API_KEY"):
            raise ValueError("请设置 MOONSHOT_API_KEY 环境变量")

    def initialize_system(self):
        """初始化所有模块"""
        logger.info("🚀 正在初始化技能RAG系统...")

        try:
            # 1. 初始化数据准备模块
            logger.info("初始化数据准备模块...")
            self.data_module = SkillDataPreparation(self.config.skills_path)

            # 2. 初始化索引构建模块
            logger.info("初始化索引构建模块...")
            self.index_module = SkillIndexBuilder(
                model_name=self.config.embedding_model,
                index_save_path=self.config.index_save_path
            )

            # 3. 初始化生成集成模块
            logger.info("🤖 初始化生成集成模块...")
            self.generation_module = SkillGenerationIntegrator(
                model_name=self.config.llm_model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens
            )

            self.initialized = True
            logger.info("✅ 技能RAG系统初始化完成！")
            return True

        except Exception as e:
            logger.error(f"初始化技能RAG系统失败: {e}")
            self.initialized = False
            raise

    def build_knowledge_base(self):
        """构建知识库"""
        if not self.initialized:
            raise ValueError("请先初始化系统")

        logger.info("\n正在构建技能知识库...")

        try:
            # 1. 尝试加载已保存的索引
            vectorstore = self.index_module.load_index()

            if vectorstore is not None:
                logger.info("✅ 成功加载已保存的向量索引！")
                # 仍需要加载技能和分块用于检索模块
                logger.info("加载技能文档...")
                skills = self.data_module.load_skills()
                logger.info("进行技能文档分块...")
                chunks = self.data_module.chunk_documents()
            else:
                logger.info("未找到已保存的索引，开始构建新索引...")

                # 2. 加载技能
                logger.info("加载技能文档...")
                skills = self.data_module.load_skills()

                # 3. 从技能创建文档
                logger.info("从技能创建文档...")
                documents = self.data_module.create_documents_from_skills()

                # 4. 文本分块
                logger.info("进行技能文档分块...")
                chunks = self.data_module.chunk_documents()

                # 5. 构建向量索引
                logger.info("构建向量索引...")
                vectorstore = self.index_module.build_vector_index(chunks)

                # 6. 保存索引
                logger.info("保存向量索引...")
                self.index_module.save_index()

                # 7. 导出元数据
                logger.info("导出技能元数据...")
                self.data_module.export_metadata(self.config.metadata_save_path)

            # 8. 初始化检索优化模块
            logger.info("初始化检索优化...")
            self.retrieval_module = SkillRetrievalOptimizer(vectorstore, chunks)

            # 9. 显示统计信息
            stats = self.data_module.get_statistics()
            logger.info(f"\n📊 技能知识库统计:")
            logger.info(f"   技能总数: {stats['total_skills']}")
            logger.info(f"   文档总数: {stats['total_documents']}")
            logger.info(f"   文本块数: {stats['total_chunks']}")
            logger.info(f"   技能类型: {list(stats['skill_types'].keys())}")
            logger.info(f"   复杂度分布: {stats['complexity_levels']}")
            logger.info(f"   类别分布: {stats['categories']}")

            logger.info("✅ 技能知识库构建完成！")
            return True

        except Exception as e:
            logger.error(f"构建技能知识库失败: {e}")
            raise

    def search_skills(self, query: str, search_type: str = "hybrid", top_k: int = None,
                     filters: Dict[str, Any] = None) -> List[Document]:
        """
        搜索技能

        Args:
            query: 查询文本
            search_type: 搜索类型 ('hybrid', 'semantic', 'keyword')
            top_k: 返回结果数量
            filters: 过滤条件

        Returns:
            检索到的技能文档列表
        """
        if not self.initialized or not self.retrieval_module:
            raise ValueError("请先构建知识库")

        top_k = top_k or self.config.top_k
        filters = filters or {}

        try:
            # 1. 查询路由
            route_type = self.generation_module.query_router(query)
            logger.info(f"🎯 查询类型: {route_type}")

            # 2. 智能查询重写
            logger.info("🤖 智能分析查询...")
            rewritten_query = self.generation_module.query_rewrite(query)

            # 3. 提取元数据过滤条件
            extracted_filters = self.generation_module.extract_filters_from_query(query)
            if extracted_filters:
                logger.info(f"🔍 提取到过滤条件: {extracted_filters}")
                filters.update(extracted_filters)

            # 4. 执行搜索
            logger.info(f"🔍 执行{search_type}搜索...")
            if search_type == "semantic":
                results = self.retrieval_module.semantic_search(rewritten_query, top_k, filters)
            elif search_type == "keyword":
                results = self.retrieval_module.keyword_search(rewritten_query, top_k, filters)
            else:  # hybrid
                results = self.retrieval_module.hybrid_search(rewritten_query, top_k, filters)

            # 5. 显示搜索结果
            if results:
                skill_names = []
                for result in results:
                    skill_name = result.metadata.get('skill_name', '未知技能')
                    skill_type = result.metadata.get('skill_type', '未知类型')
                    relevance_score = result.metadata.get('rrf_score', result.metadata.get('fusion_score', 0))
                    skill_names.append(f"{skill_name}({skill_type}, 分数: {relevance_score:.3f})")

                logger.info(f"找到 {len(results)} 个相关技能: {', '.join(skill_names)}")
            else:
                logger.info(f"找到 {len(results)} 个相关技能")

            return results

        except Exception as e:
            logger.error(f"技能搜索失败: {e}")
            return []

    def get_skill_recommendation(self, query: str, stream: bool = False) -> str:
        """
        获取技能推荐

        Args:
            query: 用户查询
            stream: 是否使用流式输出

        Returns:
            推荐的技能信息
        """
        if not self.initialized or not all([self.retrieval_module, self.generation_module]):
            raise ValueError("请先构建知识库")

        logger.info(f"\n❓ 用户问题: {query}")

        try:
            # 搜索相关技能
            skills = self.search_skills(query, search_type="hybrid")

            if not skills:
                return "抱歉，没有找到相关的技能。请尝试其他关键词或描述。"

            # 根据查询类型生成回答
            route_type = self.generation_module.query_router(query)

            if route_type == 'skill_name' or route_type == 'skill_detail':
                logger.info("生成技能详情...")
                if stream:
                    return self.generation_module.generate_stream_response(query, skills, "detail")
                else:
                    return self.generation_module.generate_skill_detail(query, skills)
            elif route_type == 'skill_type' or route_type == 'complexity':
                logger.info("生成技能列表...")
                if stream:
                    return self.generation_module.generate_stream_response(query, skills, "list")
                else:
                    return self.generation_module.generate_skill_list(query, skills)
            else:  # general
                logger.info("生成技能推荐...")
                if stream:
                    return self.generation_module.generate_stream_response(query, skills, "recommendation")
                else:
                    return self.generation_module.generate_skill_recommendation(query, skills)

        except Exception as e:
            logger.error(f"获取技能推荐失败: {e}")
            return f"获取技能推荐时出现错误: {str(e)}"

    def list_skills_by_type(self, skill_type: str) -> List[str]:
        """
        按类型列出技能

        Args:
            skill_type: 技能类型

        Returns:
            技能名称列表
        """
        if not self.initialized or not self.retrieval_module:
            raise ValueError("请先构建知识库")

        try:
            skills = self.retrieval_module.search_by_type(skill_type, top_k=20)
            skill_names = []
            for skill in skills:
                name = skill.metadata.get('skill_name', '未知技能')
                if name not in skill_names:
                    skill_names.append(name)

            logger.info(f"找到 {len(skill_names)} 个 {skill_type} 类型技能")
            return skill_names

        except Exception as e:
            logger.error(f"按类型列出技能失败: {e}")
            return []

    def list_skills_by_complexity(self, complexity: str) -> List[str]:
        """
        按复杂度列出技能

        Args:
            complexity: 复杂度级别 ('easy', 'medium', 'hard')

        Returns:
            技能名称列表
        """
        if not self.initialized or not self.retrieval_module:
            raise ValueError("请先构建知识库")

        try:
            skills = self.retrieval_module.search_by_complexity(complexity, top_k=20)
            skill_names = []
            for skill in skills:
                name = skill.metadata.get('skill_name', '未知技能')
                if name not in skill_names:
                    skill_names.append(name)

            logger.info(f"找到 {len(skill_names)} 个 {complexity} 难度技能")
            return skill_names

        except Exception as e:
            logger.error(f"按复杂度列出技能失败: {e}")
            return []

    def get_skill_info(self, skill_name: str) -> Optional[SkillMetadata]:
        """
        获取特定技能的信息

        Args:
            skill_name: 技能名称

        Returns:
            技能元数据对象
        """
        if not self.initialized or not self.data_module:
            raise ValueError("请先初始化系统")

        try:
            return self.data_module.get_skill_by_name(skill_name)
        except Exception as e:
            logger.error(f"获取技能信息失败: {e}")
            return None

    def update_skill_index(self, skill_names: List[str] = None):
        """
        更新技能索引

        Args:
            skill_names: 要更新的技能名称列表，如果为None则更新所有
        """
        if not self.initialized or not self.index_module:
            raise ValueError("请先初始化系统")

        try:
            logger.info("正在更新技能索引...")

            # 重新加载技能
            skills = self.data_module.load_skills()

            if skill_names:
                # 只更新指定的技能
                filtered_skills = [s for s in skills if s.skill_name in skill_names]
                logger.info(f"准备更新 {len(filtered_skills)} 个指定技能")
                skills = filtered_skills

            if not skills:
                logger.warning("没有找到要更新的技能")
                return

            # 从技能创建文档
            documents = self.data_module.create_documents_from_skills()

            # 重新分块
            chunks = self.data_module.chunk_documents()

            # 重新构建索引
            self.index_module.build_vector_index(chunks)
            self.index_module.save_index()

            # 更新检索模块
            self.retrieval_module = SkillRetrievalOptimizer(self.index_module.vectorstore, chunks)

            # 更新元数据
            self.data_module.export_metadata(self.config.metadata_save_path)

            logger.info(f"✅ 成功更新 {len(skills)} 个技能索引")

        except Exception as e:
            logger.error(f"更新技能索引失败: {e}")
            raise

    def get_system_stats(self) -> Dict[str, Any]:
        """
        获取系统统计信息

        Returns:
            系统统计信息字典
        """
        stats = {
            'initialized': self.initialized,
            'config': self.config.to_dict() if self.config else None
        }

        if self.initialized:
            # 添加数据模块统计
            data_stats = self.data_module.get_statistics() if self.data_module else {}
            stats['data'] = data_stats

            # 添加索引统计
            index_stats = self.index_module.get_index_stats() if self.index_module else {}
            stats['index'] = index_stats

            # 添加检索模块统计
            retrieval_stats = self.retrieval_module.get_search_stats() if self.retrieval_module else {}
            stats['retrieval'] = retrieval_stats

        return stats

    def run_interactive(self):
        """运行交互式技能检索"""
        print("=" * 60)
        print("🤖 Skill RAG系统 - 交互式技能检索  🤖")
        print("=" * 60)
        print("💡 查找、推荐和使用技能，提升工作效率！")

        # 初始化系统
        self.initialize_system()

        # 构建知识库
        self.build_knowledge_base()

        print("\n交互式技能检索 (输入'退出'结束):")

        while True:
            try:
                user_input = input("\n请输入查询: ").strip()
                if user_input.lower() in ['退出', 'quit', 'exit', '']:
                    break

                # 询问是否使用流式输出
                stream_choice = input("是否使用流式输出? (y/n, 默认y): ").strip().lower()
                use_stream = stream_choice != 'n'

                print("\n回答:")
                if use_stream:
                    # 流式输出
                    for chunk in self.get_skill_recommendation(user_input, stream=True):
                        print(chunk, end="", flush=True)
                    print("\n")
                else:
                    # 普通输出
                    answer = self.get_skill_recommendation(user_input, stream=False)
                    print(f"{answer}\n")

            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"处理问题时出错: {e}")

        print("\n感谢使用Skill RAG系统！")


def main():
    """主函数"""
    import logging

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    try:
        # 创建技能RAG系统
        skill_rag = SkillRAGSystem()

        # 运行交互式检索
        skill_rag.run_interactive()

    except Exception as e:
        logging.error(f"系统运行出错: {e}")
        print(f"系统错误: {e}")


if __name__ == "__main__":
    main()