"""
智能体技能检索集成模块
将Skill RAG系统集成到主智能体中，使智能体能够检索合适的技能
"""

import os
import sys
import logging
from pathlib import Path

# 添加技能RAG路径
sys.path.append(str(Path(__file__).parent))

from skill_rag import SkillRAGSystem, SkillRAGConfig

logger = logging.getLogger(__name__)


class AgentSkillRetriever:
    """智能体技能检索器"""

    def __init__(self, skills_dir: str = "skills", config: SkillRAGConfig = None):
        """
        初始化智能体技能检索器

        Args:
            skills_dir: 技能文件夹路径
            config: 技能RAG配置
        """
        self.skills_dir = skills_dir
        self.config = config or SkillRAGConfig(skills_path=skills_dir)
        self.rag_system = None
        self.initialized = False

    def initialize(self):
        """初始化技能检索系统"""
        try:
            logger.info("🔄 初始化智能体技能检索系统...")

            # 检查技能目录是否存在
            if not Path(self.skills_dir).exists():
                logger.warning(f"技能目录不存在: {self.skills_dir}")
                os.makedirs(self.skills_dir, exist_ok=True)
                logger.info(f"已创建技能目录: {self.skills_dir}")

            # 初始化技能RAG系统
            self.rag_system = SkillRAGSystem(self.config)
            self.rag_system.initialize_system()
            self.rag_system.build_knowledge_base()
            self.initialized = True

            # 获取系统统计信息
            stats = self.rag_system.get_system_stats()
            logger.info(f"✅ 技能检索系统初始化完成")
            logger.info(f"📊 系统统计: {stats.get('data', {}).get('total_skills', 0)} 个技能已加载")

            return True

        except Exception as e:
            logger.error(f"初始化技能检索系统失败: {e}")
            self.initialized = False
            raise

    def find_relevant_skills(self, query: str, top_k: int = 3, search_type: str = "hybrid"):
        """
        查找相关技能

        Args:
            query: 查询文本
            top_k: 返回结果数量
            search_type: 搜索类型 ('hybrid', 'semantic', 'keyword')

        Returns:
            相关技能列表
        """
        if not self.initialized or not self.rag_system:
            raise ValueError("请先初始化技能检索系统")

        try:
            logger.info(f"🔍 查找相关技能: {query}")

            # 搜索相关技能
            results = self.rag_system.search_skills(
                query=query,
                search_type=search_type,
                top_k=top_k
            )

            # 提取技能信息
            skills_info = []
            for result in results:
                metadata = result.metadata
                skill_info = {
                    'name': metadata.get('skill_name', '未知技能'),
                    'type': metadata.get('skill_type', '未知类型'),
                    'description': metadata.get('description', '无描述'),
                    'category': metadata.get('category', '未知分类'),
                    'complexity': metadata.get('complexity', '未知难度'),
                    'tags': metadata.get('tags', []),
                    'relevance_score': metadata.get('rrf_score', metadata.get('fusion_score', 0)),
                    'skill_id': metadata.get('skill_id', '')
                }
                skills_info.append(skill_info)

            logger.info(f"✅ 找到 {len(skills_info)} 个相关技能")
            return skills_info

        except Exception as e:
            logger.error(f"查找技能失败: {e}")
            return []

    def get_skill_recommendation(self, query: str):
        """
        获取技能推荐

        Args:
            query: 查询文本

        Returns:
            技能推荐信息
        """
        if not self.initialized or not self.rag_system:
            raise ValueError("请先初始化技能检索系统")

        try:
            logger.info(f"🤖 获取技能推荐: {query}")
            recommendation = self.rag_system.get_skill_recommendation(query, stream=False)
            return recommendation

        except Exception as e:
            logger.error(f"获取技能推荐失败: {e}")
            return f"获取技能推荐失败: {str(e)}"

    def recommend_skill_for_task(self, task_description: str):
        """
        为特定任务推荐技能

        Args:
            task_description: 任务描述

        Returns:
            推荐的技能信息
        """
        if not self.initialized or not self.rag_system:
            raise ValueError("请先初始化技能检索系统")

        try:
            # 构建查询
            query = f"推荐适合以下任务的技能: {task_description}"

            # 搜索相关技能
            skills = self.find_relevant_skills(query, top_k=5)

            if not skills:
                return "抱歉，没有找到适合该任务的技能。"

            # 构建推荐结果
            result = f"## 🎯 任务: {task_description}\n\n"
            result += f"找到 {len(skills)} 个可能相关的技能:\n\n"

            for i, skill in enumerate(skills, 1):
                result += f"### {i}. {skill['name']}\n"
                result += f"- **类型**: {skill['type']}\n"
                result += f"- **难度**: {skill['complexity']}\n"
                result += f"- **描述**: {skill['description'][:200]}...\n"
                result += f"- **标签**: {', '.join(skill['tags'][:5])}\n"
                result += f"- **相关度**: {skill['relevance_score']:.3f}\n\n"

            result += "💡 **使用建议**: 选择一个最符合你需求的技能，或者使用更具体的关键词进行搜索。"

            return result

        except Exception as e:
            logger.error(f"推荐任务技能失败: {e}")
            return f"推荐技能失败: {str(e)}"

    def list_available_skills(self, skill_type: str = None, complexity: str = None):
        """
        列出可用技能

        Args:
            skill_type: 技能类型筛选
            complexity: 复杂度筛选

        Returns:
            技能列表信息
        """
        if not self.initialized or not self.rag_system:
            raise ValueError("请先初始化技能检索系统")

        try:
            if skill_type:
                logger.info(f"📋 列出 {skill_type} 类型技能")
                skill_names = self.rag_system.list_skills_by_type(skill_type)
            elif complexity:
                logger.info(f"📋 列出 {complexity} 难度技能")
                skill_names = self.rag_system.list_skills_by_complexity(complexity)
            else:
                # 获取所有技能
                skills_info = self.find_relevant_skills("所有技能", top_k=100, search_type="keyword")
                skill_names = [skill['name'] for skill in skills_info]

            if not skill_names:
                return "没有找到符合条件的技能。"

            result = f"## 📋 可用技能列表\n\n"
            result += f"共找到 {len(skill_names)} 个技能:\n\n"

            # 按字母顺序排序
            skill_names.sort()
            for i, name in enumerate(skill_names, 1):
                result += f"{i}. {name}\n"

            result += f"\n💡 **提示**: 使用 `!skill <技能名称>` 获取具体技能信息。"

            return result

        except Exception as e:
            logger.error(f"列出技能失败: {e}")
            return f"列出技能失败: {str(e)}"

    def get_skill_details(self, skill_name: str):
        """
        获取技能详细信息

        Args:
            skill_name: 技能名称

        Returns:
            技能详细信息
        """
        if not self.initialized or not self.rag_system:
            raise ValueError("请先初始化技能检索系统")

        try:
            logger.info(f"📖 获取技能详情: {skill_name}")

            # 使用技能名称作为查询
            query = f"详细介绍 {skill_name} 技能的功能和使用方法"

            # 获取技能详情
            details = self.rag_system.get_skill_recommendation(query, stream=False)
            return details

        except Exception as e:
            logger.error(f"获取技能详情失败: {e}")
            return f"获取技能详情失败: {str(e)}"

    def update_skills(self, skill_names: list = None):
        """
        更新技能索引

        Args:
            skill_names: 要更新的技能名称列表，如果为None则更新所有
        """
        if not self.initialized or not self.rag_system:
            raise ValueError("请先初始化技能检索系统")

        try:
            logger.info("🔄 更新技能索引...")
            self.rag_system.update_skill_index(skill_names)
            logger.info("✅ 技能索引更新完成")
            return "技能索引更新完成"

        except Exception as e:
            logger.error(f"更新技能索引失败: {e}")
            return f"更新技能索引失败: {str(e)}"

    def get_system_status(self):
        """
        获取系统状态

        Returns:
            系统状态信息
        """
        if not self.initialized or not self.rag_system:
            return "❌ 技能检索系统未初始化"

        try:
            stats = self.rag_system.get_system_stats()

            status = "## 🏗️ 技能检索系统状态\n\n"
            status += "✅ **系统状态**: 已初始化\n\n"

            if 'data' in stats:
                data_stats = stats['data']
                status += "### 📊 数据统计\n"
                status += f"- 技能总数: {data_stats.get('total_skills', 0)}\n"
                status += f"- 文档总数: {data_stats.get('total_documents', 0)}\n"
                status += f"- 文本块数: {data_stats.get('total_chunks', 0)}\n"
                status += f"- 技能类型: {', '.join(data_stats.get('skill_types', {}).keys())}\n"

            if 'index' in stats:
                index_stats = stats['index']
                status += "\n### 🔍 索引状态\n"
                status += f"- 索引状态: {index_stats.get('status', 'unknown')}\n"
                if index_stats.get('status') == 'initialized':
                    status += f"- 向量数量: {index_stats.get('total_vectors', 0)}\n"
                    status += f"- 索引路径: {index_stats.get('index_path', 'unknown')}\n"

            return status

        except Exception as e:
            logger.error(f"获取系统状态失败: {e}")
            return f"获取系统状态失败: {str(e)}"


# 全局技能检索器实例
_skill_retriever = None


def get_skill_retriever(skills_dir: str = "skills"):
    """
    获取全局技能检索器实例

    Args:
        skills_dir: 技能文件夹路径

    Returns:
        技能检索器实例
    """
    global _skill_retriever
    if _skill_retriever is None:
        _skill_retriever = AgentSkillRetriever(skills_dir)
        try:
            _skill_retriever.initialize()
        except Exception as e:
            logger.error(f"初始化全局技能检索器失败: {e}")
            _skill_retriever = None
    return _skill_retriever


def recommend_skills_for_task(task_description: str, skills_dir: str = "skills"):
    """
    为任务推荐技能（便捷函数）

    Args:
        task_description: 任务描述
        skills_dir: 技能文件夹路径

    Returns:
        推荐的技能信息
    """
    retriever = get_skill_retriever(skills_dir)
    if retriever:
        return retriever.recommend_skill_for_task(task_description)
    else:
        return "技能检索系统未初始化"


def find_relevant_skills(query: str, top_k: int = 3, skills_dir: str = "skills"):
    """
    查找相关技能（便捷函数）

    Args:
        query: 查询文本
        top_k: 返回结果数量
        skills_dir: 技能文件夹路径

    Returns:
        相关技能列表
    """
    retriever = get_skill_retriever(skills_dir)
    if retriever:
        return retriever.find_relevant_skills(query, top_k)
    else:
        return []


if __name__ == "__main__":
    # 测试代码
    logging.basicConfig(level=logging.INFO)

    print("🧪 测试技能检索系统...")
    try:
        retriever = AgentSkillRetriever()
        retriever.initialize()

        # 测试系统状态
        print("\n📊 系统状态:")
        print(retriever.get_system_status())

        # 测试技能搜索
        print("\n🔍 测试技能搜索...")
        skills = retriever.find_relevant_skills("agent", top_k=3)
        if skills:
            print(f"找到 {len(skills)} 个相关技能:")
            for skill in skills:
                print(f"  - {skill['name']} ({skill['type']}): {skill['description'][:100]}...")

        # 测试任务推荐
        print("\n🎯 测试任务推荐...")
        task_desc = "I need a tool to help me with code quality checking"
        recommendation = retriever.recommend_skill_for_task(task_desc)
        print(recommendation[:500] + "..." if len(recommendation) > 500 else recommendation)

        print("\n✅ 测试完成！")

    except Exception as e:
        print(f"❌ 测试失败: {e}")