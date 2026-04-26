"""
统一的技能管理器 - 整合技能加载、索引构建、检索和去重功能
"""

import logging
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from .skill_data_preparation import SkillDataPreparation
from .skill_index_builder import SkillIndexBuilder
from .skill_retrieval_optimizer import SkillRetrievalOptimizer
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class SkillManager:
    """
    统一的技能管理器，整合 SkillLoader 和 SkillRetrievalManager 的功能
    提供统一的接口进行技能加载、索引构建、检索和去重
    """

    def __init__(self, skills_path: str = "skills", index_save_path: str = "./skills/.cache/index"):
        """
        初始化技能管理器

        Args:
            skills_path: 技能文件夹路径
            index_save_path: 索引保存路径
        """
        self.skills_path = Path(skills_path)
        self.index_save_path = index_save_path

        # 初始化技能数据准备模块
        try:

            self.data_prep = SkillDataPreparation(skills_path)
            self.index_builder = SkillIndexBuilder(index_save_path=index_save_path)
            self.retrieval_optimizer = None
            self.skills_loaded = False
            self.skills = {}  # 缓存技能内容
            self.available = True

            # 在初始化时自动构建或加载索引
            self._initialize_index()

            # 加载技能元数据到缓存
            self._load_skills_to_cache()

        except ImportError as e:
            logger.error(f"skill_rag 模块不可用: {e}")
            self.available = False
            self.skills_loaded = False
        except Exception as e:
            logger.error(f"技能管理器初始化失败: {e}")
            self.available = False
            self.skills_loaded = False

    def _initialize_index(self):
        """初始化索引 - 在初始化时自动加载或构建"""
        if not self.available:
            return "技能管理器模块不可用"

        try:
            # 加载技能数据
            logger.info("正在加载技能数据...")
            self.data_prep.load_skills()
            documents = self.data_prep.create_documents_from_skills()
            chunks = self.data_prep.chunk_documents()

            # 尝试加载现有索引
            logger.info("正在加载技能索引...")
            vectorstore = self.index_builder.load_index()

            # 如果没有索引，构建新索引
            if vectorstore is None:
                logger.info("未找到现有索引，构建新索引...")
                vectorstore = self.index_builder.build_vector_index(chunks)
                self.index_builder.save_index()

            # 初始化检索优化器
            self.retrieval_optimizer = SkillRetrievalOptimizer(
                vectorstore=vectorstore,
                chunks=chunks
            )

            self.skills_loaded = True
            logger.info("技能索引初始化完成")

        except Exception as e:
            logger.error(f"技能索引初始化失败: {e}")
            self.skills_loaded = False

    def _load_skills_to_cache(self):
        """加载技能内容到缓存"""
        if not self.available or not self.skills_path.exists():
            return

        for skill_dir in self.skills_path.iterdir():
            if skill_dir.is_dir():
                skill_md_file = skill_dir / "SKILL.md"
                if skill_md_file.exists():
                    try:
                        text = skill_md_file.read_text(encoding='utf-8')

                        # 解析技能元数据
                        meta, body = self._parse_skill_metadata(text, skill_dir.name)

                        # 存储到缓存
                        self.skills[skill_dir.name] = {
                            "meta": meta,
                            "body": body,
                            "path": str(skill_md_file)
                        }

                    except Exception as e:
                        logger.warning(f"加载技能 {skill_dir.name} 失败: {e}")

        logger.info(f"已缓存 {len(self.skills)} 个技能")

    def _parse_skill_metadata(self, content: str, skill_name: str) -> tuple:
        """
        解析技能元数据

        Args:
            content: 技能文件内容
            skill_name: 技能名称

        Returns:
            (metadata_dict, body_content)
        """
        meta = {}
        body = content

        # 尝试解析 YAML frontmatter
        match = re.match(r"^---\n(.*?)\n---\n(.*)", content, re.DOTALL)
        if match:
            for line in match.group(1).strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            body = match.group(2).strip()

        # 如果没有 name 元数据，使用文件夹名称
        if "name" not in meta:
            meta["name"] = skill_name

        return meta, body

    def search_skills(self, query: str, top_k: int = 3, search_type: str = "hybrid", deduplicate: bool = True) -> List[str]:
        """
        搜索相关技能，返回父文档列表（已去重）

        Args:
            query: 搜索查询
            top_k: 返回的结果数量
            search_type: 搜索类型 ('hybrid', 'semantic', 'keyword')
            deduplicate: 是否对搜索结果去重

        Returns:
            技能名称列表（已去重）
        """
        if not self.available:
            return ["技能管理器模块不可用"]

        if not self.skills_loaded:
            return ["请先初始化技能管理器（调用 _initialize_index）"]

        try:
            # 根据搜索类型调用不同的检索方法
            if search_type == "semantic":
                docs = self.retrieval_optimizer.semantic_search(query, top_k=top_k * 2)  # 获取更多结果用于去重
            elif search_type == "keyword":
                docs = self.retrieval_optimizer.keyword_search(query, top_k=top_k * 2)
            else:  # hybrid (default)
                docs = self.retrieval_optimizer.hybrid_search(query, top_k=top_k * 2)

            if not docs:
                return ["未找到相关技能。"]

            # 如果需要去重，获取父文档
            if deduplicate:
                parent_docs = self.data_prep.get_parent_documents(docs)

                # 从父文档提取技能名称
                skill_names = []
                for doc in parent_docs:
                    skill_name = doc.metadata.get("skill_name", "Unknown")
                    if skill_name not in skill_names:
                        skill_names.append(skill_name)

                # 限制返回数量
                return skill_names[:top_k]
            else:
                # 直接返回所有结果的技能名称
                skill_names = []
                for doc in docs:
                    skill_name = doc.metadata.get("skill_name", "Unknown")
                    if skill_name not in skill_names:
                        skill_names.append(skill_name)
                return skill_names[:top_k]

        except Exception as e:
            logger.error(f"技能搜索失败: {e}")
            return [f"技能搜索失败: {str(e)}"]

    def search_skills_by_type(self, skill_type: str, query: str = "", top_k: int = 5) -> List[str]:
        """
        按技能类型搜索

        Args:
            skill_type: 技能类型
            query: 可选的搜索查询
            top_k: 返回的结果数量

        Returns:
            技能名称列表
        """
        if not self.available:
            return ["技能管理器模块不可用"]

        if not self.skills_loaded:
            return ["请先初始化技能管理器"]

        try:
            docs = self.retrieval_optimizer.search_by_type(skill_type, query, top_k)

            if not docs:
                return [f"未找到类型为 '{skill_type}' 的技能。"]

            # 获取父文档并去重
            parent_docs = self.data_prep.get_parent_documents(docs)

            # 提取技能名称
            skill_names = []
            for doc in parent_docs:
                skill_name = doc.metadata.get("skill_name", "Unknown")
                if skill_name not in skill_names:
                    skill_names.append(skill_name)

            return skill_names[:top_k]

        except Exception as e:
            logger.error(f"按类型搜索失败: {e}")
            return [f"按类型搜索失败: {str(e)}"]

    def get_skill_info(self, skill_name: str) -> str:
        """
        获取技能详细信息

        Args:
            skill_name: 技能名称

        Returns:
            技能信息字符串
        """
        if not self.available:
            return "技能管理器模块不可用"

        # 首先从缓存获取技能
        if skill_name in self.skills:
            skill = self.skills[skill_name]
            meta = skill["meta"]

            info = [
                f"技能名称: {skill_name}",
                f"描述: {meta.get('description', '无描述')}",
                f"类型: {meta.get('type', 'general')}",
                f"标签: {meta.get('tags', '无标签')}",
                f"路径: {skill['path']}",
                "",
                "技能内容:",
                "---",
                skill["body"][:500] + ("..." if len(skill["body"]) > 500 else ""),
                "---"
            ]
            return "\n".join(info)

        # 如果缓存中没有，尝试从数据准备模块获取
        if self.skills_loaded:
            try:
                skill_metadata = self.data_prep.get_skill_by_name(skill_name)
                if skill_metadata:
                    info = [
                        f"技能名称: {skill_metadata.skill_name}",
                        f"技能类型: {skill_metadata.skill_type}",
                        f"描述: {skill_metadata.description}",
                        f"类别: {skill_metadata.category}",
                        f"标签: {', '.join(skill_metadata.tags) if skill_metadata.tags else '无'}",
                        f"复杂度: {skill_metadata.complexity}",
                        f"作者: {skill_metadata.author if skill_metadata.author else '未知'}",
                        f"版本: {skill_metadata.version}",
                        f"依赖项: {', '.join(skill_metadata.dependencies) if skill_metadata.dependencies else '无'}"
                    ]
                    return "\n".join(info)
            except Exception as e:
                logger.error(f"从数据模块获取技能信息失败: {e}")

        return f"未找到技能 '{skill_name}'。"

    def load_skill(self, skill_name: str) -> str:
        """
        加载技能内容

        Args:
            skill_name: 技能名称

        Returns:
            技能内容字符串
        """
        if not self.available:
            return "技能管理器模块不可用"

        # 从缓存获取技能
        if skill_name in self.skills:
            skill = self.skills[skill_name]
            return f"<skill name=\"{skill_name}\">\n{skill['body']}\n</skill>"

        # 尝试从文件加载
        skill_path = self.skills_path / skill_name / "SKILL.md"
        if skill_path.exists():
            try:
                content = skill_path.read_text(encoding='utf-8')
                # 添加到缓存
                meta, body = self._parse_skill_metadata(content, skill_name)
                self.skills[skill_name] = {
                    "meta": meta,
                    "body": body,
                    "path": str(skill_path)
                }
                return f"<skill name=\"{skill_name}\">\n{body}\n</skill>"
            except Exception as e:
                return f"加载技能 '{skill_name}' 失败: {str(e)}"

        # 搜索相似的技能
        similar_skills = self._find_similar_skills(skill_name)
        if similar_skills:
            return f"未找到技能 '{skill_name}'。类似的技能有: {', '.join(similar_skills[:3])}"

        return f"未找到技能 '{skill_name}'。"

    def _find_similar_skills(self, skill_name: str) -> List[str]:
        """查找相似的技能名称"""
        if not self.skills:
            return []

        # 简单的相似性匹配
        similar = []
        skill_name_lower = skill_name.lower()

        for name in self.skills.keys():
            if skill_name_lower in name.lower() or name.lower() in skill_name_lower:
                similar.append(name)

        return similar

    def list_all_skills(self) -> str:
        """
        列出所有可用的技能

        Returns:
            技能列表字符串
        """
        if not self.skills:
            return "没有找到可用的技能。"

        lines = ["可用的技能:"]
        for i, (name, skill) in enumerate(self.skills.items(), 1):
            meta = skill["meta"]
            description = meta.get('description', '无描述')
            skill_type = meta.get('type', 'general')
            lines.append(f"{i}. {name} ({skill_type}): {description}")

        return "\n".join(lines)

    def get_stats(self) -> str:
        """
        获取技能管理器统计信息

        Returns:
            统计信息字符串
        """
        if not self.available:
            return "技能管理器模块不可用"

        try:
            stats_lines = ["=== 技能管理器统计 ==="]

            # 基本统计
            stats_lines.append(f"技能缓存数量: {len(self.skills)}")
            stats_lines.append(f"索引加载状态: {'已加载' if self.skills_loaded else '未加载'}")

            # 如果索引已加载，获取更多统计信息
            if self.skills_loaded:
                # 获取数据统计
                data_stats = self.data_prep.get_statistics()
                stats_lines.append(f"技能总数: {data_stats.get('total_skills', 0)}")
                stats_lines.append(f"文档块数: {data_stats.get('total_chunks', 0)}")

                # 获取索引统计
                index_stats = self.index_builder.get_index_stats()
                stats_lines.append(f"向量总数: {index_stats.get('total_vectors', 0)}")
                stats_lines.append(f"索引路径: {index_stats.get('index_path', 'N/A')}")

            return "\n".join(stats_lines)

        except Exception as e:
            return f"获取统计信息失败: {str(e)}"

    def refresh_index(self) -> str:
        """
        刷新技能索引（重新加载技能并重建索引）

        Returns:
            刷新结果消息
        """
        if not self.available:
            return "技能管理器模块不可用"

        try:
            # 重新加载技能数据
            self.data_prep.load_skills()
            documents = self.data_prep.create_documents_from_skills()
            chunks = self.data_prep.chunk_documents()

            # 重建向量索引
            vectorstore = self.index_builder.build_vector_index(chunks)
            self.index_builder.save_index()

            # 重新初始化检索优化器
            self.retrieval_optimizer = SkillRetrievalOptimizer(
                vectorstore=vectorstore,
                chunks=chunks
            )

            # 重新加载技能缓存
            self._load_skills_to_cache()

            # 获取统计信息
            data_stats = self.data_prep.get_statistics()

            return f"技能索引已刷新。共加载 {data_stats.get('total_skills', 0)} 个技能，生成 {data_stats.get('total_chunks', 0)} 个文档块。"

        except Exception as e:
            return f"刷新技能索引失败: {str(e)}"