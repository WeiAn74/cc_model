"""
技能数据准备模块 - 负责技能文档的加载、解析和预处理
支持父子索引和Markdown结构感知分块
"""

import json
import logging
import hashlib
import yaml
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

@dataclass
class SkillMetadata:
    """技能元数据"""
    skill_name: str
    skill_type: str
    description: str
    category: str = ""
    tags: List[str] = None
    complexity: str = "medium"
    author: str = ""
    version: str = "1.0.0"
    dependencies: List[str] = None
    keywords: List[str] = None

    def __post_init__(self):
        if self.tags is None:
            self.tags = []
        if self.dependencies is None:
            self.dependencies = []
        if self.keywords is None:
            self.keywords = []

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'skill_name': self.skill_name,
            'skill_type': self.skill_type,
            'description': self.description,
            'category': self.category,
            'tags': self.tags,
            'complexity': self.complexity,
            'author': self.author,
            'version': self.version,
            'dependencies': self.dependencies,
            'keywords': self.keywords
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SkillMetadata':
        """从字典创建元数据"""
        return cls(**data)


class SkillDataPreparation:
    """技能数据准备模块，支持父子索引和Markdown结构感知分块"""

    def __init__(self, skills_path: str = "skills"):
        """
        初始化技能数据准备模块

        Args:
            skills_path: 技能文件夹路径
        """
        self.skills_path = Path(skills_path)
        self.skills: List[SkillMetadata] = []
        self.documents: List[Document] = []  # 父文档（完整技能）
        self.chunks: List[Document] = []     # 子文档（按标题分割的小块）
        self.skill_name_to_id: Dict[str, str] = {}
        self.parent_child_map: Dict[str, str] = {}  # 子块ID -> 父文档ID的映射

    def discover_skills(self) -> List[str]:
        """
        发现技能文件夹中的技能

        Returns:
            技能名称列表
        """
        if not self.skills_path.exists():
            logger.warning(f"技能路径不存在: {self.skills_path}")
            return []

        skill_names = []
        for skill_dir in self.skills_path.iterdir():
            if skill_dir.is_dir():
                # 检查是否有SKILL.md文件
                skill_md_file = skill_dir / "SKILL.md"
                if skill_md_file.exists():
                    skill_names.append(skill_dir.name)

        logger.info(f"发现 {len(skill_names)} 个技能: {skill_names}")
        return skill_names

    def parse_skill_markdown(self, skill_path: Path) -> Optional[SkillMetadata]:
        """
        解析SKILL.md文件，提取技能信息

        Args:
            skill_path: 技能文件夹路径

        Returns:
            技能元数据对象
        """
        skill_md_file = skill_path / "SKILL.md"
        if not skill_md_file.exists():
            logger.warning(f"技能文件不存在: {skill_md_file}")
            return None

        try:
            content = skill_md_file.read_text(encoding='utf-8')

            # 解析技能元数据
            metadata = self._extract_metadata_from_markdown(content, skill_path.name)

            # 为技能分配唯一ID
            skill_id = hashlib.md5(skill_path.name.encode('utf-8')).hexdigest()
            self.skill_name_to_id[skill_path.name] = skill_id

            return metadata

        except Exception as e:
            logger.error(f"解析技能 {skill_path.name} 失败: {e}")
            return None

    def _extract_metadata_from_markdown(self, content: str, skill_name: str) -> SkillMetadata:
        """
        从Markdown内容中提取元数据

        Args:
            content: Markdown内容
            skill_name: 技能名称

        Returns:
            技能元数据对象
        """
        # 尝试从YAML frontmatter提取元数据
        metadata = self._parse_yaml_frontmatter(content, skill_name)
        if metadata:
            return metadata

        # 如果没有YAML frontmatter，尝试从内容提取
        return self._parse_metadata_from_content(content, skill_name)

    def _parse_yaml_frontmatter(self, content: str, skill_name: str) -> Optional[SkillMetadata]:
        """解析YAML frontmatter"""
        try:
            lines = content.strip().split('\n')
            if lines and lines[0].strip() == '---':
                yaml_lines = []
                for i in range(1, len(lines)):
                    if lines[i].strip() == '---':
                        yaml_content = '\n'.join(yaml_lines)
                        data = yaml.safe_load(yaml_content) or {}

                        # 解析元数据
                        skill_type = data.get('type', 'general')
                        description = data.get('description', f'技能: {skill_name}')
                        category = data.get('category', 'general')
                        tags = data.get('tags', [])
                        complexity = data.get('complexity', 'medium')
                        author = data.get('author', '')
                        version = data.get('version', '1.0.0')
                        dependencies = data.get('dependencies', [])

                        # 提取关键词
                        keywords = []
                        if 'keywords' in data:
                            keywords = data['keywords']
                        elif tags:
                            keywords = tags.copy()

                        return SkillMetadata(
                            skill_name=skill_name,
                            skill_type=skill_type,
                            description=description,
                            category=category,
                            tags=tags,
                            complexity=complexity,
                            author=author,
                            version=version,
                            dependencies=dependencies,
                            keywords=keywords
                        )
                    yaml_lines.append(lines[i])
        except Exception as e:
            logger.debug(f"解析YAML frontmatter失败: {e}")

        return None

    def _parse_metadata_from_content(self, content: str, skill_name: str) -> SkillMetadata:
        """从内容中提取元数据"""
        # 提取技能类型
        skill_type = 'general'
        if 'code' in content.lower():
            skill_type = 'code'
        elif 'review' in content.lower():
            skill_type = 'review'
        elif 'builder' in content.lower():
            skill_type = 'builder'
        elif 'pdf' in content.lower():
            skill_type = 'document'
        elif 'agent' in content.lower():
            skill_type = 'agent'

        # 提取描述
        description = ''
        lines = content.split('\n')
        for line in lines:
            line_stripped = line.strip()
            if line_stripped and not line_stripped.startswith('#') and len(line_stripped) > 20:
                description = line_stripped[:200]  # 取前200个字符
                break

        if not description:
            description = f'技能: {skill_name}'

        # 提取标签
        tags = []
        for line in lines:
            if line.strip().startswith('tags:') or line.strip().startswith('Tags:'):
                tags_line = line.strip().split(':', 1)[1].strip()
                tags = [tag.strip() for tag in tags_line.split(',') if tag.strip()]
                break

        # 如果没有找到标签，根据内容推断
        if not tags:
            inferred_tags = []
            if 'python' in content.lower():
                inferred_tags.append('python')
            if 'javascript' in content.lower() or 'js' in content.lower():
                inferred_tags.append('javascript')
            if 'git' in content.lower():
                inferred_tags.append('git')
            if 'api' in content.lower():
                inferred_tags.append('api')
            if 'test' in content.lower():
                inferred_tags.append('testing')
            if 'data' in content.lower():
                inferred_tags.append('data')
            tags = inferred_tags

        # 推断复杂度
        complexity = 'medium'
        if len(content) < 1000:
            complexity = 'easy'
        elif len(content) > 5000:
            complexity = 'hard'

        return SkillMetadata(
            skill_name=skill_name,
            skill_type=skill_type,
            description=description,
            category=skill_type,
            tags=tags,
            complexity=complexity,
            author='',
            version='1.0.0',
            dependencies=[],
            keywords=tags[:5]  # 使用前5个标签作为关键词
        )

    def load_skills(self) -> List[SkillMetadata]:
        """
        加载所有技能

        Returns:
            技能元数据列表
        """
        logger.info(f"正在从 {self.skills_path} 加载技能...")

        skill_names = self.discover_skills()
        skills = []

        for skill_name in skill_names:
            skill_path = self.skills_path / skill_name
            skill_metadata = self.parse_skill_markdown(skill_path)
            if skill_metadata:
                skills.append(skill_metadata)
                logger.info(f"已加载技能: {skill_name} ({skill_metadata.skill_type})")

        self.skills = skills
        logger.info(f"成功加载 {len(skills)} 个技能")
        return skills

    def create_documents_from_skills(self) -> List[Document]:
        """
        从技能元数据创建文档

        Returns:
            文档列表
        """
        if not self.skills:
            self.load_skills()

        documents = []

        for skill in self.skills:
            # 读取技能文件内容
            skill_path = self.skills_path / skill.skill_name
            skill_content = self._get_skill_full_content(skill_path)

            # 为每个父文档分配确定性的唯一ID（基于技能名称）
            parent_id = hashlib.md5(skill.skill_name.encode('utf-8')).hexdigest()
            self.skill_name_to_id[skill.skill_name] = parent_id

            # 构建文档内容
            doc_content = f"""# {skill.skill_name}

## 技能类型
{skill.skill_type}

## 描述
{skill.description}

## 类别
{skill.category}

## 标签
{', '.join(skill.tags)}

## 复杂度
{skill.complexity}

## 作者
{skill.author}

## 版本
{skill.version}

## 依赖项
{', '.join(skill.dependencies) if skill.dependencies else '无'}

## 关键词
{', '.join(skill.keywords)}

## 技能内容
{skill_content}
"""

            # 创建元数据
            metadata = {
                "skill_id": parent_id,
                "skill_name": skill.skill_name,
                "skill_type": skill.skill_type,
                "description": skill.description,
                "category": skill.category,
                "tags": skill.tags,
                "complexity": skill.complexity,
                "author": skill.author,
                "version": skill.version,
                "dependencies": skill.dependencies,
                "keywords": skill.keywords,
                "source": str(skill_path / "SKILL.md"),
                "parent_id": parent_id,  # 父文档ID
                "doc_type": "parent"     # 标记为父文档
            }

            doc = Document(
                page_content=doc_content,
                metadata=metadata
            )

            documents.append(doc)

        self.documents = documents
        logger.info(f"已创建 {len(documents)} 个技能文档")
        return documents

    def _get_skill_full_content(self, skill_path: Path) -> str:
        """
        获取技能文件夹中的SKILL.md文件内容

        Args:
            skill_path: 技能文件夹路径

        Returns:
            SKILL.md文件内容
        """
        skill_md_file = skill_path / "SKILL.md"
        if not skill_md_file.exists():
            logger.warning(f"SKILL.md文件不存在: {skill_md_file}")
            return ""

        try:
            content = skill_md_file.read_text(encoding='utf-8')
            return content
        except Exception as e:
            logger.error(f"读取SKILL.md失败: {skill_md_file} - {e}")
            return ""

    def chunk_documents(self) -> List[Document]:
        """
        Markdown结构感知分块

        Returns:
            分块后的文档列表
        """
        logger.info("正在进行Markdown结构感知分块...")

        if not self.documents:
            self.create_documents_from_skills()

        # 使用Markdown标题分割器
        chunks = self._markdown_header_split()

        # 为每个chunk添加基础元数据
        for i, chunk in enumerate(chunks):
            if 'chunk_id' not in chunk.metadata:
                # 如果没有chunk_id（比如分割失败的情况），则生成一个
                chunk.metadata['chunk_id'] = str(uuid.uuid4())
            chunk.metadata['batch_index'] = i  # 在当前批次中的索引
            chunk.metadata['chunk_size'] = len(chunk.page_content)

        self.chunks = chunks
        logger.info(f"Markdown分块完成，共生成 {len(chunks)} 个chunk")
        return chunks

    def _markdown_header_split(self) -> List[Document]:
        """
        使用Markdown标题分割器进行结构化分割

        Returns:
            按标题结构分割的文档列表
        """
        # 定义要分割的标题层级
        headers_to_split_on = [
            ("#", "主标题"),      # 技能名称
            ("##", "二级标题"),   # 技能类型、描述、类别等
            ("###", "三级标题")   # 详细内容、脚本、参考资料等
        ]

        # 创建Markdown分割器
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
            strip_headers=False  # 保留标题，便于理解上下文
        )

        all_chunks = []

        for doc in self.documents:
            try:
                # 检查文档内容是否包含Markdown标题
                content_preview = doc.page_content[:200]
                has_headers = any(line.strip().startswith('#') for line in content_preview.split('\n'))

                if not has_headers:
                    logger.warning(f"文档 {doc.metadata.get('skill_name', '未知')} 内容中没有发现Markdown标题")
                    logger.debug(f"内容预览: {content_preview}")

                # 对每个文档进行Markdown分割
                md_chunks = markdown_splitter.split_text(doc.page_content)

                logger.debug(f"文档 {doc.metadata.get('skill_name', '未知')} 分割成 {len(md_chunks)} 个chunk")

                # 如果没有分割成功，说明文档可能没有标题结构
                if len(md_chunks) <= 1:
                    logger.warning(f"文档 {doc.metadata.get('skill_name', '未知')} 未能按标题分割，可能缺少标题结构")

                # 为每个子块建立与父文档的关系
                parent_id = doc.metadata["parent_id"]

                for i, chunk in enumerate(md_chunks):
                    # 为子块分配唯一ID
                    child_id = str(uuid.uuid4())

                    # 合并原文档元数据和新的标题元数据
                    chunk.metadata.update(doc.metadata)
                    chunk.metadata.update({
                        "chunk_id": child_id,
                        "parent_id": parent_id,
                        "doc_type": "child",  # 标记为子文档
                        "chunk_index": i      # 在父文档中的位置
                    })

                    # 建立父子映射关系
                    self.parent_child_map[child_id] = parent_id

                all_chunks.extend(md_chunks)

            except Exception as e:
                logger.warning(f"文档 {doc.metadata.get('source', '未知')} Markdown分割失败: {e}")
                # 如果Markdown分割失败，将整个文档作为一个chunk
                all_chunks.append(doc)

        logger.info(f"Markdown结构分割完成，生成 {len(all_chunks)} 个结构化块")
        return all_chunks

    def get_parent_documents(self, child_chunks: List[Document]) -> List[Document]:
        """
        根据子块获取对应的父文档（智能去重）

        Args:
            child_chunks: 检索到的子块列表

        Returns:
            对应的父文档列表（去重，按相关性排序）
        """
        # 统计每个父文档被匹配的次数（相关性指标）
        parent_relevance = {}
        parent_docs_map = {}

        # 收集所有相关的父文档ID和相关性分数
        for chunk in child_chunks:
            parent_id = chunk.metadata.get("parent_id")
            if parent_id:
                # 增加相关性计数
                parent_relevance[parent_id] = parent_relevance.get(parent_id, 0) + 1

                # 缓存父文档（避免重复查找）
                if parent_id not in parent_docs_map:
                    for doc in self.documents:
                        if doc.metadata.get("parent_id") == parent_id:
                            parent_docs_map[parent_id] = doc
                            break

        # 按相关性排序（匹配次数多的排在前面）
        sorted_parent_ids = sorted(parent_relevance.keys(),
                                 key=lambda x: parent_relevance[x],
                                 reverse=True)

        # 构建去重后的父文档列表
        parent_docs = []
        for parent_id in sorted_parent_ids:
            if parent_id in parent_docs_map:
                parent_docs.append(parent_docs_map[parent_id])

        # 收集父文档名称和相关性信息用于日志
        parent_info = []
        for doc in parent_docs:
            skill_name = doc.metadata.get('skill_name', '未知技能')
            parent_id = doc.metadata.get('parent_id')
            relevance_count = parent_relevance.get(parent_id, 0)
            parent_info.append(f"{skill_name}({relevance_count}块)")

        logger.info(f"从 {len(child_chunks)} 个子块中找到 {len(parent_docs)} 个去重父文档: {', '.join(parent_info)}")
        return parent_docs

    def get_skill_by_name(self, skill_name: str) -> Optional[SkillMetadata]:
        """
        根据名称获取技能元数据

        Args:
            skill_name: 技能名称

        Returns:
            技能元数据对象
        """
        for skill in self.skills:
            if skill.skill_name == skill_name:
                return skill
        return None

    def get_skills_by_type(self, skill_type: str) -> List[SkillMetadata]:
        """
        根据类型获取技能元数据

        Args:
            skill_type: 技能类型

        Returns:
            技能元数据列表
        """
        return [skill for skill in self.skills if skill.skill_type == skill_type]

    def get_skills_by_tag(self, tag: str) -> List[SkillMetadata]:
        """
        根据标签获取技能元数据

        Args:
            tag: 标签

        Returns:
            技能元数据列表
        """
        return [skill for skill in self.skills if tag in skill.tags]

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取技能统计信息

        Returns:
            统计信息字典
        """
        if not self.skills:
            return {}

        stats = {
            'total_skills': len(self.skills),
            'total_documents': len(self.documents),
            'total_chunks': len(self.chunks),
            'parent_child_mappings': len(self.parent_child_map),
            'skill_types': {},
            'complexity_levels': {},
            'categories': {},
            'avg_chunk_size': 0,
            'parent_doc_stats': {}
        }

        # 统计技能类型
        for skill in self.skills:
            skill_type = skill.skill_type
            stats['skill_types'][skill_type] = stats['skill_types'].get(skill_type, 0) + 1

        # 统计复杂度
        for skill in self.skills:
            complexity = skill.complexity
            stats['complexity_levels'][complexity] = stats['complexity_levels'].get(complexity, 0) + 1

        # 统计类别
        for skill in self.skills:
            category = skill.category or 'general'
            stats['categories'][category] = stats['categories'].get(category, 0) + 1

        # 计算平均块大小
        if self.chunks:
            total_size = sum(chunk.metadata.get('chunk_size', 0) for chunk in self.chunks)
            stats['avg_chunk_size'] = total_size / len(self.chunks)

        # 统计父子文档关系
        if self.parent_child_map:
            parent_to_children = {}
            for child_id, parent_id in self.parent_child_map.items():
                if parent_id not in parent_to_children:
                    parent_to_children[parent_id] = 0
                parent_to_children[parent_id] += 1

            stats['parent_doc_stats'] = {
                'total_parents': len(parent_to_children),
                'total_children': len(self.parent_child_map),
                'avg_children_per_parent': len(self.parent_child_map) / len(parent_to_children) if parent_to_children else 0,
                'max_children_per_parent': max(parent_to_children.values()) if parent_to_children else 0,
                'min_children_per_parent': min(parent_to_children.values()) if parent_to_children else 0
            }

        return stats

    def get_skill_content(self, skill_name: str) -> Optional[str]:
        """
        根据技能名称获取完整的技能内容

        Args:
            skill_name: 技能名称

        Returns:
            技能内容字符串，如果未找到则返回None
        """
        # 先尝试从缓存中查找
        for skill in self.skills:
            if skill.skill_name == skill_name:
                # 从原始文件读取内容
                skill_path = self.skills_path / skill_name
                skill_content = self._get_skill_full_content(skill_path)
                return skill_content

        # 如果缓存中没有，尝试直接从文件读取
        skill_path = self.skills_path / skill_name / "SKILL.md"
        if skill_path.exists():
            try:
                content = skill_path.read_text(encoding='utf-8')
                return content
            except Exception as e:
                logger.error(f"读取技能文件失败: {skill_path} - {e}")
                return None

        return None