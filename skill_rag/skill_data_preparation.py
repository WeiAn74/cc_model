"""
技能数据准备模块 - 负责技能文档的加载、解析和预处理
"""

import json
import logging
import hashlib
import yaml
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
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
    """技能数据准备模块"""

    def __init__(self, skills_path: str = "skills"):
        """
        初始化技能数据准备模块

        Args:
            skills_path: 技能文件夹路径
        """
        self.skills_path = Path(skills_path)
        self.skills: List[SkillMetadata] = []
        self.documents: List[Document] = []
        self.chunks: List[Document] = []
        self.skill_name_to_id: Dict[str, str] = {}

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

            # 创建文档
            doc_id = self.skill_name_to_id.get(skill.skill_name, hashlib.md5(skill.skill_name.encode('utf-8')).hexdigest())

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
                "skill_id": doc_id,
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
                "doc_type": "skill"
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
        获取技能文件夹中的所有相关内容

        Args:
            skill_path: 技能文件夹路径

        Returns:
            技能完整内容
        """
        content_parts = []

        # 读取SKILL.md
        skill_md_file = skill_path / "SKILL.md"
        if skill_md_file.exists():
            try:
                content_parts.append(skill_md_file.read_text(encoding='utf-8'))
            except Exception as e:
                logger.warning(f"读取SKILL.md失败: {skill_md_file} - {e}")

        # 读取README.md
        readme_file = skill_path / "README.md"
        if readme_file.exists():
            try:
                content_parts.append(readme_file.read_text(encoding='utf-8'))
            except Exception as e:
                logger.warning(f"读取README.md失败: {readme_file} - {e}")

        # 读取scripts文件夹中的内容
        scripts_dir = skill_path / "scripts"
        if scripts_dir.exists() and scripts_dir.is_dir():
            for script_file in scripts_dir.glob("*.py"):
                try:
                    script_content = script_file.read_text(encoding='utf-8')
                    content_parts.append(f"### {script_file.name}\n```python\n{script_content}\n```")
                except Exception as e:
                    logger.warning(f"读取脚本文件失败: {script_file} - {e}")

        # 读取references文件夹中的内容
        refs_dir = skill_path / "references"
        if refs_dir.exists() and refs_dir.is_dir():
            for ref_file in refs_dir.glob("*.md"):
                try:
                    ref_content = ref_file.read_text(encoding='utf-8')
                    content_parts.append(f"### {ref_file.name}\n{ref_content}")
                except Exception as e:
                    logger.warning(f"读取参考文件失败: {ref_file} - {e}")

        return "\n\n".join(content_parts)

    def chunk_documents(self, chunk_size: int = 500, chunk_overlap: int = 50) -> List[Document]:
        """
        对技能文档进行分块

        Args:
            chunk_size: 块大小
            chunk_overlap: 块重叠大小

        Returns:
            分块后的文档列表
        """
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        if not self.documents:
            self.create_documents_from_skills()

        # 使用递归字符分割器
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
        )

        all_chunks = []
        for doc in self.documents:
            chunks = text_splitter.split_documents([doc])

            # 为每个块添加元数据
            for i, chunk in enumerate(chunks):
                chunk.metadata.update({
                    "chunk_id": f"{doc.metadata['skill_id']}_{i}",
                    "parent_id": doc.metadata['skill_id'],
                    "chunk_index": i,
                    "chunk_size": len(chunk.page_content)
                })

            all_chunks.extend(chunks)

        self.chunks = all_chunks
        logger.info(f"文档分块完成，共生成 {len(all_chunks)} 个块")
        return all_chunks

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
            'skill_types': {},
            'complexity_levels': {},
            'categories': {},
            'avg_chunk_size': 0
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

        return stats

    def export_metadata(self, output_path: str):
        """
        导出元数据到JSON文件

        Args:
            output_path: 输出文件路径
        """
        if not self.skills:
            self.load_skills()

        metadata_list = []
        for skill in self.skills:
            metadata_list.append(skill.to_dict())

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(metadata_list, f, ensure_ascii=False, indent=2)

        logger.info(f"技能元数据已导出到: {output_path}")