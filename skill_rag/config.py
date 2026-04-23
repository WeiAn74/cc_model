"""
Skill RAG系统配置
"""

from dataclasses import dataclass
from typing import Dict, Any, List

@dataclass
class SkillRAGConfig:
    """Skill RAG系统配置类"""

    # 路径配置
    skills_path: str = "skills"
    index_save_path: str = "./skill_vector_index"
    metadata_save_path: str = "./skill_metadata.json"

    # 模型配置
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    llm_model: str = "kimi-k2-0711-preview"

    # 检索配置
    top_k: int = 5
    rerank_k: int = 3

    # 生成配置
    temperature: float = 0.1
    max_tokens: int = 2048

    # 技能元数据配置
    skill_metadata_fields: List[str] = None

    def __post_init__(self):
        """初始化后的处理"""
        if self.skill_metadata_fields is None:
            self.skill_metadata_fields = [
                "skill_name", "skill_type", "description",
                "category", "tags", "complexity", "author", "version"
            ]

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'SkillRAGConfig':
        """从字典创建配置对象"""
        return cls(**config_dict)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'skills_path': self.skills_path,
            'index_save_path': self.index_save_path,
            'metadata_save_path': self.metadata_save_path,
            'embedding_model': self.embedding_model,
            'llm_model': self.llm_model,
            'top_k': self.top_k,
            'rerank_k': self.rerank_k,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'skill_metadata_fields': self.skill_metadata_fields
        }

# 默认配置实例
DEFAULT_CONFIG = SkillRAGConfig()