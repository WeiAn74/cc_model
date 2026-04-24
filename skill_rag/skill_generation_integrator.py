"""
技能生成集成模块 - 负责LLM集成和技能检索结果生成
"""

import os
import logging
from typing import List, Dict, Any, Optional

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_community.chat_models.moonshot import MoonshotChat
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from anthropic import Anthropic

logger = logging.getLogger(__name__)


class SkillGenerationIntegrator:
    """技能生成集成模块"""

    def __init__(self, model_name: str = "kimi-k2-0711-preview", temperature: float = 1, max_tokens: int = 2048):
        """
        初始化技能生成集成模块

        Args:
            model_name: 模型名称
            temperature: 生成温度
            max_tokens: 最大token数
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.llm = None
        self.setup_llm()

    def setup_llm(self):
        """初始化大语言模型"""
        logger.info(f"正在初始化LLM: {self.model_name}")

        api_key = os.getenv("MOONSHOT_API_KEY")
        if not api_key:
            raise ValueError("请设置 MOONSHOT_API_KEY 环境变量")

        try:
            self.llm = MoonshotChat(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                moonshot_api_key=api_key
            )
            logger.info("LLM初始化完成")
        except Exception as e:
            logger.error(f"LLM初始化失败: {e}")
            raise

    def query_router(self, query: str) -> str:
        """
        查询路由 - 根据查询类型选择不同的处理方式

        Args:
            query: 用户查询

        Returns:
            路由类型 ('skill_name', 'skill_detail', 'general', 'skill_type', 'complexity')
        """
        prompt = ChatPromptTemplate.from_template("""
根据用户的问题，将其分类为以下五种类型之一：

1. 'skill_name' - 用户想要根据技能名称查找具体技能
   例如：agent-builder是什么、code-review怎么用、如何使用pdf技能

2. 'skill_detail' - 用户想要获取技能的详细信息或使用方式
   例如：agent-builder的功能、code-review的使用方法、pdf技能的详细说明

3. 'skill_type' - 用户想要查找特定类型的技能
   例如：有哪些代码相关的技能、推荐几个builder类型的技能、有什么review技能

4. 'complexity' - 用户想要查找特定难度的技能
   例如：简单的技能有哪些、复杂的技能推荐、中等难度的技能

5. 'general' - 其他一般性问题或综合推荐
   例如：有什么好用的技能、推荐一些技能、我需要一个技能来做代码分析

请只返回分类结果：skill_name、skill_detail、skill_type、complexity 或 general

用户问题: {query}

分类结果:""")

        chain = (
            {"query": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        try:
            result = chain.invoke(query).strip().lower()
            # 确保返回有效的路由类型
            valid_types = ['skill_name', 'skill_detail', 'skill_type', 'complexity', 'general']
            return result if result in valid_types else 'general'
        except Exception as e:
            logger.error(f"查询路由失败: {e}")
            return 'general'

    def query_rewrite(self, query: str) -> str:
        """
        智能查询重写 - 优化技能相关查询

        Args:
            query: 原始查询

        Returns:
            重写后的查询
        """
        prompt = PromptTemplate(
            template="""
你是一个智能查询分析助手。请分析用户关于技能的查询，判断是否需要重写以提高技能检索效果。

原始查询: {query}

分析规则：
1. **具体明确的查询**（直接返回原查询）：
   - 包含具体技能名称：如"agent-builder是什么"、"code-review怎么用"
   - 明确的技能功能询问：如"有什么技能可以分析代码"、"哪个技能可以处理PDF"
   - 具体的技能类型查询：如"builder类型的技能有哪些"

2. **模糊不清的查询**（需要重写）：
   - 过于宽泛：如"技能"、"有什么工具"、"推荐"
   - 缺乏具体信息：如"代码技能"、"分析工具"
   - 口语化表达：如"有什么好用的"、"哪个好用"

重写原则：
- 保持原意不变
- 增加技能相关的术语
- 突出技能的功能特点
- 保持简洁性

示例：
- "技能" → "智能体工具技能"
- "有什么工具" → "代码分析和处理工具"
- "推荐" → "常用技能推荐"
- "代码技能" → "代码相关技能工具"
- "agent-builder是什么" → "agent-builder是什么"（保持原查询）

请输出最终查询（如果不需要重写就返回原查询）:""",
            input_variables=["query"]
        )

        chain = (
            {"query": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        try:
            response = chain.invoke(query).strip()
            # 记录重写结果
            if response != query:
                logger.info(f"查询已重写: '{query}' → '{response}'")
            else:
                logger.info(f"查询无需重写: '{query}'")
            return response
        except Exception as e:
            logger.error(f"查询重写失败: {e}")
            return query

    def generate_skill_recommendation(self, query: str, skills: List[Document]) -> str:
        """
        生成技能推荐回答

        Args:
            query: 用户查询
            skills: 检索到的技能文档列表

        Returns:
            推荐回答
        """
        if not skills:
            return "抱歉，没有找到相关的技能。请尝试其他关键词或描述。"

        context = self._build_skill_context(skills)

        prompt = ChatPromptTemplate.from_template("""
你是一个技能推荐助手。请根据用户的需求和以下技能信息，提供技能推荐。

用户需求: {question}

相关技能信息:
{context}

请按以下格式提供推荐：
## 🎯 推荐的技能
(列出1-3个最相关的技能，每个技能包含：名称、类型、描述、适用场景)

## 📊 技能比较
(如果找到多个相关技能，可以简单比较它们的优缺点)

## 💡 使用建议
(针对用户需求给出具体的使用建议和指导)

请确保推荐准确、实用，并突出每个技能的核心功能。
回答:""")

        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        try:
            return chain.invoke(query)
        except Exception as e:
            logger.error(f"生成技能推荐失败: {e}")
            return "抱歉，生成推荐时出现错误。"

    def generate_skill_detail(self, query: str, skills: List[Document]) -> str:
        """
        生成技能详情回答

        Args:
            query: 用户查询
            skills: 检索到的技能文档列表

        Returns:
            详细回答
        """
        if not skills:
            return "抱歉，没有找到指定的技能。"

        context = self._build_skill_context(skills)

        prompt = ChatPromptTemplate.from_template("""
你是一个技能专家。请根据用户的问题和以下技能信息，提供详细的技能说明。

用户问题: {question}

技能信息:
{context}

请按以下格式提供回答：
## 🏷️ 技能概述
(技能的基本信息：名称、类型、作者、版本等)

## 🎯 主要功能
(详细说明技能的主要功能和用途)

## 📖 使用方法
(如何使用该技能，包含示例代码或操作步骤)

## ⚡ 适用场景
(哪些情况下适合使用这个技能)

## 💡 使用技巧和注意事项
(使用时的最佳实践、常见问题和解决方法)

## 🔗 相关技能
(如果有相关或类似的技能，可以推荐)

请确保回答详细、准确、实用。
回答:""")

        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        try:
            return chain.invoke(query)
        except Exception as e:
            logger.error(f"生成技能详情失败: {e}")
            return "抱歉，生成技能详情时出现错误。"

    def generate_skill_list(self, query: str, skills: List[Document]) -> str:
        """
        生成技能列表回答

        Args:
            query: 用户查询
            skills: 检索到的技能文档列表

        Returns:
            列表式回答
        """
        if not skills:
            return "抱歉，没有找到相关的技能。"

        # 提取技能基本信息
        skill_info = []
        for skill in skills:
            metadata = skill.metadata
            skill_info.append({
                'name': metadata.get('skill_name', '未知技能'),
                'type': metadata.get('skill_type', '未知类型'),
                'description': metadata.get('description', '无描述'),
                'complexity': metadata.get('complexity', '未知难度'),
                'category': metadata.get('category', '未知分类')
            })

        # 构建列表回答
        response_parts = []
        response_parts.append(f"## 📋 相关技能列表")
        response_parts.append(f"共找到 {len(skill_info)} 个相关技能:\n")

        for i, info in enumerate(skill_info, 1):
            response_parts.append(f"### {i}. {info['name']}")
            response_parts.append(f"- **类型**: {info['type']}")
            response_parts.append(f"- **分类**: {info['category']}")
            response_parts.append(f"- **难度**: {info['complexity']}")
            response_parts.append(f"- **描述**: {info['description'][:100]}...")
            response_parts.append("")

        if len(skill_info) > 5:
            response_parts.append(f"\n**还有 {len(skill_info)-5} 个技能...** 可以指定更具体的查询条件来查看更多结果。")

        return "\n".join(response_parts)

    def extract_filters_from_query(self, query: str) -> Dict[str, Any]:
        """
        从用户查询中提取技能过滤条件

        Args:
            query: 用户查询

        Returns:
            过滤条件字典
        """
        filters = {}

        # 技能类型关键词
        skill_types = ['code', 'review', 'builder', 'agent', 'document']
        query_lower = query.lower()

        for skill_type in skill_types:
            if skill_type in query_lower:
                filters['skill_type'] = skill_type
                break

        # 难度关键词
        difficulty_keywords = ['简单', '容易', '基础', '初级', '中等', '中级', '困难', '复杂', '高级']
        difficulty_mapping = {
            '简单': 'easy', '容易': 'easy', '基础': 'easy', '初级': 'easy',
            '中等': 'medium', '中级': 'medium',
            '困难': 'hard', '复杂': 'hard', '高级': 'hard'
        }

        for keyword in difficulty_keywords:
            if keyword in query:
                if keyword in difficulty_mapping:
                    filters['complexity'] = difficulty_mapping[keyword]
                break

        # 分类关键词
        category_keywords = ['代码', '构建', '分析', '文档', '代理', '智能体']
        category_mapping = {
            '代码': 'code',
            '构建': 'builder',
            '分析': 'review',
            '文档': 'document',
            '代理': 'agent',
            '智能体': 'agent'
        }

        for keyword in category_keywords:
            if keyword in query:
                if keyword in category_mapping:
                    filters['category'] = category_mapping[keyword]
                break

        return filters

    def _build_skill_context(self, skills: List[Document], max_length: int = 3000) -> str:
        """
        构建技能上下文字符串

        Args:
            skills: 技能文档列表
            max_length: 最大长度

        Returns:
            格式化的上下文字符串
        """
        if not skills:
            return "暂无相关技能信息。"

        context_parts = []
        current_length = 0

        for i, skill in enumerate(skills, 1):
            metadata = skill.metadata

            # 构建技能信息摘要
            skill_info = f"【技能 {i}】\n"
            skill_info += f"名称: {metadata.get('skill_name', '未知技能')}\n"
            skill_info += f"类型: {metadata.get('skill_type', '未知类型')}\n"
            skill_info += f"分类: {metadata.get('category', '未知分类')}\n"
            skill_info += f"难度: {metadata.get('complexity', '未知难度')}\n"
            skill_info += f"标签: {', '.join(metadata.get('tags', []))}\n"

            # 添加描述
            description = metadata.get('description', '')
            if description:
                skill_info += f"描述: {description[:200]}...\n"

            # 添加关键词
            keywords = metadata.get('keywords', [])
            if keywords:
                skill_info += f"关键词: {', '.join(keywords)}\n"

            skill_info += "-" * 50 + "\n"

            # 检查长度限制
            if current_length + len(skill_info) > max_length:
                break

            context_parts.append(skill_info)
            current_length += len(skill_info)

        return "\n".join(context_parts)

    def generate_stream_response(self, query: str, skills: List[Document], response_type: str = "recommendation"):
        """
        生成流式响应

        Args:
            query: 用户查询
            skills: 技能文档列表
            response_type: 响应类型 ('recommendation', 'detail', 'list')

        Yields:
            生成的回答片段
        """
        context = self._build_skill_context(skills)

        if response_type == "detail":
            template = """
你是一个技能专家。请根据用户的问题和以下技能信息，提供详细的技能说明。

用户问题: {question}

技能信息:
{context}

请按以下格式提供回答：
## 🏷️ 技能概述
(技能的基本信息：名称、类型、作者、版本等)

## 🎯 主要功能
(详细说明技能的主要功能和用途)

## 📖 使用方法
(如何使用该技能，包含示例代码或操作步骤)

## ⚡ 适用场景
(哪些情况下适合使用这个技能)

## 💡 使用技巧和注意事项
(使用时的最佳实践、常见问题和解决方法)

请确保回答详细、准确、实用。
回答:"""
        elif response_type == "list":
            template = """
你是一个技能推荐助手。请根据以下技能信息，为用户提供技能列表。

用户需求: {question}

相关技能信息:
{context}

请列出相关的技能并简要介绍每个技能的特点。
回答:"""
        else:  # recommendation
            template = """
你是一个技能推荐助手。请根据用户的需求和以下技能信息，提供技能推荐。

用户需求: {question}

相关技能信息:
{context}

请推荐最相关的技能并说明推荐理由。
回答:"""

        prompt = ChatPromptTemplate.from_template(template)
        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        for chunk in chain.stream(query):
            yield chunk