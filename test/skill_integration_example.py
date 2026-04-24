"""
技能检索集成使用示例
展示如何将技能检索功能集成到现有智能体中
"""

import sys
import logging
from pathlib import Path

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def integrate_with_main_agent():
    """
    集成到主智能体的示例
    假设主智能体有类似以下的结构：

    1. 有一个主循环处理用户输入
    2. 可以调用工具/技能
    3. 需要智能的技能推荐功能
    """

    print("=" * 60)
    print("🔧 技能检索集成示例")
    print("=" * 60)

    # 方法1: 直接使用技能命令处理器
    print("\n📝 方法1: 使用技能命令处理器")
    print("-" * 40)

    from skill_commands import process_skill_command, show_help

    # 示例命令
    commands = [
        "!skill_status",
        "!skill_search 代码审查",
        "!skill_recommend 我需要处理PDF文件",
        "!skill_list",
        "!skill_detail code-review"
    ]

    for cmd in commands:
        print(f"\n📌 执行命令: {cmd}")
        result = process_skill_command(cmd)
        preview = result[:150] + "..." if len(result) > 150 else result
        print(f"📤 结果预览: {preview}")

    # 方法2: 直接在智能体中集成
    print("\n\n📝 方法2: 智能体直接集成")
    print("-" * 40)

    from agent_skill_retriever import get_skill_retriever, recommend_skills_for_task

    class EnhancedAgent:
        """增强版智能体，集成技能检索功能"""

        def __init__(self):
            self.skill_retriever = None

        def initialize_skills(self):
            """初始化技能检索功能"""
            try:
                self.skill_retriever = get_skill_retriever()
                print("✅ 技能检索功能初始化成功")
                return True
            except Exception as e:
                print(f"❌ 技能检索功能初始化失败: {e}")
                return False

        def process_user_input(self, user_input: str):
            """处理用户输入，自动推荐技能"""
            print(f"\n👤 用户输入: {user_input}")

            # 检查是否是技能相关命令
            if user_input.startswith("!"):
                return self.handle_skill_command(user_input)

            # 检查是否需要技能推荐
            if self.needs_skill_recommendation(user_input):
                print("🤖 检测到可能需要技能推荐，正在查找相关技能...")

                # 使用技能检索器查找相关技能
                skills = self.skill_retriever.find_relevant_skills(user_input, top_k=3)

                if skills:
                    skill_names = [skill['name'] for skill in skills]
                    return f"💡 根据您的需求，我推荐以下技能: {', '.join(skill_names)}"
                else:
                    return "🤔 没有找到完全匹配的技能，您可以尝试使用 !skill_search <关键词> 进行搜索。"

            # 普通处理逻辑
            return self.normal_response(user_input)

        def handle_skill_command(self, command: str):
            """处理技能命令"""
            from skill_commands import process_skill_command
            return process_skill_command(command)

        def needs_skill_recommendation(self, user_input: str) -> bool:
            """判断是否需要技能推荐"""
            keywords = [
                '怎么', '如何', '怎么用', '如何使用', '怎么使用',
                '工具', '技能', '功能', '插件', '扩展',
                '推荐', '建议', '找', '搜索', '查找'
            ]

            return any(keyword in user_input for keyword in keywords)

        def normal_response(self, user_input: str) -> str:
            """普通响应"""
            return f"我已收到您的消息: {user_input}"

    # 创建增强版智能体
    print("创建增强版智能体...")
    agent = EnhancedAgent()

    if agent.initialize_skills():
        # 测试用户输入
        test_inputs = [
            "我需要一个代码审查工具",
            "怎么处理PDF文件？",
            "推荐几个好用的技能",
            "!skill_search 代码",
            "普通的聊天消息"
        ]

        for user_input in test_inputs:
            response = agent.process_user_input(user_input)
            print(f"\n📨 输入: {user_input}")
            print(f"📤 响应: {response}")

    # 方法3: 作为工具/技能调用
    print("\n\n📝 方法3: 作为工具/技能调用")
    print("-" * 40)

    def skill_search_tool(query: str):
        """技能搜索工具"""
        from skill_commands import process_skill_command
        return process_skill_command(f"!skill_search {query}")

    def skill_recommend_tool(task: str):
        """技能推荐工具"""
        from skill_commands import process_skill_command
        return process_skill_command(f"!skill_recommend {task}")

    # 示例工具调用
    print("示例工具调用:")
    print(f"搜索工具调用: skill_search_tool('代码审查')")
    result = skill_search_tool('代码审查')
    print(f"结果预览: {result[:200]}...")

    print(f"\n推荐工具调用: skill_recommend_tool('自动化测试')")
    result = skill_recommend_tool('自动化测试')
    print(f"结果预览: {result[:200]}...")

    print("\n" + "=" * 60)
    print("✅ 集成示例完成")
    print("=" * 60)


def integration_guide():
    """集成指南"""
    print("\n📚 集成指南")
    print("=" * 60)

    guide = """
## 🚀 如何将技能检索集成到你的智能体中

### 1. 导入必要的模块
```python
from skill_commands import process_skill_command, show_help
from agent_skill_retriever import get_skill_retriever, recommend_skills_for_task
```

### 2. 在你的智能体类中初始化技能检索
```python
class YourAgent:
    def __init__(self):
        self.skill_retriever = None

    def initialize(self):
        # 初始化技能检索器
        try:
            self.skill_retriever = get_skill_retriever()
            print("技能检索功能已启用")
        except Exception as e:
            print(f"技能检索初始化失败: {e}")
```

### 3. 处理技能相关命令
```python
def handle_user_input(self, user_input: str):
    # 检查是否是技能命令
    if user_input.startswith('!'):
        return process_skill_command(user_input)

    # 检查是否需要技能推荐
    if self._needs_skill_recommendation(user_input):
        task_desc = self._extract_task_description(user_input)
        return recommend_skills_for_task(task_desc)

    # 其他处理逻辑...
```

### 4. 在需要时推荐技能
```python
def recommend_skill(self, task_description: str):
    from agent_skill_retriever import recommend_skills_for_task
    return recommend_skills_for_task(task_description)
```

### 5. 常用命令示例
- `!skill_search 代码审查` - 搜索代码审查相关技能
- `!skill_recommend PDF处理` - 推荐PDF处理技能
- `!skill_list` - 列出所有可用技能
- `!skill_status` - 查看系统状态
- `!skill_detail <技能名>` - 查看技能详情
```

## 🔧 高级集成选项

### 选项A: 作为工具调用
```python
# 在主智能体的工具列表中注册
tools.append({
    'name': 'skill_search',
    'description': '搜索相关技能',
    'function': lambda query: process_skill_command(f'!skill_search {query}')
})
```

### 选项B: 自动检测和推荐
```python
def auto_recommend_skills(user_input: str):
    '''自动检测用户输入是否需要技能推荐'''
    skill_keywords = ['工具', '技能', '插件', '扩展', '怎么', '如何']
    if any(keyword in user_input for keyword in skill_keywords):
        # 使用技能检索器查找相关技能
        skills = skill_retriever.find_relevant_skills(user_input, top_k=2)
        if skills:
            return f"🔍 找到相关技能: {', '.join(s.name for s in skills)}"
    return None
```

### 选项C: 上下文感知的技能推荐
```python
def context_aware_recommendation(user_input: str, conversation_history: list):
    '''基于对话历史的技能推荐'''
    # 分析对话历史
    context = " ".join([msg['content'] for msg in conversation_history[-3:]])

    # 结合上下文进行推荐
    enhanced_query = f"{context} {user_input}"
    return skill_retriever.recommend_skill_for_task(enhanced_query)
```

## 📊 性能优化建议

### 1. 延迟加载
```python
class LazySkillRetriever:
    def __init__(self):
        self._retriever = None

    @property
    def retriever(self):
        if self._retriever is None:
            self._retriever = get_skill_retriever()
        return self._retriever
```

### 2. 缓存搜索结果
```python
from functools import lru_cache

@lru_cache(maxsize=100)
def cached_skill_search(query: str, top_k: int = 3):
    return skill_retriever.find_relevant_skills(query, top_k)
```

### 3. 异步调用
```python
import asyncio
from concurrent.futures import ThreadPoolExecutor

async def async_skill_search(query: str):
    loop = asyncio.get_event_loop()
    with ThreadPoolExecutor() as executor:
        return await loop.run_in_executor(
            executor,
            lambda: skill_retriever.find_relevant_skills(query)
        )
```

## 🚨 注意事项

1. **环境变量**: 确保设置了 `MOONSHOT_API_KEY` 环境变量
2. **技能目录**: 确保 `skills/` 目录存在并包含技能文件
3. **首次使用**: 第一次运行需要构建索引，可能需要一些时间
4. **内存使用**: 向量索引会占用一定内存，建议在生产环境中监控内存使用

## 📈 监控和日志

```python
import logging

# 配置技能检索日志
skill_logger = logging.getLogger('skill_retriever')
skill_logger.setLevel(logging.INFO)

# 添加文件处理器
handler = logging.FileHandler('skill_retriever.log')
handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
skill_logger.addHandler(handler)
```

## 🔄 更新技能

```python
# 手动更新所有技能索引
skill_retriever.update_skills()

# 更新特定技能
skill_retriever.update_skills(['code-review', 'agent-builder'])
```
    """

    print(guide)


if __name__ == "__main__":
    print("🤖 技能检索系统集成示例")
    print("=" * 60)

    # 选择演示模式
    print("\n请选择演示模式:")
    print("1. 快速集成演示")
    print("2. 完整集成指南")
    print("3. 两者都看")

    choice = input("\n请输入选项 (1/2/3): ").strip()

    if choice == "1":
        integrate_with_main_agent()
    elif choice == "2":
        integration_guide()
    else:
        integrate_with_main_agent()
        integration_guide()

    print("\n🎉 集成示例完成!")
    print("\n💡 下一步:")
    print("1. 检查技能目录: ls skills/")
    print("2. 设置环境变量: export MOONSHOT_API_KEY=your_key")
    print("3. 运行测试: python test_skill_retrieval.py")
    print("4. 集成到你的智能体中")