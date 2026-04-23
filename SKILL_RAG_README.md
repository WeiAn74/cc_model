# 智能体技能检索系统

基于RAG（检索增强生成）的智能体技能检索系统，可以智能地检索和推荐适合的技能来帮助主智能体完成任务。

## ✨ 特性

- **查询路由**: 智能识别查询意图，自动选择最佳处理方式
- **查询重写**: 优化用户查询，提高检索准确性
- **父子索引**: 基于文档结构的分层索引，支持多粒度检索
- **混合检索**: 结合向量检索和BM25关键词检索
- **检索重排**: 使用RRF（Reciprocal Rank Fusion）算法进行结果重排
- **元数据过滤**: 支持按技能类型、难度、标签等多维度过滤
- **智能推荐**: 根据任务描述智能推荐最合适的技能

## 📁 项目结构

```
skill_rag/
├── __init__.py              # 包初始化
├── config.py               # 配置文件
├── skill_data_preparation.py  # 技能数据准备模块
├── skill_index_builder.py   # 技能索引构建模块
├── skill_retrieval_optimizer.py  # 检索优化模块
├── skill_generation_integrator.py  # 生成集成模块
└── skill_rag_system.py     # 主系统类

agent_skill_retriever.py    # 智能体技能检索器
skill_commands.py          # 技能命令处理器
test_skill_retrieval.py    # 测试脚本
skill_integration_example.py # 集成示例
requirements.txt           # 依赖包列表
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r skill_rag/requirements.txt
```

### 2. 设置环境变量

```bash
# 设置Moonshot API密钥（或其他LLM提供商）
export MOONSHOT_API_KEY=your_api_key_here
```

### 3. 准备技能数据

确保 `skills/` 目录包含技能文件，每个技能一个子目录，包含 `SKILL.md` 文件。

示例技能结构:
```
skills/
├── code-review/
│   ├── SKILL.md
│   ├── scripts/
│   └── references/
├── agent-builder/
│   ├── SKILL.md
│   └── scripts/
└── pdf/
    ├── SKILL.md
    └── scripts/
```

### 4. 基本使用

```python
from agent_skill_retriever import get_skill_retriever

# 初始化技能检索器
retriever = get_skill_retriever()

# 搜索相关技能
skills = retriever.find_relevant_skills("代码审查", top_k=3)

# 为任务推荐技能
recommendation = retriever.recommend_skill_for_task("我需要一个PDF处理工具")

# 列出可用技能
skill_list = retriever.list_available_skills()
```

### 5. 使用命令处理器

```python
from skill_commands import process_skill_command

# 处理技能相关命令
result = process_skill_command("!skill_search 代码审查")
result = process_skill_command("!skill_recommend 自动化测试")
result = process_skill_command("!skill_list")
result = process_skill_command("!skill_status")
```

## 🔧 集成到现有智能体

### 简单集成

```python
from skill_commands import process_skill_command

def handle_user_input(user_input: str):
    # 检查是否是技能命令
    if user_input.startswith("!"):
        return process_skill_command(user_input)
    
    # 其他处理逻辑...
    return "处理用户输入..."
```

### 高级集成

```python
from agent_skill_retriever import AgentSkillRetriever

class EnhancedAgent:
    def __init__(self):
        self.skill_retriever = AgentSkillRetriever()
        self.skill_retriever.initialize()
    
    def process_task(self, task_description: str):
        # 为任务推荐技能
        recommendation = self.skill_retriever.recommend_skill_for_task(task_description)
        
        # 如果找到相关技能，建议用户使用
        if "抱歉" not in recommendation:
            return f"建议使用相关技能:\n{recommendation}"
        
        return "未找到合适的技能，请尝试其他描述。"
```

## 📋 可用命令

| 命令 | 说明 | 示例 |
|------|------|------|
| `!skill_search <关键词>` | 搜索相关技能 | `!skill_search 代码审查` |
| `!skill_recommend <任务描述>` | 为任务推荐技能 | `!skill_recommend 我需要PDF处理工具` |
| `!skill_list [类型/难度]` | 列出技能 | `!skill_list code` `!skill_list easy` |
| `!skill_detail <技能名>` | 查看技能详情 | `!skill_detail code-review` |
| `!skill_status` | 查看系统状态 | `!skill_status` |
| `!skill_update [技能名...]` | 更新技能索引 | `!skill_update code-review pdf` |

## 🔍 技术架构

### 1. 数据准备
- 自动发现技能目录
- 解析SKILL.md文件提取元数据
- 智能文档分块（父子索引）

### 2. 索引构建
- 使用FAISS构建向量索引
- 支持中文嵌入模型（BAAI/bge-small-zh-v1.5）
- 自动保存和加载索引

### 3. 检索优化
- 混合检索（向量+BM25）
- RRF重排算法
- 元数据过滤
- 查询重写和路由

### 4. 生成集成
- 支持多种LLM（默认Kimi）
- 智能回答生成
- 流式输出支持

## ⚙️ 配置选项

```python
from skill_rag import SkillRAGConfig

# 自定义配置
config = SkillRAGConfig(
    skills_path="my_skills",           # 技能目录路径
    index_save_path="./my_index",      # 索引保存路径
    embedding_model="BAAI/bge-large-zh-v1.5",  # 嵌入模型
    llm_model="gpt-4",                 # LLM模型
    top_k=5,                          # 返回结果数量
    temperature=0.1,                   # 生成温度
    max_tokens=2048                    # 最大token数
)
```

## 🧪 测试

运行测试脚本验证系统功能：

```bash
# 运行完整测试
python test_skill_retrieval.py

# 快速演示
python test_skill_retrieval.py --demo

# 查看集成示例
python skill_integration_example.py
```

## 📊 性能优化

### 索引优化
- 使用轻量级嵌入模型
- 合理设置分块大小
- 定期更新索引

### 检索优化
- 缓存常用查询结果
- 异步检索调用
- 结果预加载

## 🐛 故障排除

### 常见问题

1. **API密钥错误**
   ```
   ValueError: 请设置 MOONSHOT_API_KEY 环境变量
   ```
   解决方法: `export MOONSHOT_API_KEY=your_key`

2. **技能目录不存在**
   ```
   FileNotFoundError: 技能路径不存在: skills
   ```
   解决方法: 创建 `skills/` 目录并添加技能文件

3. **索引构建失败**
   ```
   ModuleNotFoundError: No module named 'faiss'
   ```
   解决方法: `pip install faiss-cpu`

4. **检索结果为空**
   - 检查技能文件格式是否正确
   - 尝试更具体的查询关键词
   - 检查索引是否成功构建

### 调试模式

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# 运行检索...
```

## 🔄 更新和维护

### 添加新技能
1. 在 `skills/` 目录下创建新技能目录
2. 添加 `SKILL.md` 文件和可选的其他文件
3. 运行索引更新: `python -c "from agent_skill_retriever import get_skill_retriever; retriever = get_skill_retriever(); retriever.update_skills()"`

### 更新索引
```python
# 更新所有技能索引
retriever.update_skills()

# 更新特定技能
retriever.update_skills(['new-skill-1', 'new-skill-2'])
```

## 📈 监控和日志

系统会自动记录以下信息：
- 技能加载和索引构建状态
- 检索查询和结果
- 系统性能和错误信息

日志文件: `skill_retriever.log`

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个项目！

## 📄 许可证

MIT License