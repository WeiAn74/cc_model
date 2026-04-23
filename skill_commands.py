"""
技能检索命令集成示例
展示如何将技能检索集成到主智能体中
"""

import logging
from agent_skill_retriever import get_skill_retriever, recommend_skills_for_task, find_relevant_skills

logger = logging.getLogger(__name__)


class AgentSkillCommands:
    """智能体技能命令处理器"""

    def __init__(self):
        self.skill_retriever = None

    def initialize(self):
        """初始化技能检索器"""
        try:
            self.skill_retriever = get_skill_retriever()
            if self.skill_retriever and self.skill_retriever.initialized:
                logger.info("✅ 技能检索命令处理器已初始化")
                return True
            else:
                logger.warning("⚠️ 技能检索系统初始化失败")
                return False
        except Exception as e:
            logger.error(f"初始化技能检索命令处理器失败: {e}")
            return False

    def handle_command(self, command: str, args: list) -> str:
        """
        处理技能相关命令

        Args:
            command: 命令类型
            args: 命令参数

        Returns:
            命令执行结果
        """
        if not self.skill_retriever:
            if not self.initialize():
                return "❌ 技能检索系统初始化失败，请检查配置。"

        try:
            if command == "skill_search":
                return self._handle_skill_search(args)
            elif command == "skill_recommend":
                return self._handle_skill_recommend(args)
            elif command == "skill_list":
                return self._handle_skill_list(args)
            elif command == "skill_detail":
                return self._handle_skill_detail(args)
            elif command == "skill_status":
                return self._handle_skill_status(args)
            elif command == "skill_update":
                return self._handle_skill_update(args)
            else:
                return f"❌ 未知技能命令: {command}"

        except Exception as e:
            logger.error(f"处理技能命令失败: {e}")
            return f"❌ 处理技能命令失败: {str(e)}"

    def _handle_skill_search(self, args: list) -> str:
        """处理技能搜索命令"""
        if not args:
            return "❌ 请输入搜索关键词。例如: !skill_search 代码审查"

        query = " ".join(args)
        skills = self.skill_retriever.find_relevant_skills(query, top_k=5)

        if not skills:
            return f"🔍 没有找到与 '{query}' 相关的技能。"

        result = f"## 🔍 搜索结果: '{query}'\n\n"
        result += f"找到 {len(skills)} 个相关技能:\n\n"

        for i, skill in enumerate(skills, 1):
            result += f"### {i}. {skill['name']}\n"
            result += f"- **类型**: {skill['type']}\n"
            result += f"- **难度**: {skill['complexity']}\n"
            result += f"- **描述**: {skill['description'][:150]}...\n"
            result += f"- **标签**: {', '.join(skill['tags'][:3])}\n"
            result += f"- **相关度**: {skill['relevance_score']:.3f}\n\n"

        result += "💡 **提示**: 使用 `!skill_detail <技能名称>` 获取详细技能信息。"

        return result

    def _handle_skill_recommend(self, args: list) -> str:
        """处理技能推荐命令"""
        if not args:
            return "❌ 请输入任务描述。例如: !skill_recommend 我需要一个代码质量检查工具"

        task_description = " ".join(args)
        recommendation = self.skill_retriever.recommend_skill_for_task(task_description)

        if not recommendation:
            return "❌ 获取技能推荐失败。"

        # 确保返回字符串，限制长度避免过长的输出
        if len(recommendation) > 2000:
            recommendation = recommendation[:2000] + "...\n\n(输出内容过长，已截断)"

        return recommendation

    def _handle_skill_list(self, args: list) -> str:
        """处理技能列表命令"""
        skill_type = None
        complexity = None

        # 解析参数
        for arg in args:
            arg_lower = arg.lower()
            if arg_lower in ['code', 'review', 'builder', 'agent', 'document']:
                skill_type = arg_lower
            elif arg_lower in ['easy', 'medium', 'hard', 'simple', 'difficult']:
                if arg_lower == 'simple':
                    complexity = 'easy'
                elif arg_lower == 'difficult':
                    complexity = 'hard'
                else:
                    complexity = arg_lower

        if skill_type:
            skill_list = self.skill_retriever.list_available_skills(skill_type=skill_type)
        elif complexity:
            skill_list = self.skill_retriever.list_available_skills(complexity=complexity)
        else:
            skill_list = self.skill_retriever.list_available_skills()

        if not skill_list:
            return "❌ 获取技能列表失败。"

        return skill_list

    def _handle_skill_detail(self, args: list) -> str:
        """处理技能详情命令"""
        if not args:
            return "❌ 请输入技能名称。例如: !skill_detail code-review"

        skill_name = " ".join(args)
        detail = self.skill_retriever.get_skill_details(skill_name)

        if not detail:
            return f"❌ 没有找到名为 '{skill_name}' 的技能。"

        return detail

    def _handle_skill_status(self, args: list) -> str:
        """处理技能状态命令"""
        status = self.skill_retriever.get_system_status()
        return status

    def _handle_skill_update(self, args: list) -> str:
        """处理技能更新命令"""
        skill_names = args if args else None
        result = self.skill_retriever.update_skills(skill_names)

        if "失败" in result:
            return f"❌ {result}"
        else:
            return f"✅ {result}"


# 全局技能命令处理器实例
_skill_commands = None


def get_skill_commands():
    """获取全局技能命令处理器实例"""
    global _skill_commands
    if _skill_commands is None:
        _skill_commands = AgentSkillCommands()
    return _skill_commands


def process_skill_command(command_line: str) -> str:
    """
    处理技能命令

    Args:
        command_line: 完整的命令字符串

    Returns:
        命令执行结果
    """
    # 解析命令
    parts = command_line.strip().split()
    if not parts:
        return "❌ 无效的命令格式"

    command = parts[0]
    args = parts[1:] if len(parts) > 1 else []

    # 获取命令处理器
    skill_commands = get_skill_commands()

    # 处理命令
    if command.startswith("!"):
        command = command[1:]  # 去掉感叹号前缀

    return skill_commands.handle_command(command, args)


# 示例命令用法
EXAMPLE_COMMANDS = {
    "!skill_search 代码审查": "搜索与代码审查相关的技能",
    "!skill_recommend 我需要一个PDF处理工具": "推荐适合PDF处理任务的技能",
    "!skill_list code": "列出所有代码相关的技能",
    "!skill_list easy": "列出所有简单难度的技能",
    "!skill_detail agent-builder": "获取agent-builder技能的详细信息",
    "!skill_status": "查看技能检索系统状态",
    "!skill_update": "更新所有技能索引",
    "!skill_update code-review pdf": "更新指定技能的索引",
}


def show_help() -> str:
    """显示帮助信息"""
    help_text = "## 🤖 智能体技能检索命令\n\n"
    help_text += "以下命令可用于检索和推荐技能:\n\n"

    for cmd, desc in EXAMPLE_COMMANDS.items():
        help_text += f"- `{cmd}` - {desc}\n"

    help_text += "\n## 💡 使用示例\n"
    help_text += "1. 搜索技能: `!skill_search 代码分析`\n"
    help_text += "2. 推荐技能: `!skill_recommend 我需要一个自动化测试工具`\n"
    help_text += "3. 查看所有技能: `!skill_list`\n"
    help_text += "4. 获取技能详情: `!skill_detail code-review`\n\n"
    help_text += "## 🚀 快速开始\n"
    help_text += "使用 `!skill_status` 检查系统状态，然后尝试搜索或推荐技能！"

    return help_text


# 测试代码
if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(level=logging.INFO)

    print("🧪 测试技能检索命令处理器...")

    try:
        # 初始化技能命令处理器
        skill_commands = AgentSkillCommands()
        if skill_commands.initialize():
            print("✅ 技能命令处理器初始化成功")

            # 测试命令处理
            test_commands = [
                "!skill_status",
                "!skill_list",
                "!skill_search 代码",
                "!skill_recommend 文档处理"
            ]

            for cmd in test_commands:
                print(f"\n📝 测试命令: {cmd}")
                result = process_skill_command(cmd)
                print(f"📤 结果: {result[:200]}..." if len(result) > 200 else f"📤 结果: {result}")

            print("\n✅ 测试完成！")

        else:
            print("❌ 技能命令处理器初始化失败")

    except Exception as e:
        print(f"❌ 测试失败: {e}")