#!/usr/bin/env python3
"""
技能检索系统启动脚本
启动技能检索系统并进行基本测试
"""

import os
import sys
import logging
from pathlib import Path

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('skill_retriever_startup.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


def check_environment():
    """检查环境设置"""
    print("🔍 检查环境设置...")

    # 检查技能目录
    skills_dir = Path("skills")
    if not skills_dir.exists():
        print("⚠️  技能目录不存在，正在创建...")
        skills_dir.mkdir(exist_ok=True)
        print(f"✅ 已创建技能目录: {skills_dir.absolute()}")

        # 创建示例技能目录
        example_dirs = ["code-review", "agent-builder", "pdf", "mcp-builder"]
        for dir_name in example_dirs:
            skill_dir = skills_dir / dir_name
            skill_dir.mkdir(exist_ok=True)

            # 创建示例SKILL.md文件
            skill_md = skill_dir / "SKILL.md"
            if not skill_md.exists():
                skill_md.write_text(f"""---
name: {dir_name.replace('-', ' ').title()}
type: {'code' if 'code' in dir_name else 'builder' if 'builder' in dir_name else 'document'}
description: 这是一个示例{dir_name.replace('-', ' ')}技能
category: {dir_name.split('-')[0]}
tags: [example, {dir_name.split('-')[0]}]
complexity: medium
author: System
version: 1.0.0
---

# {dir_name.replace('-', ' ').title()} 技能

这是一个示例技能文件，用于演示技能检索系统的功能。

## 功能说明

这个技能提供了{dir_name.replace('-', ' ')}的相关功能。

## 使用方法

1. 安装依赖
2. 配置环境
3. 运行技能

## 注意事项

这是一个示例文件，实际使用时需要替换为真实的技能内容。
""")
                print(f"📄 已创建示例技能: {dir_name}")

    else:
        skill_folders = [d.name for d in skills_dir.iterdir() if d.is_dir()]
        print(f"✅ 技能目录已存在，包含 {len(skill_folders)} 个技能: {skill_folders}")

    # # 检查API密钥
    # if not os.getenv("MOONSHOT_API_KEY"):
    #     print("⚠️  MOONSHOT_API_KEY 环境变量未设置")
    #     print("💡 请设置: export MOONSHOT_API_KEY=your_api_key_here")
    #     print("   或修改代码使用其他LLM提供商")
    #     return False

    # print("✅ API密钥已设置")
    return True


def test_basic_functionality():
    """测试基本功能"""
    print("\n🧪 测试基本功能...")

    try:
        from skill_rag.skill_data_preparation import SkillDataPreparation
        from skill_rag.skill_index_builder import SkillIndexBuilder

        # 测试数据准备
        print("📊 测试数据准备...")
        data_module = SkillDataPreparation("skills")
        skills = data_module.load_skills()
        print(f"✅ 加载技能数: {len(skills)}")

        if skills:
            for skill in skills[:3]:  # 显示前3个技能
                print(f"  - {skill.skill_name} ({skill.skill_type}): {skill.description[:50]}...")

        # 测试索引构建
        print("🔍 测试索引构建...")
        index_builder = SkillIndexBuilder()
        index_builder.setup_embeddings()
        print("✅ 嵌入模型初始化成功")

        # 创建文档和分块
        documents = data_module.create_documents_from_skills()
        chunks = data_module.chunk_documents()
        print(f"✅ 创建 {len(documents)} 个文档，{len(chunks)} 个分块")

        # 构建索引
        vectorstore = index_builder.build_vector_index(chunks)
        print("✅ 向量索引构建成功")

        # 测试搜索
        print("🔎 测试向量搜索...")
        results = index_builder.similarity_search("代码", k=3)
        print(f"✅ 搜索到 {len(results)} 个结果")

        for i, result in enumerate(results, 1):
            skill_name = result.metadata.get('skill_name', '未知')
            print(f"  {i}. {skill_name}")

        return True

    except Exception as e:
        print(f"❌ 基本功能测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_system():
    """测试完整系统"""
    print("\n🚀 测试完整系统...")

    try:
        from agent_skill_retriever import AgentSkillRetriever

        # 创建技能检索器
        retriever = AgentSkillRetriever()

        # 初始化系统
        print("🔄 初始化系统...")
        success = retriever.initialize()
        if not success:
            print("❌ 系统初始化失败")
            return False

        print("✅ 系统初始化成功")

        # 测试搜索
        print("\n🔍 测试技能搜索...")
        test_queries = ["代码", "审查", "PDF", "构建"]

        for query in test_queries:
            print(f"  搜索: {query}")
            skills = retriever.find_relevant_skills(query, top_k=2)
            print(f"    结果: {len(skills)} 个技能")
            for skill in skills:
                print(f"      - {skill['name']} ({skill['type']}) - 分数: {skill['relevance_score']:.3f}")

        # 测试推荐
        print("\n🎯 测试技能推荐...")
        test_tasks = [
            "我需要一个代码质量检查工具",
            "请推荐一个文档处理技能",
            "有什么工具可以构建智能体"
        ]

        for task in test_tasks[:1]:  # 只测试第一个任务，避免太长的输出
            print(f"  任务: {task}")
            recommendation = retriever.recommend_skill_for_task(task)
            print(f"    推荐预览: {recommendation[:200]}..." if len(recommendation) > 200 else f"    推荐: {recommendation}")

        # 测试系统状态
        print("\n📊 测试系统状态...")
        status = retriever.get_system_status()
        print(f"    状态预览: {status[:200]}..." if len(status) > 200 else f"    状态: {status}")

        return True

    except Exception as e:
        print(f"❌ 完整系统测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def interactive_demo():
    """交互式演示"""
    print("\n" + "=" * 60)
    print("🤖 技能检索系统交互式演示")
    print("=" * 60)

    try:
        from skill_commands import process_skill_command, show_help

        print("\n📚 帮助信息:")
        help_text = show_help()
        print(help_text[:500] + "..." if len(help_text) > 500 else help_text)

        print("\n💡 可用命令:")
        print("  !skill_search <关键词>   - 搜索相关技能")
        print("  !skill_recommend <任务>  - 为任务推荐技能")
        print("  !skill_list              - 列出所有技能")
        print("  !skill_detail <技能名>   - 查看技能详情")
        print("  !skill_status            - 查看系统状态")
        print("  !help                    - 显示帮助")
        print("  !exit                    - 退出演示")

        while True:
            try:
                user_input = input("\n🔍 请输入命令 (或 !help): ").strip()

                if user_input.lower() in ['!exit', 'exit', 'quit', 'q']:
                    print("👋 再见!")
                    break
                elif user_input.lower() in ['!help', 'help']:
                    print(show_help())
                    continue
                elif user_input.startswith('!'):
                    print("⏳ 处理中...")
                    result = process_skill_command(user_input)

                    # 限制输出长度
                    if len(result) > 1000:
                        print(result[:1000])
                        print(f"... (共 {len(result)} 字符，已截断)")
                    else:
                        print(result)
                else:
                    print("💡 请输入以 ! 开头的命令，或输入 !help 查看帮助")

            except KeyboardInterrupt:
                print("\n\n👋 用户中断，再见!")
                break
            except Exception as e:
                print(f"❌ 错误: {e}")

    except Exception as e:
        print(f"❌ 交互式演示失败: {e}")


def main():
    """主函数"""
    print("=" * 60)
    print("🚀 技能检索系统启动脚本")
    print("=" * 60)

    # 检查环境
    if not check_environment():
        print("\n⚠️  环境检查失败，请解决问题后重试")
        return

    # 选择测试模式
    print("\n请选择测试模式:")
    print("1. 基本功能测试")
    print("2. 完整系统测试")
    print("3. 交互式演示")
    print("4. 全部测试")

    try:
        choice = input("\n请输入选项 (1/2/3/4): ").strip()

        if choice == "1":
            success = test_basic_functionality()
            print("\n✅ 基本功能测试完成" if success else "\n❌ 基本功能测试失败")
        elif choice == "2":
            success = test_full_system()
            print("\n✅ 完整系统测试完成" if success else "\n❌ 完整系统测试失败")
        elif choice == "3":
            interactive_demo()
        elif choice == "4":
            print("\n🔧 运行所有测试...")
            success1 = test_basic_functionality()
            success2 = test_full_system() if success1 else False

            if success1 and success2:
                print("\n🎉 所有测试通过!")
                print("\n💡 现在可以尝试交互式演示:")
                demo_choice = input("是否启动交互式演示? (y/n): ").strip().lower()
                if demo_choice == 'y':
                    interactive_demo()
            else:
                print("\n⚠️  部分测试失败")
        else:
            print("❌ 无效选项")

    except KeyboardInterrupt:
        print("\n\n👋 用户中断，再见!")
    except Exception as e:
        print(f"\n❌ 运行失败: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 60)
    print("📝 后续步骤:")
    print("1. 查看详细文档: cat SKILL_RAG_README.md")
    print("2. 运行集成示例: python skill_integration_example.py")
    print("3. 集成到你的智能体: 参考 skill_integration_example.py")
    print("4. 添加更多技能: 在 skills/ 目录下创建新的技能文件夹")
    print("=" * 60)


if __name__ == "__main__":
    main()