"""
技能检索系统测试脚本
测试新实现的技能检索功能
"""

import sys
import logging
from pathlib import Path

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

from skill_rag.skill_rag_system import SkillRAGSystem, SkillRAGConfig
from skill_rag.skill_data_preparation import SkillDataPreparation
from agent_skill_retriever import AgentSkillRetriever
from skill_commands import process_skill_command, show_help

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def test_skill_data_preparation():
    """测试技能数据准备模块"""
    print("🧪 测试技能数据准备模块...")
    try:
        data_module = SkillDataPreparation(skills_path="skills")

        # 1. 发现技能
        skill_names = data_module.discover_skills()
        print(f"✅ 发现技能: {skill_names}")

        # 2. 加载技能
        skills = data_module.load_skills()
        print(f"✅ 加载技能数: {len(skills)}")

        # 3. 创建文档
        documents = data_module.create_documents_from_skills()
        print(f"✅ 创建文档数: {len(documents)}")

        # 4. 文档分块
        chunks = data_module.chunk_documents()
        print(f"✅ 创建分块数: {len(chunks)}")

        # 5. 获取统计信息
        stats = data_module.get_statistics()
        print(f"✅ 统计信息: {stats}")

        print("🎉 技能数据准备模块测试通过!")
        return True

    except Exception as e:
        print(f"❌ 技能数据准备模块测试失败: {e}")
        return False


def test_skill_rag_system():
    """测试技能RAG系统"""
    print("\n🧪 测试技能RAG系统...")
    try:
        # 创建自定义配置
        config = SkillRAGConfig(
            skills_path="skills",
            index_save_path="./skill_vector_index_test",
            metadata_save_path="./skill_metadata_test.json",
            embedding_model="BAAI/bge-small-zh-v1.5",
            llm_model="kimi-k2-0711-preview",
            top_k=3,
            rerank_k=2,
            temperature=0.1,
            max_tokens=1024
        )

        # 创建技能RAG系统
        rag_system = SkillRAGSystem(config)

        # 1. 初始化系统
        rag_system.initialize_system()
        print("✅ 系统初始化完成")

        # 2. 构建知识库
        rag_system.build_knowledge_base()
        print("✅ 知识库构建完成")

        # 3. 测试搜索功能
        print("🔍 测试搜索功能...")
        results = rag_system.search_skills("代码审查", search_type="hybrid", top_k=3)
        print(f"✅ 搜索到 {len(results)} 个技能")

        for i, result in enumerate(results, 1):
            metadata = result.metadata
            print(f"  {i}. {metadata.get('skill_name', '未知')} ({metadata.get('skill_type', '未知')})")

        # 4. 测试推荐功能
        print("\n🎯 测试推荐功能...")
        recommendation = rag_system.get_skill_recommendation("我需要一个代码分析工具", stream=False)
        print(f"✅ 推荐结果长度: {len(recommendation)} 字符")
        if len(recommendation) > 200:
            print(f"推荐预览: {recommendation[:200]}...")

        # 5. 测试列表功能
        print("\n📋 测试列表功能...")
        code_skills = rag_system.list_skills_by_type("code")
        print(f"✅ 代码类型技能数: {len(code_skills)}")
        if code_skills:
            print(f"代码技能: {code_skills[:5]}...")

        # 6. 测试系统状态
        print("\n📊 测试系统状态...")
        stats = rag_system.get_system_stats()
        print(f"✅ 系统状态: {stats.get('initialized', False)}")
        print(f"技能总数: {stats.get('data', {}).get('total_skills', 0)}")

        print("🎉 技能RAG系统测试通过!")
        return True

    except Exception as e:
        print(f"❌ 技能RAG系统测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_agent_skill_retriever():
    """测试智能体技能检索器"""
    print("\n🤖 测试智能体技能检索器...")
    try:
        # 创建智能体技能检索器
        retriever = AgentSkillRetriever(skills_dir="skills")

        # 1. 初始化
        success = retriever.initialize()
        if not success:
            print("❌ 技能检索器初始化失败")
            return False

        print("✅ 智能体技能检索器初始化成功")

        # 2. 测试技能搜索
        print("🔍 测试技能搜索...")
        skills = retriever.find_relevant_skills("PDF处理", top_k=3)
        print(f"✅ 找到 {len(skills)} 个相关技能")
        if skills:
            for i, skill in enumerate(skills, 1):
                print(f"  {i}. {skill['name']} ({skill['type']}) - 相关度: {skill['relevance_score']:.3f}")

        # 3. 测试任务推荐
        print("\n🎯 测试任务推荐...")
        recommendation = retriever.recommend_skill_for_task("我需要一个自动化代码审查工具")
        print(f"✅ 推荐结果长度: {len(recommendation)} 字符")
        if len(recommendation) > 200:
            print(f"推荐预览: {recommendation[:200]}...")

        # 4. 测试可用技能列表
        print("\n📋 测试可用技能列表...")
        skill_list = retriever.list_available_skills()
        print(f"✅ 技能列表长度: {len(skill_list)} 字符")
        if len(skill_list) > 200:
            print(f"列表预览: {skill_list[:200]}...")

        # 5. 测试系统状态
        print("\n📊 测试系统状态...")
        status = retriever.get_system_status()
        print(f"✅ 系统状态长度: {len(status)} 字符")
        if len(status) > 200:
            print(f"状态预览: {status[:200]}...")

        print("🎉 智能体技能检索器测试通过!")
        return True

    except Exception as e:
        print(f"❌ 智能体技能检索器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_skill_commands():
    """测试技能命令处理器"""
    print("\n📝 测试技能命令处理器...")
    try:
        # 测试命令
        test_cases = [
            ("!skill_status", "系统状态检查"),
            ("!skill_list", "列出所有技能"),
            ("!skill_search 代码", "搜索代码相关技能"),
            ("!skill_search 审查", "搜索审查相关技能"),
            ("!skill_recommend 文档处理", "推荐文档处理技能"),
        ]

        all_passed = True
        for command, description in test_cases:
            print(f"\n📌 测试: {description}")
            print(f"  命令: {command}")

            try:
                result = process_skill_command(command)
                if result and not result.startswith("❌"):
                    print(f"  ✅ 通过 - 结果长度: {len(result)} 字符")
                    if len(result) > 150:
                        print(f"    预览: {result[:150]}...")
                else:
                    print(f"  ❌ 失败 - 结果: {result[:100]}...")
                    all_passed = False
            except Exception as e:
                print(f"  ❌ 异常: {e}")
                all_passed = False

        # 测试帮助命令
        print("\n📚 测试帮助信息...")
        help_text = show_help()
        print(f"✅ 帮助信息长度: {len(help_text)} 字符")
        if len(help_text) > 200:
            print(f"帮助预览: {help_text[:200]}...")

        if all_passed:
            print("\n🎉 技能命令处理器测试通过!")
            return True
        else:
            print("\n❌ 技能命令处理器测试有失败项")
            return False

    except Exception as e:
        print(f"❌ 技能命令处理器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_all_modules():
    """运行所有测试"""
    print("=" * 60)
    print("🚀 开始测试技能检索系统")
    print("=" * 60)

    test_results = []

    # 测试1: 技能数据准备模块
    test_results.append(("技能数据准备模块", test_skill_data_preparation()))

    # 测试2: 技能RAG系统
    test_results.append(("技能RAG系统", test_skill_rag_system()))

    # 测试3: 智能体技能检索器
    test_results.append(("智能体技能检索器", test_agent_skill_retriever()))

    # 测试4: 技能命令处理器
    test_results.append(("技能命令处理器", test_skill_commands()))

    # 汇总结果
    print("\n" + "=" * 60)
    print("📊 测试结果汇总")
    print("=" * 60)

    all_passed = True
    for test_name, passed in test_results:
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{test_name}: {status}")
        if not passed:
            all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 所有测试通过! 技能检索系统已成功实现并集成。")
    else:
        print("⚠️  部分测试失败，请检查以上错误信息。")

    print("\n💡 使用方法:")
    print("1. 在主智能体中导入: from skill_commands import process_skill_command")
    print("2. 处理技能命令: result = process_skill_command('!skill_search 代码审查')")
    print("3. 或者使用推荐: from agent_skill_retriever import recommend_skills_for_task")
    print("4. 获取推荐: result = recommend_skills_for_task('我需要一个PDF处理工具')")
    print("\n📚 更多命令请查看 help: show_help()")

    return all_passed


def quick_demo():
    """快速演示"""
    print("\n" + "=" * 60)
    print("🚀 技能检索系统快速演示")
    print("=" * 60)

    print("\n📁 当前技能目录内容:")
    from pathlib import Path
    skills_path = Path("skills")
    if skills_path.exists():
        skill_folders = [d.name for d in skills_path.iterdir() if d.is_dir()]
        print(f"  技能文件夹: {skill_folders}")
    else:
        print("  技能目录不存在，将自动创建")
        skills_path.mkdir(exist_ok=True)

    print("\n🔍 演示搜索技能:")
    print("  命令: !skill_search 代码")
    try:
        result = process_skill_command("!skill_search 代码")
        if len(result) > 300:
            print(f"  结果预览: {result[:300]}...")
        else:
            print(f"  结果: {result}")
    except Exception as e:
        print(f"  演示失败: {e}")

    print("\n🎯 演示任务推荐:")
    print("  命令: !skill_recommend 自动化测试")
    try:
        result = process_skill_command("!skill_recommend 自动化测试")
        if len(result) > 300:
            print(f"  结果预览: {result[:300]}...")
        else:
            print(f"  结果: {result}")
    except Exception as e:
        print(f"  演示失败: {e}")

    print("\n📋 演示技能列表:")
    print("  命令: !skill_list")
    try:
        result = process_skill_command("!skill_list")
        if len(result) > 300:
            print(f"  结果预览: {result[:300]}...")
        else:
            print(f"  结果: {result}")
    except Exception as e:
        print(f"  演示失败: {e}")

    print("\n✅ 演示完成!")


if __name__ == "__main__":
    # 运行完整测试
    test_all_modules()

    # 或者运行快速演示
    # quick_demo()