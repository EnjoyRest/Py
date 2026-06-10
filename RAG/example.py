"""
================================================================================
【高级 RAG 系统】快速入门示例
================================================================================

这是一个简单的示例文件，展示如何使用我们的高级 RAG 系统。

系统架构：
├── config.py              # 配置文件（ES地址、索引名称等）
├── index_creation.py      # 索引创建（文档解析、层级分块、创建索引）
├── query_engine.py        # 查询引擎（两阶段检索）
└── example.py             # 本文件：使用示例

================================================================================
使用步骤
================================================================================

步骤 1：准备文档
   将你的 PDF 文档放入 data/ 目录下

步骤 2：创建索引
   运行：python index_creation.py
   这会：
   - 解析 PDF 文档（使用 MinerU）
   - 进行层级分块（1024 + 256 tokens）
   - 创建文档摘要索引
   - 创建节点向量索引
   - 存储到 Elasticsearch

步骤 3：查询
   方式 A：运行交互式查询（本文件）
      python example.py
   
   方式 B：在代码中使用
      from query_engine import create_two_stage_query_engine
      query_engine = create_two_stage_query_engine()
      answer = query_engine.query("你的问题")

================================================================================
"""

import sys


def interactive_query():
    """
    交互式查询模式。
    用户可以不断输入问题，直到输入 'quit' 或 'exit' 退出。
    """
    print("\n" + "="*80)
    print("🚀 高级 RAG 系统 - 交互式查询")
    print("="*80)
    print("\n提示：输入你的问题，系统会使用两阶段检索来回答。")
    print("      输入 'quit' 或 'exit' 退出程序。\n")

    # 创建查询引擎
    from query_engine import create_two_stage_query_engine
    query_engine = create_two_stage_query_engine()

    # 交互式循环
    while True:
        try:
            # 获取用户输入
            query = input("\n💬 请输入你的问题: ").strip()
            
            # 检查是否退出
            if query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 再见！")
                break
            
            # 跳过空输入
            if not query:
                continue
            
            # 执行查询
            query_engine.query(query)
            
        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            print(f"\n❌ 发生错误: {e}")
            import traceback
            traceback.print_exc()


def simple_example():
    """
    简单示例：在代码中直接使用查询引擎。
    """
    print("\n" + "="*80)
    print("📖 简单示例")
    print("="*80)

    # 导入查询引擎
    from query_engine import create_two_stage_query_engine

    # 创建查询引擎
    print("\n1️⃣  创建查询引擎...")
    query_engine = create_two_stage_query_engine()

    # 定义几个示例问题
    questions = [
        "请介绍一下文档的主要内容",
        "文档中提到了哪些关键步骤？",
        "如何进行配置？",
    ]

    # 逐个提问
    print(f"\n2️⃣  提问 {len(questions)} 个示例问题...\n")
    for i, question in enumerate(questions):
        print(f"\n{'='*80}")
        print(f"问题 {i+1}: {question}")
        print(f"{'='*80}")
        answer = query_engine.query(question)


def main():
    """
    主函数：让用户选择模式。
    """
    print("\n" + "="*80)
    print("【高级 RAG 系统】快速入门")
    print("="*80)
    print("\n请选择模式：")
    print("  1. 交互式查询（推荐）")
    print("  2. 简单示例")
    print("  3. 退出")

    choice = input("\n请输入选择 (1/2/3): ").strip()

    if choice == "1":
        interactive_query()
    elif choice == "2":
        simple_example()
    elif choice == "3":
        print("\n👋 再见！")
    else:
        print("\n❌ 无效选择，默认使用交互式查询。")
        interactive_query()


if __name__ == "__main__":
    main()
