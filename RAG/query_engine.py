"""
================================================================================
【高级 RAG 系统】查询引擎模块
================================================================================

本模块实现了「两阶段检索」策略，结合了文档摘要索引和层级节点索引的优势。

================================================================================
两阶段检索原理详解
================================================================================

为什么需要两阶段检索？
----------------------------------------------------------------------------

想象一下场景：你有 100 个技术文档，想找"如何配置防火墙"的答案。

【传统方法】直接在所有文档中检索：
   - 问题：可能找到 100 个相关片段，但很多来自不相关的文档
   - 结果：LLM 可能被不相关的信息干扰，回答质量下降

【我们的两阶段方法】：
   
   阶段1：粗筛（快速缩小范围）
      → 从摘要索引中找到最相关的 2-3 个文档
      → 比如找到了"防火墙配置指南.pdf"和"网络安全入门.pdf"
   
   阶段2：精搜（在相关文档中深度检索）
      → 只在这 2-3 个文档的节点中使用层级分块检索
      → 找到最相关的 10-20 个节点
      → 使用 AutoMergingRetriever 自动合并相关节点
   
   → 合并后的完整上下文 → 生成答案！

优势：
   - 更快：先粗筛减少检索范围
   - 更准：避免被不相关文档干扰
   - 更完整：层级分块+自动合并，保证上下文完整性

================================================================================
什么是 AutoMergingRetriever？
================================================================================

AutoMergingRetriever 是 LlamaIndex 的一个强大工具，专门用于层级分块！

工作原理：
   1. 先检索到一些子节点（小片段，256 tokens）
   2. 检查这些子节点是否来自同一个父节点
   3. 如果是，自动合并成更大的上下文（父节点，1024 tokens）
   4. 这样既保证了检索的精确性，又保证了上下文的完整性！

举个例子：
   假设文档内容是：
      "防火墙配置步骤：
      1. 登录管理界面
      2. 找到安全设置
      3. 启用防火墙
      4. 配置规则"
   
   层级分块后：
      父节点（1024 tokens）：包含全部 4 个步骤
      子节点（256 tokens）：步骤 1-2，步骤 3-4
   
   检索时：
      如果同时找到了"步骤 1-2"和"步骤 3-4"
      AutoMergingRetriever 会自动合并成完整的 4 个步骤！

================================================================================
"""

from elasticsearch import Elasticsearch
from llama_index.core import (
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.indices.document_summary import DocumentSummaryIndex
from llama_index.core.node_parser import HierarchicalNodeParser
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.vector_stores.types import MetadataFilters, ExactMatchFilter
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.elasticsearch import ElasticsearchStore

# 导入配置文件
from config import (
    ES_HOST,
    ES_TIMEOUT,
    ES_SUMMARY_INDEX,
    ES_NODE_INDEX,
    CHUNK_SIZES,
    SUMMARY_SIMILARITY_TOP_K,
    NODE_SIMILARITY_TOP_K
)

# ==================== 自定义 Mapping 配置 ====================
VECTOR_FIELD_NAME = "content_1536_vec"
TEXT_FIELD_NAME = "content_kwd"


# ==================== 继承 VectorIndexRetriever 的混合检索器 ====================
class FusionVectorIndexRetriever(VectorIndexRetriever):
    """
    继承自 VectorIndexRetriever 的混合检索器
    
    目的：将 QueryFusionRetriever 的功能集成到 VectorIndexRetriever 接口中，
         使 AutoMergingRetriever 可以直接使用混合检索能力
    
    特性：
        - 继承 VectorIndexRetriever，满足类型要求
        - 内部使用 QueryFusionRetriever 执行混合检索
        - 保持 VectorIndexRetriever 的所有接口兼容性
    """

    def __init__(
            self,
            index,
            fusion_retriever,
            similarity_top_k: int = 5,
            **kwargs
    ):
        """
        初始化混合检索器
        
        参数：
            index: VectorStoreIndex 对象（父类要求）
            fusion_retriever: QueryFusionRetriever 对象（实际执行检索）
            similarity_top_k: 返回结果数量
            **kwargs: 其他父类参数
        """
        # 调用父类初始化
        super().__init__(
            index=index,
            similarity_top_k=similarity_top_k,
            **kwargs
        )
        # 保存融合检索器
        self._fusion_retriever = fusion_retriever

    def retrieve(self, query_bundle):
        """
        执行检索（同步）
        
        参数：
            query_bundle: 查询对象
            
        返回：
            检索结果列表（NodeWithScore 对象）
        """
        # 使用融合检索器执行检索
        return self._fusion_retriever.retrieve(query_bundle)

    async def aretrieve(self, query_bundle):
        """
        执行检索（异步）
        
        参数：
            query_bundle: 查询对象
            
        返回：
            检索结果列表（NodeWithScore 对象）
        """
        # 使用融合检索器执行异步检索
        return await self._fusion_retriever.aretrieve(query_bundle)


def load_indices():
    """
    在查询之前，我们需要先加载：
    1. 文档摘要索引（用于第一阶段粗筛）
    2. 节点向量索引（用于第二阶段精搜）
    3. 层级解析器（用于 AutoMergingRetriever）
    
    返回：
        (summary_index, vector_index, node_storage, node_parser)
    """
    print("-" * 80)
    print("【初始化】加载索引")

    es_client = Elasticsearch([ES_HOST], request_timeout=ES_TIMEOUT)

    # ------------------------ 1. 加载文档摘要索引 ------------------------
    summary_store = ElasticsearchStore(
        es_client=es_client,
        index_name=ES_SUMMARY_INDEX,
        embedding_field=VECTOR_FIELD_NAME,
        text_field=TEXT_FIELD_NAME,
    )
    summary_storage = StorageContext.from_defaults(vector_store=summary_store)
    summary_index = DocumentSummaryIndex(storage_context=summary_storage)
    print("✅ 文档摘要索引加载完成")

    # ------------------------ 2. 加载节点向量索引 ------------------------
    node_store = ElasticsearchStore(
        es_client=es_client,
        index_name=ES_NODE_INDEX,
        embedding_field=VECTOR_FIELD_NAME,
        text_field=TEXT_FIELD_NAME,
    )
    node_storage = StorageContext.from_defaults(vector_store=node_store)
    vector_index = VectorStoreIndex(storage_context=node_storage)
    print("✅ 节点向量索引加载完成")

    # ------------------------ 3. 创建层级解析器（与创建索引时保持一致）------------------------
    node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=CHUNK_SIZES)
    print("✅ 层级解析器初始化完成")
    print()

    return summary_index, vector_index, node_storage, node_parser


def create_two_stage_query_engine():
    """
    创建两阶段查询引擎

    返回：
        TwoStageQueryEngine 对象，可直接用于查询
    """
    # 先加载索引
    summary_index, vector_index, node_storage, node_parser = load_indices()

    class TwoStageQueryEngine:
        """
        两阶段查询引擎类

        阶段1：从摘要索引中检索相关文档
        阶段2：在相关文档的节点中使用层级分块检索
        """

        def __init__(self, summary_index, vector_index, node_storage, node_parser):
            """
            初始化查询引擎
            
            参数：
                summary_index: 文档摘要索引
                vector_index: 节点向量索引
                node_storage: 节点存储上下文
                node_parser: 层级解析器
            """
            self.summary_index = summary_index
            self.vector_index = vector_index
            self.node_storage = node_storage
            self.node_parser = node_parser

        def query(self, query_str: str) -> str:
            """
            执行查询
            
            参数：
                query_str: 用户的问题字符串
                
            返回：
                LLM 生成的答案字符串
            """

            # ------------------------ 阶段1：从摘要索引中检索相关文档 ------------------------
            print("-" * 80)
            print("【阶段1】从文档摘要索引中检索")

            summary_retriever = self.summary_index.as_retriever(
                similarity_top_k=SUMMARY_SIMILARITY_TOP_K
            )
            summary_nodes = summary_retriever.retrieve(query_str)

            # 提取相关文档的文件名
            file_names = []
            for i, node in enumerate(summary_nodes):
                file_name = node.metadata.get("file_name")
                if file_name and file_name not in file_names:
                    file_names.append(file_name)
                print(f"   {i + 1}. {file_name} (相关度：{node.score:.4f})")
            print(f"✅ 找到 {len(file_names)} 个相关文档：{file_names}")

            # ------------------------ 阶段2：在相关文档的节点中使用混合检索 ------------------------
            print("-" * 80)
            print("【阶段2】在相关文档的节点中检索（混合检索：向量 + 全文）")

            if not file_names:
                # 如果没有找到相关文档，就检索所有节点
                print(" ⚠️ 没有找到相关文档，检索所有节点")
                # 创建向量检索器
                vector_retriever = VectorIndexRetriever(
                    index=self.vector_index,
                    similarity_top_k=NODE_SIMILARITY_TOP_K,
                )
                # 创建 BM25 全文检索器（使用 content_ltks 字段）
                bm25_retriever = BM25Retriever.from_defaults(
                    index=self.vector_index,
                    similarity_top_k=NODE_SIMILARITY_TOP_K,
                )
                # 创建混合检索器（向量检索 + 全文检索）
                fusion_retriever = QueryFusionRetriever(
                    retrievers=[bm25_retriever, vector_retriever],
                    retriever_weights=[0.3, 0.7],  # [BM25权重, 向量权重]
                    num_queries=1,  # 使用原始查询（不生成变体）
                )
                # 使用继承自 VectorIndexRetriever 的混合检索器
                base_retriever = FusionVectorIndexRetriever(
                    index=self.vector_index,
                    fusion_retriever=fusion_retriever,
                    similarity_top_k=NODE_SIMILARITY_TOP_K,
                )
            else:
                # 构建元数据过滤器，只检索特定文件名的节点
                filters = MetadataFilters(
                    filters=[
                        ExactMatchFilter(
                            key="file_name",
                            value=file_name,
                        )
                        for file_name in file_names
                    ],
                    condition="or",
                )
                # 创建向量检索器
                vector_retriever = VectorIndexRetriever(
                    index=self.vector_index,
                    similarity_top_k=NODE_SIMILARITY_TOP_K,
                    filters=filters,
                )
                # 创建 BM25 全文检索器（使用 content_ltks 字段）
                bm25_retriever = BM25Retriever.from_defaults(
                    index=self.vector_index,
                    similarity_top_k=NODE_SIMILARITY_TOP_K,
                )
                # 创建混合检索器（向量检索 + 全文检索）
                fusion_retriever = QueryFusionRetriever(
                    retrievers=[bm25_retriever, vector_retriever],
                    retriever_weights=[0.3, 0.7],  # [BM25权重, 向量权重]
                    num_queries=1,  # 使用原始查询（不生成变体）
                )
                # 使用继承自 VectorIndexRetriever 的混合检索器
                base_retriever = FusionVectorIndexRetriever(
                    index=self.vector_index,
                    fusion_retriever=fusion_retriever,
                    similarity_top_k=NODE_SIMILARITY_TOP_K,
                )

            # ------------------------ 阶段3 AutoMergingRetriever 自动合并节点 ------------------------
            print("-" * 80)
            print("【阶段3】AutoMergingRetriever 自动合并节点")

            auto_merging_retriever = AutoMergingRetriever(
                base_retriever,  # ✅ 使用代理包装后的混合检索器
                self.node_storage,
                verbose=True,  # 开启详细输出，方便调试
            )

            # ------------------------ 阶段4 LLM 生成答案 ------------------------
            print("-" * 80)
            print("【阶段4】LLM 生成答案")

            query_engine = RetrieverQueryEngine(
                retriever=auto_merging_retriever,
            )
            result = query_engine.query(query_str)

            print("💡 答案：")
            print("-" * 80)
            print(str(result))
            print("-" * 80)
            return str(result)

    return TwoStageQueryEngine(summary_index, vector_index, node_storage, node_parser)


def main():
    # 创建查询引擎
    query_engine = create_two_stage_query_engine()
    # 执行查询
    query_engine.query("这是一个测试问题，请简要回答")


if __name__ == "__main__":
    main()
