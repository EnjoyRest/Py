import os
from typing import List

import faiss
import requests
from llama_index.core import (
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
    SimpleDirectoryReader
)
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.llms.openai_like import OpenAILike
from llama_index.readers.file import PyMuPDFReader
from llama_index.vector_stores.faiss import FaissVectorStore

API_KEY = "ark-52167677-c9de-4d8b-b82f-f6d90feecc9f-ca122"
API_BASE = "https://ark.cn-beijing.volces.com/api/v3"
EP_ID = "ep-m-20260501204038-jngpk"


class VisionEmbedding(BaseEmbedding):
    def _get_text_embedding(self, text: str) -> List[float]:
        url = f"{API_BASE}/embeddings/multimodal"
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        }
        data = {"model": EP_ID, "input": [{"text": text, "type": "text"}]}
        resp = requests.post(url, headers=headers, json=data)
        result = resp.json()
        print(f"向量: {result}")
        if "data" not in result:
            raise Exception(f"embedding模型失败: {result}")
        return result["data"]["embedding"]

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_text_embedding(query)


# ===================== LLM 配置 =====================
llm = OpenAILike(
    model="doubao-seed-2-0-mini-260215",
    api_base=API_BASE,
    api_key=API_KEY,
    temperature=0.7,
    is_chat_model=True,
)
# ===================== embedding 配置 =====================
embed_model = VisionEmbedding()

Settings.llm = llm
Settings.embed_model = embed_model

# ===================== 查看文档切分内容 =====================
local_loader = SimpleDirectoryReader(
    input_dir="data/llama_index_faiss",
    required_exts=[".pdf", ".docx", ".pptx", ".epub", ".md"],
    file_extractor={
        ".pdf": PyMuPDFReader(),
    }
)
documents = local_loader.load_data()
print(f"✅ 成功读取文档数量：{len(documents)} 篇")
print(f"📝 文档文本预览：")
for i, doc in enumerate(documents):
    print(f"\n--- 文档 {i + 1}: {doc.metadata['file_name']} ---")
    print("-" * 60)
    print(doc.text)
    print("-" * 60)

# ===================== 构建向量索引 =====================

PERSIST_DIR = "llama_index/llama_index_faiss/storage"

if not os.path.exists(PERSIST_DIR):
    print(f"📊 构建向量索引")
    # 第一次运行：读取文件 → 建索引 → 保存到磁盘
    local_loader = SimpleDirectoryReader(
        input_dir="data/llama_index_faiss",
        required_exts=[".pdf", ".docx", ".pptx", ".epub", ".md"],
        file_extractor={
            ".pdf": PyMuPDFReader(),
        }
    )
    documents = local_loader.load_data()
    print(f"✅ 文档数量：{len(documents)}")
    print(f"📝 文档文本预览：")
    for i, doc in enumerate(documents):
        print(f"\n--- 文档 {i + 1}: {doc.metadata['file_name']} ---")
        print("-" * 60)
        print(doc.text if doc.text else "(空)")
        print("-" * 60)

    # 1.
    # documents (原始文档)
    #   ↓ [切分]
    # nodes (文本块节点)
    splitter = SentenceSplitter(
        chunk_size=1024,  # 每个文本块的最大token数
        chunk_overlap=100,  # 相邻块之间的重叠token数
        paragraph_separator="\n\n",  # 段落分隔符
        secondary_chunking_regex="<table>(.+?)</table>",  # 次要分块规则（表格）
        tokenizer=None
    )
    nodes = splitter.get_nodes_from_documents(documents)
    print(f"📊 文本块节点 = {len(nodes)}")

    # 2. 模型向量维度
    sample_embedding = embed_model.get_text_embedding("test_sample_embedding_dimension")
    dimension = len(sample_embedding)
    print(f"📊 embedding模型向量维度: {dimension}")

    # 3.
    # faiss_index (FAISS原生索引对象)
    #     ↓ [包装]
    # store (FaissVectorStore - LlamaIndex的向量存储接口)
    #     ↓ [放入]
    # storage_context (存储上下文，管理vector_store/doc_store等)
    #     ↓ [构建]
    # index (VectorStoreIndex - 核心索引对象，对外接口)
    faiss_index = faiss.IndexFlatL2(dimension)
    vector_store = FaissVectorStore(
        faiss_index=faiss_index
    )
    storage = StorageContext.from_defaults(
        vector_store=vector_store
    )
    vector_index = VectorStoreIndex(
        nodes,
        storage_context=storage,
    )
    print(f"✅首次创建索引")

    vector_index.storage_context.persist(persist_dir=PERSIST_DIR)
    print(f"✅索引持久化到：{PERSIST_DIR}")
else:
    # 后续运行：直接从磁盘加载索引

    # 加载 FAISS 二进制数据
    #    ↓
    # 重建 FAISS 原生索引
    #    ↓
    # 创建 FaissVectorStore 包装FAISS 原生索引
    vector_store = FaissVectorStore.from_persist_dir(PERSIST_DIR)
    storage = StorageContext.from_defaults(
        vector_store=vector_store,
        persist_dir=PERSIST_DIR
    )
    vector_index = load_index_from_storage(storage)
    print("✅从本地加载索引")

# ===================== 统计向量数据库 =====================
all_node_ids = len(vector_index.index_struct.nodes_dict)
print(f"📊 向量库节点总数 = {all_node_ids}")

# ===================== 查询 =====================
# 1.创建向量检索器
retriever = VectorIndexRetriever(
    index=vector_index,
    similarity_top_k=3  # 召回top-5最相关的块
)
# 2.创建查询引擎
query_engine = RetrieverQueryEngine.from_args(
    retriever=retriever
)
# 3.执行查询
# 用户问题
#    ↓
# query_engine.query()
#    ↓
# RetrieverQueryEngine 内部调用 retriever
#    ↓
# VectorIndexRetriever.retrieve()
#    ↓
# VectorStoreIndex (通过 storage_context)
#    ↓
# FaissVectorStore
#    ↓
# FAISS 原生索引
#    ↓
# FAISS 执行相似度搜索，返回 top-k 结果
#    ↓
# 召回相关文档块
#    ↓
# LLM 基于上下文生成回答
#    ↓
# 返回给用户
print(query_engine.query("世运电路收盘价"))
print(query_engine.query("同仁堂安宫牛黄丸的市场价格，中文回答"))

# 检索结果
retrieved_nodes = retriever.retrieve("世运电路收盘价")
print(f"📊 检索到的节点数 =  {len(retrieved_nodes)}")
# 按相似度得分降序排序（得分高的在前）
retrieved_nodes = sorted(retrieved_nodes, key=lambda x: x.score, reverse=True)
for i, node in enumerate(retrieved_nodes):
    print(f"\n节点 {i + 1}:")
    print(f"相似度得分: {node.score}")
    print(f"内容: {node.node.text}")
    print("-" * 50)