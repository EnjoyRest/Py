import os
from typing import List

import requests
from llama_index.core import (
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
    SimpleDirectoryReader
)
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.llms.openai_like import OpenAILike
from llama_index.readers.file import PyMuPDFReader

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

# ===================== 构建向量索引 =====================

PERSIST_DIR = "llama_index/llama_index_default/storage"

if not os.path.exists(PERSIST_DIR):
    print(f"✅ 构建向量索引")
    # 第一次运行：读取文件 → 建索引 → 保存到磁盘
    local_loader = SimpleDirectoryReader(
        input_dir="data/llama_index_default",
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

    index = VectorStoreIndex.from_documents(documents)
    print(f"✅首次创建索引")

    index.storage_context.persist(persist_dir=PERSIST_DIR)
    print(f"✅索引持久化到：{PERSIST_DIR}")
else:
    # 后续运行：直接从磁盘加载索引
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)
    print("✅从本地加载索引")

# ===================== 统计向量数据库 =====================
all_node_ids = len(index.index_struct.nodes_dict)
print(f"📊 向量库节点总数 = {all_node_ids}")

# ===================== 查询 =====================

chat_engine = index.as_chat_engine(
    chat_mode="context",
    memory=ChatMemoryBuffer.from_defaults(token_limit=5000),  # 记忆
    system_prompt=(
        "你是一个聊天机器人"
        "优先基于检索的信息回答，如果没有则根据自身能力回答",
    ),
)

print(chat_engine.chat("詹姆斯是谁，如果没有则拒绝回答"))
print(chat_engine.chat("我问过关于世运电路的问题吗"))
print(chat_engine.chat("我问过关于詹姆斯的问题吗"))
print(chat_engine.chat("世运电路2023年上半年实现营业收入多少"))
print(chat_engine.chat("世运电路收盘价"))
# print(chat_engine.chat("我问过关于世运电路的问题吗"))
# print(chat_engine.chat("我问过关于詹姆斯的问题吗"))

for token in chat_engine.stream_chat("介绍世运电路").response_gen:
    print(token, end="")
