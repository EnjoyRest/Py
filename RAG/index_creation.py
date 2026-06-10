"""
================================================================================
【高级 RAG 系统】索引创建模块
================================================================================

本模块实现了「文档摘要索引 + 文档内层级分块 + 文档结构分块」的混合策略，
用于解决传统 RAG 系统中的以下常见问题：

1. 短距离知识分散：相邻句子间的指代不明（如"这个操作很关键"与"查看设备指示灯"）
2. 长距离知识分散：跨文档的完整步骤（如步骤1-3在文档A，步骤4-5在文档B）
3. 保留文档原始结构：Markdown 标题、列表等

================================================================================
核心组合策略原理
================================================================================

一、什么是层级分块（Hierarchical Chunking）？
   ----------------------------------------------------------------------------
   传统分块方法：将文档切成固定大小的片段（如每块 512 个 tokens）
   问题：
   - 可能切断一句话或一个完整的意思
   - 丢失上下文关联
   - 检索时可能只找到片段，不够完整
   
   层级分块（我们使用 chunk_sizes=[1024, 256]）：
   - 第一级（父节点）：1024 tokens - 较大的块，保持更多上下文
   - 第二级（子节点）：256 tokens - 较小的块，精确匹配细节
   - 优势：检索时可以按需合并，既保证精确性又保证完整性
   
二、什么是文档摘要索引？
   ----------------------------------------------------------------------------
   不是直接检索文档内容，而是先检索文档摘要！
   工作流程：
   1. 为每个文档生成一个摘要（概括文档讲了什么）
   2. 将摘要向量化存入索引
   3. 用户查询时，先从摘要中找到最相关的几个文档
   4. 只在这些文档中进行详细检索
   
   优势：
   - 快速缩小范围（比如 100 个文档 → 先找 2 个最相关的）
   - 避免被不相关文档干扰
   
三、两阶段检索的完整流程
   ----------------------------------------------------------------------------
   阶段1：粗筛 → 从摘要索引中找到相关文档（2-3个）
   阶段2：精搜 → 在相关文档的节点中使用层级分块检索（10-20个节点）
   → 合并相关节点 → 生成答案
   
================================================================================
"""

import hashlib
import os
from typing import ClassVar
from typing import List

import jieba
import magic_pdf.model as model_config
import nltk
from elasticsearch import Elasticsearch
from llama_index.core import (
    Document,
    VectorStoreIndex,
    StorageContext,
)
from llama_index.core.indices.document_summary import DocumentSummaryIndex
from llama_index.core.node_parser import MarkdownNodeParser, HierarchicalNodeParser
from llama_index.core.node_parser.interface import NodeParser
from llama_index.core.schema import NodeRelationship
from llama_index.core.schema import TextNode
from llama_index.vector_stores.elasticsearch import ElasticsearchStore

# 导入配置文件
from config import (
    ES_HOST,
    ES_TIMEOUT,
    ES_SUMMARY_INDEX,
    ES_NODE_INDEX,
    DATA_DIR,
)
from llama_index_es import (
    MinerUDirectoryReader,
    VisionEmbedding
)

# ==================== 自定义 Mapping 配置 ====================
VECTOR_FIELD_NAME = "content_1536_vec"
TEXT_FIELD_NAME = "content_kwd"


def create_custom_index_mapping(es_client, index_name):
    """创建符合自定义 Mapping 的索引，包含所有自定义字段"""
    mapping = {
        "settings": {
            "index": {
                "number_of_shards": 1,
                "number_of_replicas": 2
            }
        },
        "mappings": {
            "dynamic_templates": [
                {"int": {"match": "*_int", "mapping": {"type": "integer"}}},
                {"long": {"match": "*_long", "mapping": {"type": "long"}}},
                {"tks": {"match": "*_tks", "mapping": {"type": "text", "analyzer": "whitespace"}}},
                {"ltks": {"match": "*_ltks", "mapping": {"type": "text", "analyzer": "whitespace"}}},
                {"kwd": {"match_pattern": "regex", "match": "^(.*_(kwd|id)|uid)$", "mapping": {"type": "keyword", "similarity": "boolean"}}},
                {"dt": {"match_pattern": "regex", "match": "^.*(_time|_at)$", "mapping": {"type": "date", "format": "yyyy-MM-dd HH:mm:ss||yyyy-MM-dd||yyyy-MM-dd_HH:mm:ss"}}},
                {"dense_vector_1536": {"match": "*_1536_vec", "mapping": {"type": "dense_vector", "similarity": "cosine", "dims": 1536}}}
            ],
            "properties": {
                "file_name": {"type": "keyword"},
                "file_path": {"type": "keyword"},
                "file_type": {"type": "keyword"},
                "level_int": {"type": "integer"},
                "parent_node_id": {"type": "keyword"}
            }
        }
    }
    
    if not es_client.indices.exists(index=index_name):
        es_client.indices.create(index=index_name, body=mapping)
        print(f"✅ 索引 {index_name} 已创建（自定义 Mapping）")
    else:
        print(f"ℹ️ 索引 {index_name} 已存在")


# ------------------------ 设置 NLTK 数据路径到本地目录 ------------------------
nltk_dir = os.path.join(os.path.dirname(__file__), "nltk_data")
if os.path.exists(nltk_dir):
    nltk.data.path.append(nltk_dir)

# ------------------------ magic-pdf 配置 ------------------------
os.environ["MINERU_TOOLS_CONFIG_JSON"] = os.path.join(
    os.path.dirname(__file__), "magic-pdf.json"
)
# 使用内置模型，避免自动下载模型文件
model_config.__use_inside_model__ = True


# ==================== 自定义字段处理工具函数 ====================
def generate_chunk_id(content: str, file_name: str) -> str:
    """生成chunk级别的唯一标识"""
    content_hash = hashlib.md5((content + file_name).encode('utf-8')).hexdigest()
    return content_hash


def generate_doc_id(file_name: str) -> str:
    """生成文档级别的唯一标识"""
    file_hash = hashlib.md5(file_name.encode('utf-8')).hexdigest()
    return file_hash


def tokenize_text(text: str, mode: str = "normal") -> List[str]:
    """
    中文分词
    mode: "normal" 标准分词, "fine" 细粒度分词
    """
    if mode == "fine":
        jieba.enable_paddle()
        tokens = list(jieba.cut(text, use_paddle=True))
    else:
        tokens = list(jieba.cut(text))
    
    # 过滤空白字符
    tokens = [t.strip() for t in tokens if t.strip()]
    return tokens


def process_node_fields(node, embed_model):
    """处理节点的自定义字段"""
    from llama_index.core.schema import NodeRelationship
    
    file_name = node.metadata.get("file_name", "")
    content = node.text or ""
    
    # 1. 文档标识字段
    chunk_id = generate_chunk_id(content, file_name)
    doc_id = generate_doc_id(file_name)
    
    # 2. 标题相关字段
    title_kwd = file_name
    
    # 去除文件扩展名
    name_without_ext = os.path.splitext(file_name)[0] if file_name else ""
    title_tks = tokenize_text(name_without_ext, mode="normal")
    title_sm_tks = tokenize_text(name_without_ext, mode="fine")
    
    # 3. 内容分词字段
    content_kwd = content
    content_ltks = tokenize_text(content, mode="normal")
    content_sm_ltks = tokenize_text(content, mode="fine")
    
    # 4. 向量字段
    content_1536_vec = embed_model._get_text_embedding(content)
    
    # 5. 时间戳字段
    from datetime import datetime
    create_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # 6. 层级关系字段（用于 AutoMergingRetriever）
    # 判断节点层级：有 CHILD 关系的是父节点(0)，否则是子节点(1)
    is_parent = NodeRelationship.CHILD in node.relationships
    level_int = 0 if is_parent else 1
    
    # 获取父节点ID（子节点才有父节点）
    parent_node_id = ""
    if NodeRelationship.PARENT in node.relationships:
        parent_ref = node.relationships.get(NodeRelationship.PARENT)
        if parent_ref and hasattr(parent_ref, 'node_id'):
            parent_node_id = parent_ref.node_id
    
    # 更新节点元数据
    node.metadata.update({
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "title_kwd": title_kwd,
        "title_tks": " ".join(title_tks),
        "title_sm_tks": " ".join(title_sm_tks),
        "content_kwd": content_kwd,
        "content_ltks": " ".join(content_ltks),
        "content_sm_ltks": " ".join(content_sm_ltks),
        "content_1536_vec": content_1536_vec,
        "create_time": create_time,
        "level_int": level_int,
        "parent_node_id": parent_node_id,
    })
    
    return node


class ParagraphNodeParser(NodeParser):
    """
    自定义段落分割器：只按双换行符分割，不合并。

    分割规则（满足任一条件即分割）：
    1. \n\n 前是段落结束标点（。！？.?!）
    2. \n\n 前是实体内容（字母、数字、中文等）
    3. \n\n 前是空行或文本开头
    """

    # 段落结束标点：中英文句号、感叹号、问号
    END_PUNCTUATION: ClassVar = {'。', '！', '？', '.', '!', '?'}
    # Unicode范围常量
    CHINESE_START: ClassVar = '\u4e00'
    CHINESE_END: ClassVar = '\u9fff'

    def __init__(self, separator: str = "\n\n"):
        """
        初始化段落分割器

        Args:
            separator: 段落分隔符，默认为双换行符
        """
        super().__init__()
        self._separator = separator

    @classmethod
    def class_name(cls) -> str:
        return "ParagraphNodeParser"

    def get_nodes_from_documents(self, documents, **kwargs):
        """
        从文档列表中提取段落节点

        Args:
            documents: Document对象列表
            **kwargs: 额外参数（保留接口兼容性）

        Returns:
            TextNode列表，每个节点对应一个段落
        """
        nodes = []
        for doc in documents:
            # 按段落分割文本
            paragraphs = self._split_by_paragraph(doc.text)

            # 为每个段落创建节点
            for paragraph in paragraphs:
                cleaned_paragraph = paragraph.strip()
                if cleaned_paragraph:  # 跳过空段落
                    node = TextNode(
                        text=cleaned_paragraph,
                        metadata=doc.metadata.copy()
                    )
                    nodes.append(node)

        return nodes

    def _split_by_paragraph(self, text: str) -> list:
        """
        按段落分割文本（核心算法）

        遍历文本，寻找双换行符\n\n，根据前面的字符决定是否分割：

        Args:
            text: 待分割的文本

        Returns:
            段落列表
        """
        paragraphs = []
        text_length = len(text)
        start_pos = 0
        i = 0

        while i < text_length - 1:
            # 查找双换行符
            if text[i] == '\n' and text[i + 1] == '\n':
                # 获取\n\n前面的有效字符（跳过空格，保留换行）
                prev_char = self._get_previous_char(text, i)

                # 获取\n\n后面的文本（用于检查是否是<html><body>）
                next_text = text[i + 2:].strip() if i + 2 < text_length else ''

                # 获取\n\n前面的文本（用于检查是否是</html>或</body>）
                prev_text = text[start_pos:i].strip()

                # 判断是否应该分割
                if self._should_split(prev_char, next_text, prev_text):
                    # 提取当前段落
                    paragraph = text[start_pos:i]
                    paragraphs.append(paragraph)

                    # 更新起始位置，跳过双换行符
                    start_pos = i + 2
                    i += 2
                    continue

            i += 1
        # 添加最后一个段落（如果存在）
        if start_pos < text_length:
            paragraphs.append(text[start_pos:])
        return paragraphs

    def _get_previous_char(self, text: str, current_pos: int) -> str:
        """
        获取当前位置前面的有效字符（跳过空格，但保留换行）

        Args:
            text: 文本内容
            current_pos: 当前位置

        Returns:
            有效字符，如果没有则返回空字符串
        """
        prev_pos = current_pos - 1
        # 跳过空格，但保留换行符
        while prev_pos >= 0 and text[prev_pos].isspace() and text[prev_pos] != '\n':
            prev_pos -= 1
        # 返回找到的字符，如果越界则返回空字符串
        return text[prev_pos] if prev_pos >= 0 else ''

    def _should_split(self, prev_char: str, next_text: str = "", prev_text: str = "") -> bool:
        """
        判断是否应该在当前位置分割

        分割条件（满足任一即可）：
        1. prev_char 是段落结束标点
        2. prev_char 是实体内容（字母、数字、中文等）
        3. prev_char 是空字符串（文本开头）
        4. prev_char 是换行符（前面是空行）

        不分割条件：
        - next_text 以 <html><body> 开头（HTML表格内容，不应分割）

        Args:
            prev_char: \n\n前面的有效字符
            next_text: \n\n后面的文本（用于检查HTML标签）
            prev_text: \n\n前面的文本（用于检查HTML结束标签）

        Returns:
            True表示应该分割，False表示不应该分割
        """

        # 特殊规则：如果后面是<html><body>，不分割（保持表格完整）
        if next_text.startswith('<html><body>'):
            return False

        # 条件1：文本开头
        if not prev_char:
            return True
        # 条件2：前面是空行
        if prev_char == '\n':
            return True
        # 条件3：段落结束标点
        if prev_char in self.END_PUNCTUATION:
            return True
        # 条件4：实体内容（字母、数字、中文、日文等）
        if self._is_entity_char(prev_char):
            return True

        # 默认不分割
        return False

    def _is_entity_char(self, char: str) -> bool:
        """
        判断字符是否为实体内容（字母、数字、中文、日文等）

        Args:
            char: 单个字符

        Returns:
            True表示是实体内容，False表示不是
        """
        # 字母或数字
        if char.isalnum():
            return True
        # 中文
        if self.CHINESE_START <= char <= self.CHINESE_END:
            return True
        return False

    def _parse_nodes(self, nodes, **kwargs):
        """
        解析节点（保留接口兼容性）

        Args:
            nodes: 节点列表
            **kwargs: 额外参数

        Returns:
            节点列表（原样返回）
        """
        return list(nodes)


def create_indices(documents: List[Document]):
    """
    创建文档摘要索引和节点向量索引。
    
    参数：
        documents: Document 对象列表，代表要索引的文档
        
    返回：
        (summary_index, vector_index, node_parser): 三个对象，用于后续查询
    """
    # ------------------------ 1. 创建结构感知的节点解析器 ------------------------
    # 使用 HierarchicalNodeParser 实现两级分块：
    # 第一级（primary）：使用 MarkdownNodeParser 按标题切分，保持表格完整
    # 第二级（secondary）：使用自定义的 ParagraphNodeParser 切分段落
    # -------------------------------------------------------------------------

    hier_parser = HierarchicalNodeParser(
        chunk_sizes=[1, 1],
        node_parser_ids=["primary", "secondary"],
        node_parser_map={
            "primary": MarkdownNodeParser(),
            "secondary": ParagraphNodeParser(),
        },
    )
    # 执行层级分块
    nodes = hier_parser.get_nodes_from_documents(documents)

    # ------------------------ 统计节点数量 ------------------------
    parent_nodes = []
    child_nodes = []
    for doc in nodes:
        # 判断 relationships 中是否有 CHILD 关系
        is_parent = NodeRelationship.CHILD in doc.relationships
        if is_parent:
            parent_nodes.append(doc)
        else:
            child_nodes.append(doc)
    # 打印父节点
    print(f"📊 节点总数：{len(nodes)}")
    print(f"👨‍👩‍👧‍👦 父节点数量：{len(parent_nodes)}")
    print(f"👶 子节点数量：{len(child_nodes)}")
    for i, doc in enumerate(parent_nodes):
        file_name = doc.metadata.get("file_name", f"doc_{i}")
        print(f"\n--- 文档 {i + 1}: {file_name} ---")
        print(doc.text if doc.text else "(空)")
    # 打印子节点
    for i, doc in enumerate(child_nodes):
        file_name = doc.metadata.get("file_name", f"doc_{i}")
        print(f"\n--- 文档 {i + 1}: {file_name} ---")
        print(doc.text if doc.text else "(空)")

    # ------------------------ 添加自定义字段 ------------------------
    print("-" * 80)
    print("【处理自定义字段】")
    embed_model = VisionEmbedding()
    
    processed_nodes = []
    for i, node in enumerate(nodes):
        print(f"  处理节点 {i + 1}/{len(nodes)}...")
        processed_node = process_node_fields(node, embed_model)
        processed_nodes.append(processed_node)
    print("✅ 自定义字段处理完成！")

    # 更新 nodes 为处理后的节点
    nodes = processed_nodes

    es_client = Elasticsearch([ES_HOST], request_timeout=ES_TIMEOUT)

    # ------------------------ 预创建索引（使用自定义 Mapping）------------------------
    print("-" * 80)
    print("【预创建索引】应用自定义 Mapping")
    create_custom_index_mapping(es_client, ES_SUMMARY_INDEX)
    create_custom_index_mapping(es_client, ES_NODE_INDEX)

    # ------------------------ 2. 创建文档摘要索引 ------------------------
    summary_store = ElasticsearchStore(
        es_client=es_client,
        index_name=ES_SUMMARY_INDEX,
        embedding_field=VECTOR_FIELD_NAME,
        text_field=TEXT_FIELD_NAME,
    )
    summary_storage = StorageContext.from_defaults(vector_store=summary_store)
    summary_index = DocumentSummaryIndex.from_documents(
        documents,
        storage_context=summary_storage,
        store_original=False,  # 不存储原始文档节点，避免重复
    )
    print("✅ 文档摘要索引创建完成！")

    # ------------------------ 3. 创建节点向量索引 ------------------------
    node_store = ElasticsearchStore(
        es_client=es_client,
        index_name=ES_NODE_INDEX,
        embedding_field=VECTOR_FIELD_NAME,
        text_field=TEXT_FIELD_NAME,
    )
    node_storage = StorageContext.from_defaults(vector_store=node_store)
    vector_index = VectorStoreIndex(
        nodes,
        storage_context=node_storage,
    )
    print("✅ 节点向量索引创建完成！")

    # ------------------------ 5. 完成总结 ------------------------
    print("索引全部创建完成")
    print(f"📊 文档数量：{len(documents)}")
    print(f"📊 节点数量：{len(nodes)}")


def insert_documents_to_es(documents: List[Document], index_name: str):
    """将文档和向量插入到Elasticsearch"""
    embed_model = VisionEmbedding()
    es_client = Elasticsearch([os.getenv("ES_HOST", "http://localhost:9201")], request_timeout=3000)
    operations = []

    for doc in documents:
        # 生成向量
        embedding = embed_model._get_text_embedding(doc.text)
        # 构建ES文档（仅保留文本和向量两个字段）
        es_doc = {
            "text": doc.text,
            "embedding": embedding
        }
        # 添加到批量操作（使用ES默认自动生成ID）
        operations.append({"index": {"_index": index_name}})
        operations.append(es_doc)

        # 批量插入
    if operations:
        es_client.bulk(index=index_name, operations=operations, refresh=True)
        print(f"✅ 已插入 {len(documents)} 个文档到 ES 索引 {index_name}")


def main():
    reader = MinerUDirectoryReader(str(DATA_DIR), required_exts=[".pdf"])
    documents = reader.load_data()

    print(f"✅ 读取文档目录：{DATA_DIR}，成功加载 {len(documents)} 个文档")
    print(f"📝 文档文本预览")
    for i, doc in enumerate(documents):
        file_name = doc.metadata.get("file_name")
        print(f"\n--- 文档 {i + 1}: {file_name} ---")
        print(doc.text if doc.text else "(空)")

    create_indices(documents)


if __name__ == "__main__":
    main()
