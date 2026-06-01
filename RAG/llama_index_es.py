import os
import subprocess
import sys
import tempfile
from typing import List

import magic_pdf.model as model_config
import nltk
import requests
from elasticsearch import Elasticsearch
from llama_index.core import (
    Document,
    Settings,
)
from llama_index.core.embeddings import BaseEmbedding
from llama_index.llms.openai_like import OpenAILike

# 设置 NLTK 数据路径到本地目录
nltk_dir = os.path.join(os.path.dirname(__file__), "nltk_data")
if os.path.exists(nltk_dir):
    nltk.data.path.append(nltk_dir)
    print(f"使用本地 NLTK 数据: {nltk_dir}")
else:
    print(f"本地 NLTK 数据目录不存在: {nltk_dir}")

# 指定 magic-pdf 配置文件路径，使其与项目在一起
os.environ["MINERU_TOOLS_CONFIG_JSON"] = os.path.join(
    os.path.dirname(__file__), "magic-pdf.json"
)

model_config.__use_inside_model__ = True  # 使用内置模型，避免自动下载模型文件

API_KEY = "ark-52167677-c9de-4d8b-b82f-f6d90feecc9f-ca122"
API_BASE = "https://ark.cn-beijing.volces.com/api/v3"
EP_ID = "ep-m-20260501204038-jngpk"
ES_INDEX_NAME = "deepdoc_es_index"


class MinerUDirectoryReader:
    """
    使用 MinerU (magic-pdf) 解析多种文件格式：
    - PDF、扫描版 PDF → magic-pdf CLI（支持表格、公式、图片、标题层级提取）
    - DOC/DOCX、PPT/PPTX → magic-pdf CLI（内部转换为 PDF 后解析）
    - PNG/JPG     → magic-pdf CLI（内部转换为 PDF 后解析）
    - XLS/XLSX    → openpyxl 直接读取表格，转为 Markdown table
    - TXT         → 直接读取文本内容

    magic-pdf 全部配置已开启：
    - 表格识别：rapid_table
    - 布局检测：doclayout_yolo
    - 阅读顺序：layoutreader（本地模型）
    - OCR 文字：PaddleOCR（自动判断 TXT/OCR 模式）
    - 公式识别：已关闭（CPU 推理太慢，非主要需求）
    """

    MINERU_EXTENSIONS = {".pdf", ".doc", ".docx", ".ppt", ".pptx", ".png", ".jpg", ".jpeg"}

    def __init__(self, file_dir: str, required_exts: List[str] = None):
        self.file_dir = file_dir
        self.required_exts = required_exts or [".pdf", ".doc", ".docx", ".ppt", ".pptx",
                                               ".xls", ".xlsx", ".png", ".jpg", ".jpeg", ".txt"]

    def load_data(self) -> List[Document]:
        documents = []
        for filename in os.listdir(self.file_dir):
            file_path = os.path.join(self.file_dir, filename)
            ext = os.path.splitext(filename)[1].lower()

            if ext not in self.required_exts:
                continue

            if ext in self.MINERU_EXTENSIONS:
                print(f"🔄 使用 MinerU 解析: {filename}")
                docs = self._parse_with_mineru(file_path, ext)
            elif ext in {".xls", ".xlsx"}:
                print(f"🔄 解析 Excel: {filename}")
                docs = self._parse_excel(file_path, ext)
            elif ext == ".txt":
                print(f"🔄 读取文本: {filename}")
                docs = self._parse_txt(file_path)

            documents.extend(docs)

        return documents

    def _parse_with_mineru(self, file_path: str, ext: str) -> List[Document]:
        """
        通过 magic-pdf CLI 调用 MinerU 解析文件为结构化 Markdown。

        magic-pdf 原生支持 .pdf，对 .doc/.docx/.ppt/.pptx 会通过 LibreOffice
        转为 PDF，对 .png/.jpg 会通过 fitz 转为 PDF 后再解析。

        CLI 参数：
        -p:      输入文件路径
        -o:      输出目录（临时目录，解析完成后自动清理）
        -m auto: 自动判断解析模式（TXT / OCR，扫描版 PDF 自动走 OCR）
        """
        filename = os.path.basename(file_path)
        file_name_no_ext = os.path.splitext(filename)[0]

        with tempfile.TemporaryDirectory() as tmpdir:
            subprocess.run(
                [sys.executable, "-m", "magic_pdf.tools.cli",
                 "-p", file_path, "-o", tmpdir, "-m", "auto"],
                check=True,
            )
            # magic-pdf 使用 -m auto 时输出在: {tmpdir}/{name}/auto/{name}.md
            md_path = os.path.join(
                tmpdir, file_name_no_ext, "auto", f"{file_name_no_ext}.md"
            )
            if os.path.exists(md_path):
                with open(md_path, "r", encoding="utf-8") as f:
                    md_content = f.read()
            else:
                # 回退: 尝试不含 auto 子目录的结构
                md_path_fallback = os.path.join(
                    tmpdir, file_name_no_ext, f"{file_name_no_ext}.md"
                )
                if os.path.exists(md_path_fallback):
                    with open(md_path_fallback, "r", encoding="utf-8") as f:
                        md_content = f.read()
                else:
                    md_content = ""

        print(f"✅ MinerU 解析完成，Markdown 长度：{len(md_content)} 字符")

        metadata = {
            "file_path": file_path,
            "file_name": filename,
            "file_type": ext,
            "parser": "mineru",
        }
        doc = Document(text=md_content, metadata=metadata)

        print(f"✅ 解析完成，生成文档数：1\n")
        return [doc]

    def _parse_excel(self, file_path: str, ext: str) -> List[Document]:
        """
        读取 Excel 文件（.xls / .xlsx），将每个 Sheet 的表格转为 Markdown table。

        处理逻辑：
        1. 用 pandas 读取每个 Sheet
        2. 每个 Sheet 的表格转为 Markdown table 格式
        3. 合并所有 Sheet 内容为单一 Document
        """
        import pandas as pd

        filename = os.path.basename(file_path)

        try:
            engine = "openpyxl" if ext == ".xlsx" else "xlrd"
            xls = pd.ExcelFile(file_path, engine=engine)
        except Exception:
            md_parts = [f"# {filename}\n\n（无法解析此 Excel 文件）"]
            return [Document(
                text="\n".join(md_parts),
                metadata={"file_path": file_path, "file_name": filename,
                          "file_type": ext, "parser": "excel"}
            )]

        md_parts = [f"# {filename}\n"]

        for sheet_name in xls.sheet_names:
            df = pd.read_excel(file_path, sheet_name=sheet_name, engine=engine)
            df = df.dropna(how="all").dropna(axis=1, how="all")

            if df.empty:
                continue

            md_parts.append(f"\n## Sheet: {sheet_name}\n")
            # 转为 Markdown table
            df = df.fillna("")
            md_table = df.to_markdown(index=False)
            md_parts.append(md_table)

        md_content = "\n".join(md_parts)
        print(f"✅ Excel 解析完成，共 {len(xls.sheet_names)} 个 Sheet")

        return [Document(
            text=md_content,
            metadata={"file_path": file_path, "file_name": filename,
                      "file_type": ext, "parser": "excel"},
        )]

    def _parse_txt(self, file_path: str) -> List[Document]:
        """直接读取 TXT 文件内容"""
        filename = os.path.basename(file_path)
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        print(f"✅ TXT 读取完成，文本长度：{len(content)} 字符")

        return [Document(
            text=content,
            metadata={"file_path": file_path, "file_name": filename,
                      "file_type": ".txt", "parser": "txt"},
        )]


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


# ===================== LLM 配置 embedding 配置=====================
llm = OpenAILike(
    model="doubao-seed-2-0-mini-260215",
    api_base=API_BASE,
    api_key=API_KEY,
    temperature=0.7,
    is_chat_model=True,
)
embed_model = VisionEmbedding()
Settings.llm = llm
Settings.embed_model = embed_model

# ===================== 查看文档切分内容 =====================
deepdoc_reader = MinerUDirectoryReader(
    file_dir="data/llama_index_es",
    required_exts=[".pdf"],
)
documents = deepdoc_reader.load_data()
print(f"✅ 文档数量：{len(documents)}")
print(f"📝 文档文本预览")
for i, doc in enumerate(documents):
    file_name = doc.metadata.get("file_name", f"doc_{i}")
    print(f"\n--- 文档 {i + 1}: {file_name} ---")
    print("-" * 60)
    print(doc.text if doc.text else "(空)")
    print("-" * 60)

# ===================== 构建向量索引 =====================
print(f"✅ 构建向量索引")
deepdoc_reader = MinerUDirectoryReader(
    file_dir="data/llama_index_es",
    required_exts=[".pdf"],
)
documents = deepdoc_reader.load_data()
print(f"✅ 文档数量：{len(documents)}")
print(f"📝 文档文本预览")
for i, doc in enumerate(documents):
    file_name = doc.metadata.get("file_name", f"doc_{i}")
    print(f"\n--- 文档 {i + 1}: {file_name} ---")
    print("-" * 60)
    print(doc.text if doc.text else "(空)")
    print("-" * 60)

# 写入Elasticsearch
insert_documents_to_es(documents, ES_INDEX_NAME)


# ===================== 查询 =====================

def search(
        index_name: str,
        knn_field: str,
        knn_vector: list[float],
        query_fields: list[str],
        query_text: str,
        from_: int = 0,
        size: int = 10,
):
    # 允许ES返回的文档数上限，防止深分页
    maxDocs = 500
    if from_ + size > maxDocs:
        raise ValueError(
            f"from + size ({from_ + size}) exceeds max_result_window ({maxDocs})"
        )

    # 假设用户需要前 100 个文档，ES返回的文档数是多少？即应用层重排的候选集数量
    #   ES评分（向量相似度 + BM25）是“粗略”的，可能把真正相关的文档排到 100 名 之后，如果ES只取前 100 名，就会丢失那些潜在的相关文档，所以ES返回的文档数需更大些
    #   具体数值取决于ES的“召回率”：如果 ES 召回率很高（比如95%的相关文档都在Top 100 名），那么候选集可以小一些，否则就大一些
    knn_candidate_size = maxDocs * 3

    # ES 会对KNN 检索的 1500 个文档和文本检索匹配的所有文档的并集计算分数，然后取前 from_ + size
    # 1.KNN 分数计算：向量相似度得分 * 0.5(boost 值)
    # 2.文本检索分数计算：
    #   步骤 1：multi_match 计算出原始 BM25 分数
    #   步骤 2：boost_mode: "replace"表示完全忽略原始 BM25 分数，只使用脚本返回的分数，即Sigmoid归一化后的分数
    #   步骤 4：文本检索子句：Sigmoid归一化后的分数 × 0.5(boost 值)
    search_body = {
        "from": from_,
        "size": size,
        "query": {
            "bool": {
                "should": [
                    {
                        "knn": {
                            "field": knn_field,
                            "query_vector": list(knn_vector),
                            "k": knn_candidate_size,
                            "num_candidates": knn_candidate_size * 3,
                            "boost": 0.7,
                        }
                    },
                    {
                        "function_score": {
                            "query": {
                                "multi_match": {
                                    "fields": query_fields,
                                    "query": query_text,
                                    "type": "best_fields",
                                    "operator": "or",
                                }
                            },
                            "script_score": {
                                "script": {
                                    "source": "double bm25Score = _score; if (bm25Score <= 0) bm25Score = 0.0001; double maxScore = 100.0; return Math.log(1.0 + bm25Score) / Math.log(1.0 + maxScore);"
                                }
                            },
                            "boost_mode": "replace",
                            "boost": 0.3,
                        }
                    },
                ]
            }
        },
    }
    ES_HOST = os.getenv("ES_HOST", "http://localhost:9201")
    es_client = Elasticsearch(
        [ES_HOST],
        request_timeout=3000
    )
    res = es_client.search(
        index=index_name,
        body=search_body,
        timeout="3s",
    )
    return res

# query_engine = index.as_query_engine()
# print(query_engine.query("世运电路收盘价"))
# print(query_engine.query("世运电路营业收入增长率是多少"))
# print(query_engine.query("大模型的分类"))

# POST /hybrid-search-test/_search
# {
#   "from": 0,
#   "size": 1,
#   "query": {
#     "bool": {
#       "should": [
#         {
#           "knn": {
#             "field": "embedding",
#             "query_vector": [
#               0.9,
#               0.4,
#               0.1
#             ],
#             "k": 10,
#             "num_candidates": 100,
#             "boost": 0.7
#           }
#         },
#         {
#           "function_score": {
#             "query": {
#               "multi_match": {
#                 "fields": [
#                   "title",
#                   "content"
#                 ],
#                 "query": "Python 编程基础编程 Elasticsearch",
#                 "type": "best_fields",
#                 "operator": "or"
#               }
#             },
#             "script_score": {
#               "script": {
#                 "source": "double bm25Score = _score; if (bm25Score <= 0) bm25Score = 0.0001; double maxScore = 100.0; return Math.log(1.0 + bm25Score) / Math.log(1.0 + maxScore);"
#               }
#             },
#             "boost_mode": "replace",
#             "boost": 0.3
#           }
#         }
#       ]
#     }
#   },
#   "_source": [
#     "title",
#     "content",
#     "category"
#   ]
# }

# POST /hybrid-search-test/_search
# {
#   "from": 0,
#   "size": 2,
#   "knn": {
#     "field": "embedding",
#     "query_vector": [
#       0.9,
#       0.4,
#       0.1
#     ],
#     "k": 1,
#     "num_candidates": 100,
#     "boost": 0.7
#   },
#   "query": {
#     "function_score": {
#       "query": {
#         "multi_match": {
#           "fields": [
#             "title",
#             "content"
#           ],
#           "query": "Python 编程基础编程 Elasticsearch",
#           "type": "best_fields",
#           "operator": "or"
#         }
#       },
#       "script_score": {
#         "script": {
#           "source": "double bm25Score = _score; if (bm25Score <= 0) bm25Score = 0.0001; double maxScore = 100.0; return Math.log(1.0 + bm25Score) / Math.log(1.0 + maxScore);"
#         }
#       },
#       "boost_mode": "replace",
#       "boost": 0.3
#     }
#   },
#   "_source": [
#     "title",
#     "content",
#     "category"
#   ]
# }
