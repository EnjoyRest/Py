import os
from pathlib import Path

# 项目根目录
BASE_DIR = Path(__file__).parent
# 文件目录
DATA_DIR = BASE_DIR / "data"

# LLM 配置
API_KEY = "ark-52167677-c9de-4d8b-b82f-f6d90feecc9f-ca122"
API_BASE = "https://ark.cn-beijing.volces.com/api/v3"
EP_ID = "ep-m-20260501204038-jngpk"

# Elasticsearch 配置
ES_HOST = os.getenv("ES_HOST", "http://localhost:9201")
ES_TIMEOUT = 3000
# 索引名称配置
ES_SUMMARY_INDEX = "doc_summaries"
ES_NODE_INDEX = "doc_nodes"

# 层级分块配置
CHUNK_SIZES = [5000, 256]

# 检索配置
SUMMARY_SIMILARITY_TOP_K = 5
NODE_SIMILARITY_TOP_K = 20
