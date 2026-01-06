# 配置文件

# 模型配置
LLM_MODEL = "qwen3:latest"
EMBEDDING_MODEL = "nomic-embed-text:v1.5"

# 文档处理配置
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# 相似度阈值
SIMILARITY_THRESHOLD = 0.7

# 评估配置
RAGAS_METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_recall",
    "context_precision"
]

# 图形配置
PLOT_STYLE = "seaborn-v0_8-darkgrid"
PLOT_COLORS = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]
PLOT_DPI = 300

# 输出配置
VERBOSE = False
DEFAULT_OUTPUT_FORMAT = "json"