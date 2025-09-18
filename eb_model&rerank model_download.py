#向量模型下载
from modelscope import snapshot_download
model_dir = snapshot_download('AI-ModelScope/bge-large-zh', cache_dir="/root/result_reproduction")

#重排模型下载
model_dir = snapshot_download('Xorbits/bge-reranker-large', cache_dir="/root/result_reproduction")