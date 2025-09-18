一、大模型本地服务部署：
1.下载ollama,启动ollama
2.下载模型：ollama run qwen2.5:14b-instruct-q5_K_M
3.配置模型：
3.1.创建Modefile文件
3.2.写入下述并保存：
FROM glm4:9b-chat-q5_K_M
# set the temperature to 1 [higher is more creative, lower is more coherent]
PARAMETER temperature 0.01
3.3.从配置文件创建模型：ollama run create qwen2.5 -f Modelfile
3.4.启动qwen2.5模型:ollama run qwen2.5

二、知识问答：
   使用向量模型与重排模型下载.py下载bge向量模型与重排模型
1.检查main.py中四个路径是否正确
   test_1000.csv
   result_reproduction/AI-ModelScope/bge-large-zh
   faiss_index_bge_l_chunk_s
   result_reproduction/知识库.txt
   result_reproduction/Xorbits/bge-reranker-large
2.检查ollma模型调用api是否正确：
   url = "http://localhost:11434/api/generate"
3.检查环境，主要是main.py中调用的库，推荐按照env.txt中版本安装
4.运行main.py，结果将保存在results.csv
5.检查results1000.csv，手工调整部分list格式问题（或者执行csv_chuli.py代码自动处理）
