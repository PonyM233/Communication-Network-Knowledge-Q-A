# -- coding:utf-8 --
import ast
import csv
import json

import pandas as pd
import requests
import chunk_s
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
import re
from fuzzywuzzy import fuzz
from sentence_transformers import CrossEncoder


def check_keywords(input_str):
    # 定义需要匹配的关键词组合
    keywords_1 = ["哪些类型", "哪些方式", "哪些功能", "哪些参数", "哪些因素", "哪些内容", "主要作用"]
    keywords_1_groups = [
        ("哪种", "方式"),
        ("哪种", "类型")
    ]

    keywords_2 = ["下列描述错误", "以下说法正确"]
    keywords_2_groups = [
        ("哪些选项", "错误"),
        ("哪些选项", "正确"),
        ("以下哪些", "正确"),
        ("以下哪些", "错误"),
        ("下列哪些", "正确"),
        ("下列哪些", "错误")
    ]

    # keywords_o_groups = [ # 有些题虽然选项包含‘以上，都不对’，但是不用检索选项
    #     ("以上", "不正确"),
    # ]

    if any(keyword in input_str for keyword in keywords_1):
        return 1
    # 检查每个条件是否同时满足
    for keywords_1_group in keywords_1_groups:
        if all(word in input_str for word in keywords_1_group):
            return 1

    if any(keyword in input_str for keyword in keywords_2):
        return 2

    # 检查每个条件是否同时满足
    for keywords_2_group in keywords_2_groups:
        if all(word in input_str for word in keywords_2_group):
            return 2

    # for option in ast.literal_eval(options):
    #     for keywords_o_group in keywords_o_groups:
    #         if all(word in option for word in keywords_o_group):
    #             return 3

    return None


def check_keywords_o(options):
    # 定义需要匹配的关键词组合
    keywords_o_groups = [ # 有些题虽然选项包含‘以上，都不对’，但是不用检索选项
        ("以上", "不正确"),
    ]

    for option in ast.literal_eval(options):
        for keywords_o_group in keywords_o_groups:
            if all(word in option for word in keywords_o_group):
                return 3

    return None



def chat2(prompt):
    url = "http://localhost:11434/api/generate"
    data = {
        "model": "qwen2.5",
        "prompt": prompt,
        # "temperature": 0.01,
        "stream": False
    }

    # 发送 POST 请求
    response = requests.post(url, json=data)
    return response.json().get('response', '')



def keyword_extraction(query):
    prompt = "从下列问题中提取主关键词和次关键词以用于检索相关资料,请直接输出关键词，主关键词排在第一位，输出格式为['',''...]。" + query
    keyword = chat(prompt)
    return keyword


def phrase_extraction(query):
    prompt = "我需要从文档里检索相关知识用以回答下述问题，请直接输出用以模糊检索的短语，输出格式为['',''...]" + query
    phrase = chat(prompt)
    return phrase


def simplify_query(query):
    prompt = "请帮我简化这句话用于搜索引擎查询：" + query + "，我希望保持原句结构，只提取关键部分，请直接输出简化后的句子。"
    simplified_query = chat(prompt)
    return simplified_query


def ph_ex_query(query):
    prompt = "请提取出下列语句的核心关键短语：" + query + ",要求短语是上述语句中连续的字，请以直接输出核心关键短语，短语之间用‘、’隔开"
    ph_ex_query = chat2(prompt)  # chat2的温度值较低
    return ph_ex_query


def dense_retrieval(query, k):
    docs = chunk_s.document_list
    model_name = "result_reproduction/AI-ModelScope/bge-large-zh"
    model_kwargs = {"device": "cuda"}
    encode_kwargs = {"normalize_embeddings": True}
    embeddings = HuggingFaceBgeEmbeddings(
        model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs )
    new_db = FAISS.load_local("faiss_index_bge_l_chunk_s", embeddings, allow_dangerous_deserialization=True)
    docs = new_db.similarity_search(query, k=k)
    return docs


def sparse_retrieval(ph_or_op,threshold, k):
    file_path = 'result_reproduction/知识库.txt'
    with open(file_path, 'r', encoding='utf-8') as file:
        text = file.read()

        # 使用正则表达式将文本拆分成句子
    sentences = re.split(r'(?<=[。！？])', text)

    # 搜索关键词或短语
    results = []
    for i, sentence in enumerate(sentences):
            # 使用模糊匹配
        if fuzz.partial_ratio(ph_or_op, sentence) >= threshold:
                # 获取当前句子及其前后句子
            context = sentences[max(0, i - 1):min(len(sentences), i + 2)]
            results.append(''.join(context))
    new_results = results[:k]
    return new_results




def rerank_documents(query, documents, top_n: int = 4, device: str = "cuda",
                    batch_size: int = 32,
                    num_workers: int = 0):

    reranker_model_path = 'result_reproduction/Xorbits/bge-reranker-large'
    model = CrossEncoder(model_name=reranker_model_path, max_length=512, device=device)
    if not documents:
        return []

    _docs = [d.page_content for d in documents]

    sentence_pairs = [[query, _doc] for _doc in _docs]

    results = model.predict(sentences=sentence_pairs, batch_size=batch_size,
                            num_workers=num_workers, convert_to_tensor=True)

    top_k = min(top_n, len(results))
    values, indices = results.topk(top_k)

    final_results = []
    for value, index in zip(values, indices):
        doc = documents[index]
        final_results.append(doc)
    return final_results


def write_to_excel(data, filename='output_qwen25-1--200-21-2021.xlsx'):
    df = pd.DataFrame(data)
    df.to_excel(filename, index=False)


def ans_generate():
    results = []
    with open('test_1000.csv', mode='r', encoding='utf-8') as file:
        csv_reader = csv.DictReader(file)
        for row in csv_reader:
            if 1 <= int(row['index']) <= 200:  # if int(row['index']) == 1: if 1 <= int(row['index']) <= 10
                question = row['Question'].replace('？', '')
                options = row['Options']

                q_and_o = question + options
                type = 1
                if check_keywords(question) is not None:
                    type = check_keywords(question)
                if check_keywords_o(options) is not None:
                    type = check_keywords_o(options)

                if int(type) == 1:
                    texts_dense_lots = dense_retrieval(question, 8)
                    texts_dense_fews = rerank_documents(question, texts_dense_lots)
                    texts_dense = ''.join(item.page_content for item in texts_dense_fews)

                    # simplified_query = simplify_query(question)
                    # texts_sparse0 = sparse_retrieval(simplified_query)
                    texts_sparse1 = sparse_retrieval(question, 50, 4) #模糊检索时同时使用原问题以及简化问题以及抽取的短语进行检索

                    # texts_dense = ', '.join(texts_dense0) # 使用 join() 将列表转换为字符串
                    # texts_sparse0_str = ', '.join(texts_sparse0)
                    texts_sparse1_str = ', '.join(texts_sparse1)

                    texts_sparse = texts_sparse1_str

                    # prompt = "参考下述相关知识回答题目:" + q_and_o + ",请直接输出答案选项。相关知识如下：" + texts_dense + texts_sparse
                    prompt = "参考下述相关知识回答题目:" + q_and_o + ",要求直接输出答案的正确选项对应的英文字母，如果有多个选项请用逗号隔开。相关知识如下：" + texts_dense + texts_sparse
                    answer_str = chat2(prompt)
                    if "," in answer_str:
                        answer = answer_str.split(',')
                    else:
                        answer = [answer_str]

                if int(type) == 2:
                    # phrase = phrase_extraction(question)
                    # texts_sparse0 = sparse_retrieval(question,50,4)
                    # texts_sparse_q = ''.join(texts_sparse0)  # 使用 join() 将列表转换为字符串

                    options_list = ast.literal_eval(options)
                    result_list = []
                    amswer_list_r = []
                    amswer_list_e = []
                    for option in options_list:
                        cleaned_option = re.split(r'[.:] ', option, 1)[1]
                        texts_dense_lots = dense_retrieval(cleaned_option, 8)
                        texts_dense_fews = rerank_documents(cleaned_option, texts_dense_lots, 2)
                        texts_dense = ''.join(item.page_content for item in texts_dense_fews)
                        texts_sparse1 = sparse_retrieval(cleaned_option, 50, 2)
                        texts_sparse = ''.join(texts_sparse1)
                        result = texts_dense + texts_sparse
                        # prompt = "参考下述相关知识判断句子说法与提供的知识是否相符合:" + "‘句子’：'" + cleaned_option + "',要求句子与提供的相关知识相符合输出1、不符合输出0，请只输出0或1不要有多余文字。相关知识如下：" + result
                        prompt = "参考下述相关知识判断句子说法是否正确:" + "‘句子’：'" + cleaned_option + "',要求句子正确输出1、错误输出0，请只输出0或1不要有多余文字。相关知识如下：" + result
                        answer = chat2(prompt)

                        if answer =='1':
                            amswer_list_r.append(re.split(r'[.:] ', option, 1)[0])
                        if answer =='0':
                            amswer_list_e.append(re.split(r'[.:] ', option, 1)[0])

                        # result = sparse_retrieval(cleaned_option)
                        # 将结果存储到结果列表中
                        # result_list.append(result)
                    if "正确" in question:
                        answer = amswer_list_r
                    if "错误" in question:
                        answer = amswer_list_e
                    # answer = ''.join(amswer_list)
                    # tests_o = ''.join(result_list)

                    # prompt = "参考下述相关知识回答题目:" + q_and_o + ",要求只返回选择题答案，无其他文字。相关知识如下：" + texts_sparse_q + tests_o
                    # answer = chat(prompt)

                if int(type) == 3:
                    options_list = ast.literal_eval(options)
                    options_list = ', '.join(options_list)

                    amswer_list_r = []
                    amswer_list_e = []

                    texts_dense_lots = dense_retrieval(options_list, 8)
                    texts_dense_fews = rerank_documents(options_list, texts_dense_lots, 2)
                    texts_dense = ''.join(item.page_content for item in texts_dense_fews)
                    texts_sparse1 = sparse_retrieval(options_list, 50, 2)
                    texts_sparse = ''.join(texts_sparse1)
                    result = texts_dense + texts_sparse
                    prompt = "根据提供的知识输出下述A/B/C/D/E五个选项中与提供的知识相符合的多个选项" + options_list + ",相关知识如下：" + result
                    answer00 = chat2(prompt)
                    prompt2 = answer00 + "阅读上述这段话，直接输出这段话所说的最终正确答案的选项英文字母，请只输出英文字母不要有其他多余内容，多个英文字母之间用逗号隔开"
                    answer = chat2(prompt2)
                    if "," in answer:
                        answer_r = answer.split(',')
                    else:
                        answer_r = [answer]

                    #
                    # for option in options_list:
                    #     if "以上" not in option:
                    #         cleaned_option = re.split(r'[.:] ', option, 1)[1]
                    #         texts_dense_lots = dense_retrieval(cleaned_option, 8)
                    #         texts_dense_fews = rerank_documents(cleaned_option, texts_dense_lots, 1) # 2
                    #         texts_dense = ''.join(item.page_content for item in texts_dense_fews)
                    #         texts_sparse1 = sparse_retrieval(cleaned_option, 50, 1) # 2
                    #         texts_sparse = ''.join(texts_sparse1)
                    #         result = texts_dense + texts_sparse
                    #         prompt = "参考下述参考知识判断句子说法是否与参考知识相符合:" + "‘句子’：'" + cleaned_option + "',要求句子说法与与参考知识相符合输出1、不符合输出0，请只输出0或1不要有多余文字。参考知识如下：" + result
                    #         answer = chat2(prompt)
                    #
                    #         if answer == '1':
                    #             amswer_list_r.append(re.split(r'[.:] ', option, 1)[0])
                    #         if answer == '0':
                    #             amswer_list_e.append(re.split(r'[.:] ', option, 1)[0])

                    if "正确" in question:
                        # answer = amswer_list_r
                        answer = answer_r
                        if answer == []:
                            answer = ['E']
                    elif "错误" in question:
                        answer = [letter for letter in ['A', 'B', 'C', 'D'] if letter not in answer_r]
                        answer.append('E')
                        # amswer_list_e.append('E')
                        # answer = amswer_list_e
                    else:
                        answer = answer_r
                        # answer = amswer_list_r
                        if answer == []:
                            answer = ['E']

                # new_row = row.copy()
                # new_row['Answer'] = answer
                # results.append(new_row)
                new_row = {
                    'index': row['index'],
                    'Answers': answer
                }
                results.append(new_row)
    with open('results1000.csv', mode='w', encoding='utf-8', newline='') as file:
        fieldnames = ['index', 'Answers']
        csv_writer = csv.DictWriter(file, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(results)


if __name__ == '__main__':
    print(ans_generate())

#jdhkjssa