import csv
import re

# 假设txt文件名为data.txt
input_file = r'C:\Users\InnMa\PycharmProjects\移动知识问答\12-14\resultsqwen1-1000-1216.csv'
output_file = 'result1-1000.csv'

# 用于存储所有提取的字母列表及其对应的索引
all_letters_with_index = []

# 打开并读取txt文件
with open(input_file, 'r') as file:
    lines = file.readlines()

# 提取每一行的英文字母并记录其索引
for index, line in enumerate(lines, start=800):
    # 使用正则表达式匹配所有的字母
    letters = re.findall(r'[A-Z]', line)
    all_letters_with_index.append((index, letters))

# 将结果写入CSV文件
with open(output_file, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Index', 'Answers'])  # 写入表头
    for row in all_letters_with_index:
        writer.writerow(row)

print(f"提取的字母已保存到 {output_file}")
