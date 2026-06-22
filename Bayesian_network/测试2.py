from data_loader import load_data
import os
from config import Config

from BNN import BNN
import json


file_path = './example-problems/problem-b-00.json'  # 将此处替换为你的 JSON 文件路径

output_folder = './example-solutions_sy'
os.makedirs(output_folder, exist_ok=True)


    # 读取 JSON 文件
with open(file_path, 'r', encoding='utf-8') as file:
    data = json.load(file)

relations, relations_test, test_results,test_to_persons,quries = load_data(data)

region = data["country"]

bnn = BNN(relations, relations_test, test_results,test_to_persons,quries,region)

json_solutions = bnn.get_solution()

print(json_solutions)



