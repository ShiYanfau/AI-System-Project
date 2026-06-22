

from data_loader import load_data
import os
from config import Config

from BNN import BNN
import json

from pathlib import Path
import yaml



if __name__ == "__main__":

    # file_path = './example-problems/problem-e-04.json'  # 将此处替换为你的 JSON 文件路径
    # output_folder = './example-solutions_sy'
    # os.makedirs(output_folder, exist_ok=True)
    #
    #
    # # 读取 JSON 文件
    # with open(file_path, 'r', encoding='utf-8') as file:
    #     data = json.load(file)
    #
    # relations, relations_test, test_results,relations_g2p,test_to_persons,quries = load_data(data)
    #
    # region = data["country"]
    #
    # bnn = BNN(relations, relations_test, test_results,relations_g2p,test_to_persons,quries,region)
    #
    # json_solutions = bnn.get_solution()
    #
    # print(json_solutions)

    with open('config_yaml.yaml', 'r') as file:
        config_yaml = yaml.safe_load(file)

    input_folder = Path(config_yaml['input_folder'])  # 读取文件夹
    output_folder = Path('output_folder')  # 输出文件夹
    reference_folder = Path(config_yaml['reference_folder'])

    output_folder.mkdir(exist_ok=True)  # 若不存在则创建

    for input_path in input_folder.glob("*.json"):  # 遍历所有 JSON
        print(f"正在读取：{input_path.name}")
        with input_path.open("r", encoding="utf-8") as f:  # 读取每个 JSON
            data = json.load(f)

        # === 保持你原来的数据加载与模型推理逻辑 ===
        relations, relations_test, test_results, relations_g2p, test_to_persons, quries = load_data(data)

        region = data["country"]

        bnn = BNN(relations, relations_test, test_results, relations_g2p, test_to_persons, quries, region)
        json_solutions = bnn.get_solution()
        # ============================================

        # 生成输出文件名：problem-x-y.json ➜ solution-x-y.json
        output_name = input_path.name.replace("problem", "solution", 1)
        output_path = output_folder / output_name

        # 写入结果
        with output_path.open("w", encoding="utf-8") as out_f:
            json.dump(json_solutions, out_f, ensure_ascii=False, indent=2)

        print(f"✓ 已保存 {output_path}")






        





