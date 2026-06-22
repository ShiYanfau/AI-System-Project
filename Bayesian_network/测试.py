from pgmpy.models import BayesianModel
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
import networkx as nx
import matplotlib.pyplot as plt

edge_lists = [
    [('Sasha', 'Samantha'), ('Sam', 'Brian')],
    [('Sasha', 'Prisha'), ('Prisha', 'Omar')],
    [('Sasha', 'Sam')]
]

# 展平成一个大列表
edges = [edge for sublist in edge_lists for edge in sublist]

model = BayesianModel(edges)

# 直接可视化模型
plt.figure(figsize=(8, 6))
nx.draw(model, with_labels=True, node_color='lightblue', 
        node_size=1500, font_size=10, font_weight='bold',
        arrows=True)
plt.title('贝叶斯网络模型可视化')
plt.show()



from BNN import BNN

# 创建 BNN 实例并调用 find_father_or_child 函数
relations = [('Sasha', 'Samantha'), ('Sam', 'Brian'), ('Sasha', 'Prisha'), ('Prisha', 'Omar'), ('Sasha', 'Sam')]
relations_test = []  # 根据实际需求设置测试关系
test_result = []    # 根据实际需求设置测试结果

bnn = BNN(relations, relations_test, test_result)
bnn.find_father_or_child()




