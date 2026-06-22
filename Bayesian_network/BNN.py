from pgmpy.inference import VariableElimination

from collections import defaultdict

from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD

from config import Config
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
class BNN:
    def __init__(self,relations,relations_test,test_result,relations_g2p,test_to_persons,quries,region):
        self.relations = relations
        self.relations_test = relations_test
        self.test_result = test_result
        self.relations_g2p = relations_g2p
        self.test_to_persons = test_to_persons
        self.config = Config(region)
        self.quries = quries




        self.to_float64()
        self.find_father_or_child(self.relations)
        self.build_Network()
        #self.draw()
        self.inference()

    def find_father_or_child(self,relations):

        set_father = set()
        set_child = set()
        child_to_parents = defaultdict(set)

        child_of_1p = {}
        child_of_2p = {}

        for parent,child in relations:
            set_father.add(parent)
            set_child.add(child)
            child_to_parents[child].add(parent)

        set_father = set_father - set_child

        for child, parents in child_to_parents.items():
            if len(parents) == 1:
                child_of_1p[child] = list(parents)[0]
            if len(parents) == 2:
                child_of_2p[child] = list(sorted(parents))


        self.set_father = set_father
        self.set_child = set_child
        self.child_to_parents = child_to_parents
        self.child_of_1p = child_of_1p
        self.child_of_2p = child_of_2p


        print("父母节点集合:", set_father)
        print("孩子节点集合:", set_child)
        print('一个父母的孩子', child_of_1p)
        print('两个父母的孩子', child_of_2p)
        print(1)

    def build_Network(self):

        total_relations = self.relations + self.relations_g2p + self.relations_test

        model = BayesianNetwork(total_relations) # 合二为一

        for father in self.set_father: # 把真正的父亲的弄了
            cpd_father = TabularCPD(variable=father, variable_card=6,
                                    values=self.config.type.reshape(6,-1))  # 这里得改

            model.add_cpds(cpd_father)

        for child in self.child_of_1p:

            cpd_1p = TabularCPD(
                variable=child,
                variable_card=6,
                values= self.config.cpt_of_1,
                evidence=self.child_to_parents[child],
                evidence_card=[6]
            )
            model.add_cpds(cpd_1p)


        for child in self.child_of_2p:

            cpd_2p = TabularCPD(
                variable=child,
                variable_card=6,
                values=self.config.cpt_of_2,
                evidence=self.child_to_parents[child],
                evidence_card=[6, 6]
            )
            model.add_cpds(cpd_2p)

        for tuple in self.relations_g2p:

            cpd_g2p = TabularCPD(
                variable=tuple[1],
                variable_card=4,
                values=self.config.cpt_g2p,
                evidence=[tuple[0]],
                evidence_card=[6]
            )
            model.add_cpds(cpd_g2p)


        for tuple in self.test_to_persons:
            if len(tuple[0]) == 1: #blood test
                blood = tuple[1]
                cpd_mixed = TabularCPD(
                    variable=blood,
                    variable_card=4,
                    values=self.config.cpt_blood,
                    evidence=list(tuple[0]),
                    evidence_card=[4]
                )
                model.add_cpds(cpd_mixed)

            elif len(tuple[0]) == 2: # mixed

                mixed = tuple[1]
                cpd_mixed = TabularCPD(
                    variable=mixed,
                    variable_card=4,
                    values=self.config.cpt_mixed,
                    evidence=list(tuple[0]),
                    evidence_card=[4, 4]
                )
                model.add_cpds(cpd_mixed)


            elif len(tuple[0]) == 3: # pair
                pair = tuple[1]
                cpd_mixed = TabularCPD(
                    variable=pair,
                    variable_card=4,
                    values=self.config.cpt_pair,
                    evidence=list(tuple[0]),
                    evidence_card=[4,4,2]
                )
                model.add_cpds(cpd_mixed)

                swap = tuple[0][2]
                cpd_swap = TabularCPD(variable=swap, variable_card=2,
                                        values=self.config.swap.reshape(2,-1))

                model.add_cpds(cpd_swap)

        self.model = model

    def draw(self):
        # 创建有向图
        G = nx.DiGraph()
        
        # 添加所有节点
        for node in self.model.nodes():
            G.add_node(node)
            
        # 添加所有边
        for edge in self.model.edges():
            G.add_edge(edge[0], edge[1])
            
        # 设置图形大小
        plt.figure(figsize=(12, 8))
        
        # 使用spring布局
        pos = nx.spring_layout(G)
        
        # 绘制节点
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                             node_size=2000, alpha=0.6)
        
        # 绘制边
        nx.draw_networkx_edges(G, pos, edge_color='gray', 
                             arrows=True, arrowsize=20)
        
        # 添加标签
        nx.draw_networkx_labels(G, pos, font_size=10)
        
        # 设置标题
        plt.title("贝叶斯网络结构图")
        
        # 显示图形
        plt.axis('off')
        plt.show()

    def inference(self):

        inference = VariableElimination(self.model)
        solutions = {}
        for person in self.quries:
            solution = inference.query(variables=[person], evidence=self.test_result)
            solutions[person] = np.round(solution.values, 8).tolist()

        self.solutions = solutions

    def get_solution(self):

        so = []
        for person,type in self.solutions.items():
            json = {
                "type": "bloodtype",
                "person": person,
                "distribution": {
                    "O": type[5],
                    "A": type[0]+type[1],
                    "B": type[2]+type[3],
                    "AB": type[4]
                }
            }
            so.append(json)


        return so

    def to_float64(self):
        self.config.type = self.config.type.astype(np.float64)
        self.config.cpt_of_1 = self.config.cpt_of_1.astype(np.float64)
        self.config.cpt_of_2 = self.config.cpt_of_2.astype(np.float64)
        self.config.cpt_blood = self.config.cpt_blood.astype(np.float64)
        self.config.cpt_mixed = self.config.cpt_mixed.astype(np.float64)
        self.config.cpt_pair = self.config.cpt_pair.astype(np.float64)
        self.config.swap = self.config.swap.astype(np.float64)













