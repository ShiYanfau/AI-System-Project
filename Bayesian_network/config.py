import yaml

import numpy as np
class Config: #计算两个cpt，以及mixed和pair的cpt
    def __init__(self,country):
        self.country = country
        self.calculate_type()
        self.calculate_cpt()


        self.cpt_g2p = np.array([   # 4x6
            [1,1,0,0,0,0],
            [0,0,1,1,0,0],
            [0,0,0,0,1,0],
            [0,0,0,0,0,1],
        ])

        self.cpt_blood = np.array([
            [1,0,0,0],
            [0,1,0,0],
            [0,0,1,0],
            [0,0,0,1]
        ])

        self.cpt_mixed = np.array([
            [1,0,0,1,0,0,0,0,0,0,0,0,1,0,0,0],
            [0,0,0,0,0,1,0,1,0,0,0,0,0,1,0,0],
            [0,1,1,0,1,0,1,0,1,1,1,1,0,0,1,0],
            [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
        ])

        self.cpt_pair = np.array([
            [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0,
             0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            # B  行
            [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 0,
             0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            # AB 行
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
             1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            # O  行
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1,
             0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1]
        ])

    def calculate_type(self):
        with open('config_yaml.yaml', 'r') as file:
            self.config_yaml = yaml.safe_load(file)

        self.abo = np.array(self.config_yaml[self.country]['type'])

        self.matrix = np.outer(self.abo, self.abo)

        self.type = self.matrix2type(self.matrix) # 父亲的节点概率，现在是4改6

        self.swap = np.array(self.config_yaml['swap'])



    def calculate_cpt(self): #A,B,AB,O

        #在父为A的情况下传递abo的概率

        abo_AA = np.array(
            [1,
             0,
             0]
        )
        abo_AA = self.sum_to1(abo_AA)

        abo_AO = np.array(
            [0.5 * self.matrix[0][2] + 0.5 * self.matrix[2][0],
             0,
             0.5 * self.matrix[0][2] + 0.5 * self.matrix[2][0]]
        )
        abo_AO = self.sum_to1(abo_AO)

        abo_BB = np.array(
            [0,
             1,
             0]
        )
        abo_BB = self.sum_to1(abo_BB)

        abo_BO = np.array(
            [0,
             0.5 * self.matrix[1][2] + 0.5 * self.matrix[2][1],
             0.5 * self.matrix[1][2] + 0.5 * self.matrix[2][1]]
        )
        abo_BO = self.sum_to1(abo_BO)

        abo_AB = np.array(
            [0.5*self.matrix[1][0]+0.5*self.matrix[0][1],
             0.5*self.matrix[1][0]+0.5*self.matrix[0][1],
             0]
        )
        abo_AB = self.sum_to1(abo_AB)


        abo_OO = np.array(
            [0,
             0,
             self.matrix[2][2]]
        )
        abo_OO = self.sum_to1(abo_OO)

        abo_all = [abo_AA,abo_AO,abo_BB,abo_BO,abo_AB,abo_OO]

        cpt_of_1 = np.empty((6, 0))
        cpt_of_2 = np.empty((6,0))


        for i in range(len(abo_all)): # 6x36
            for j in range(len(abo_all)):
                cpt = self.matrix2type(np.outer(abo_all[i],abo_all[j]))
                cpt = cpt.reshape(6,1)
                cpt_of_2 = np.hstack((cpt_of_2, cpt))


        self.cpt_of_2 = cpt_of_2


        for i in range(len(abo_all)): # 6x6

            cpt = self.matrix2type(np.outer(abo_all[i],self.abo))
            cpt = cpt.reshape(6,1)
            cpt_of_1 = np.hstack((cpt_of_1, cpt))

        self.cpt_of_1 = cpt_of_1



    def matrix2type(self,matrix):

        AA = np.array([
            [1, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
        ])
        AO = np.array([
            [0, 0, 1],
            [0, 0, 0],
            [1, 0, 0]
        ])
        BB = np.array([
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0]
        ])
        BO = np.array([
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0]
        ])
        AB = np.array([
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, 0]
        ])
        O = np.array([
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 1]
        ])

        type = np.array([np.sum(matrix*AA),np.sum(matrix*AO), np.sum(matrix*BB),np.sum(matrix*BO) ,np.sum(matrix*AB),np.sum(matrix*O)])
        type = self.sum_to1(type)


        return type

    def sum_to1(self,arr):

        return arr/sum(arr)

    def print_all(self,bool=True):

        if bool==True:
            print('cpt of one parent',self.cpt_of_1)
            print('cpt of two parents',self.cpt_of_2)








# ceshi = Config('North Wumponia')
# print(1)
















