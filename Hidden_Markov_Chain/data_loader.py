
import numpy as np
import pandas as pd
from transition_matrix import cal_transition_matrix
from observation_matrix import ObservationMatrix

from tools import debug_test,visualisation,state_175to35,num2position


class DataLoader:
    def __init__(self,dict,debug=False):
        self.dict = dict
        self.return_str = 'WAIT'
        self.debug = debug

        self.initial_state()

        self.processing_sensors(self.dict['sensors'])
        self.filter()
        self.select()


    def initial_state(self):

        self.state_min1 = np.full((1, 175), 1.0/175) #-1时间步的初始状态


    def processing_sensors(self,sensors):  #


        gps = []  #gps数据
        mic = []  # mic数据
        mic_position=[] # mic位置

        for dict in sensors:


            if 'gps' in dict.keys():
                str = dict['gps']
                x_str, y_str = str.split(',')
                gps.append((int(x_str), int(y_str)))


            if 'microphones' in dict.keys():

                mic_info = dict['microphones']

                if len(mic_position)==0:
                    for info in mic_info:
                        x_str, y_str = info.split(',')
                        mic_position.append((int(x_str), int(y_str)))

                values_tuple = tuple(mic_info.values())
                mic.append(values_tuple)

        self.gps = gps
        self.mic = mic
        self.mic_position = mic_position


    def get_diagonal_matrix(self,gps,mic): # 输入的是单个数据

        diagonal_matrix = None

        o = ObservationMatrix()
        o.gps_matrix()
        o.microphones_matrix(self.mic_position)

        o1 = o.gps_matrix
        o1 = o1[gps]
        o1 = o1.values

        o2 = o.microphones_matrix
        o2 = o2[mic]
        o2 = o2.values

        diagonal_matrix = o1 * o2
        sum_d = np.sum(diagonal_matrix)
        diagonal_matrix = diagonal_matrix/sum_d
        sum_d = sum(diagonal_matrix)

        #diagonal_matrix = np.diag(diagonal_matrix)



        return diagonal_matrix


    def filter(self):

        if self.debug == True:

            f_175 = debug_test(self.dict)



        else:
            f_175 = self.state_min1

        transition_matrix = cal_transition_matrix() #得到转移矩阵

        # state_175for10 = [] # 175
        # state_35for10 = [] # 35

        f_35 = self.state_175to35(f_175)
        visualisation(f_35)

        n_sensors = len(self.dict['sensors'])

        for i in range(n_sensors):
            gps = self.gps[i]
            mic = self.mic[i]
            diagnol_matrix = self.get_diagonal_matrix(gps,mic)

            f_175 = f_175 @ transition_matrix

            # f_test = self.state_175to35(f_175/np.sum(f_175))
            # visualisation(f_test)

            f_175 = f_175 * diagnol_matrix
            f_175 = f_175 / np.sum(f_175)
            # state_175for10.append(f_175)

            f_35 = self.state_175to35(f_175)
            # state_35for10.append(f_35)

            # 我想找出每一步的位置概率，以便debug
            visualisation(f_35)

        self.f_175_new = f_175 # 根据最新观测得到的175状态
        self.f_35_new = f_35 #


    def select(self):

        transition_matrix = cal_transition_matrix()  # 得到转移矩阵

        f_next_175 = self.f_175_new @ transition_matrix

        f_next_175 = f_next_175 / np.sum(f_next_175)

        f_next_35 = state_175to35(f_next_175)
        visualisation(self.f_35_new)
        f_v_35 = f_next_35.reshape((5, 7), order='F')

        max_value = f_next_35.max()  # 最大值
        max_index = np.argmax(f_next_35)  # 最大值第一次出现的位置（从 0 开始计数）
        position = num2position(max_index)
        print('预测下一步的位置是 ', position)
        print('预测下一步的最大值是 ', max_value)

        # 下面是更新阈值

        attempt_time = self.dict['remaining-attempts']

        self.threshold = 0.55
        self.threshold = self.threshold - (5 - attempt_time) * 0.01
        print('阈值是 ', self.threshold)

        if max_value > self.threshold or attempt_time == 0:
            str = f"PORTAL {position[0]},{position[1]}"
            self.return_str = str



        # def select(self,state=None): # 175个状态的state
    #
    #
    #     transition_matrix = cal_transition_matrix() #得到转移矩阵
    #
    #     f_next_175 = self.f_new_175 @ transition_matrix
    #     f_next_175 = f_next_175 / np.sum(f_next_175)
    #
    #     f_next_35 = self.state_175to35(f_next_175)  # 计算完了下一步的35状态，无观测序列
    #
    #
    #     #找出下一步状态的最大值
    #
    #
    #     max_value = f_next_35.max()  # 最大值
    #     max_index = np.argmax(f_next_35)  # 最大值第一次出现的位置（从 0 开始计数）
    #     position = self.num2position(max_index)
    #     print('预测下一步的位置是 ',position)
    #     print('预测下一步的最大值是 ',max_value)
    #
    #
    #
    #     attempt_time = self.dict['remaining-attempts']
    #
    #     self.threshold = 0.5
    #     self.threshold = self.threshold - (5-attempt_time) * 0.02
    #     print('阈值是 ', self.threshold)
    #
    #     if max_value > self.threshold or attempt_time == 1:
    #
    #         str = f"PORTAL {position[0]},{position[1]}"
    #         self.return_str = str



        # self.threshold = 0.55 - ( (5-attempt_time) * 0.05)
        # print('阈值是 ',self.threshold)
        #
        # if max_value > self.threshold or attempt_time == 1:
        #
        #     str = f"PORTAL {position[0]},{position[1]}"
        #
        #     self.return_str = str



        print()












    def num2position(self,index): # 把index变成position

        position = None

        n = 0


        for i in range(7):
            for j in range(5):

                if n == index:
                    position = (i,j)
                n = n + 1

        return position




    def state_175to35(self,f_175):

        f_1d = f_175.flatten()

        # reshape成 (35,5)，每行是5个
        f_groups = f_1d.reshape(35, 5)

        # 对每行求和
        f_35 = f_groups.sum(axis=1)
        s = np.sum(f_35)

        #print(f_35)

        return f_35


'''

    def forward(self,sensors_10):

        transition_matrix = cal_transition_matrix() #得到转移矩阵




        f_175 = self.f9_175

        state_175after10 = []
        state_35after10 = []

        for i in range(5): #只前向预测，不过滤

            f_175 = f_175 @ transition_matrix
            f_175 = f_175 / np.sum(f_175)  # 10之后的位置

            state_175after10.append(f_175)

            f_35 = self.state_175to35(f_175)
            state_35after10.append(f_35)
'''






# dict = {'before-start-position': [5, 0], 'remaining-attempts': 5,
#
#         'sensors': [
#   {"microphones": {"2,0": 1, "5,1": 2, "2,4": 2, "6,4": 1, "1,2": 1}, "gps": "5,1"},
#   {"microphones": {"2,0": 0, "5,1": 2, "2,4": 0, "6,4": 1, "1,2": 0}, "gps": "5,2"},
#   {"microphones": {"2,0": 2, "5,1": 2, "2,4": 1, "6,4": 2, "1,2": 1}, "gps": "7,2"},
#   {"microphones": {"2,0": 0, "5,1": 2, "2,4": 0, "6,4": 1, "1,2": 0}, "gps": "7,3"},
#   {"microphones": {"2,0": 1, "5,1": 2, "2,4": 1, "6,4": 2, "1,2": 1}, "gps": "7,1"}
# ],
#
#
#         'start-position': [5, 1]}
#
#
# a = DataLoader(dict, debug=True)






