
import numpy as np
import pandas as pd
from transition_matrix import cal_transition_matrix
from observation_matrix import ObservationMatrix

from tools import debug_test,visualisation

from tools import debug_test,state_175to35,visualisation,num2position,check_gps_o
import numpy as np
#这个是用高精度tracker来看transition矩阵是不是对的

import pandas as pd


def get_gps(gps):
    o = ObservationMatrix()
    o.gps_matrix()

    o1 = o.gps_matrix
    o1 = o1[gps]
    o1 = o1.values

    sum_o = np.sum(o1)

    o1 = o1/sum_o
    check_gps_o(o1)


    return o1


class test_gps:
    def __init__(self,dict,debug=False):

        self.dict = dict
        self.debug = debug
        self.return_str = 'WAIT'

        self.forward()
        self.select()


    def forward(self):

        transition_matrix = cal_transition_matrix() #得到转移矩阵
        if self.debug == True:

            f_175 = debug_test(self.dict)
            s=1

        else:
            f_175 = np.full((1, 175), 1.0/175) #-1时间步的初始状态
            s=0

        n_sensors = len(self.dict['sensors'])


        f_35_test = state_175to35(f_175)
        visualisation(f_35_test)





        for i in range(s,n_sensors):

            gps = self.dict['sensors'][i]
            gps = gps['gps']
            gps = tuple(map(int, gps.split(',')))
            if gps == (6,3):
                print()
            diag_vector = get_gps(gps)

            f_175 = f_175 @ transition_matrix

            f_test_35 = state_175to35(f_175)
            visualisation(f_test_35)

            f_175 = f_175 * diag_vector
            f_175 = f_175 / np.sum(f_175)
            f_35 = state_175to35(f_175)
            visualisation(f_35)
            print()

        self.f_175_new = f_175
        self.f_35_new = f_35


        print()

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

        #下面是更新阈值

        attempt_time = self.dict['remaining-attempts']

        self.threshold = 0.38
        self.threshold = self.threshold - (5 - attempt_time) * 0.01
        print('阈值是 ', self.threshold)

        if max_value > self.threshold or attempt_time == 1:
            str = f"PORTAL {position[0]},{position[1]}"
            self.return_str = str


        print()




# dict = {'before-start-position': [4, 4], 'remaining-attempts': 5,
#
#         'sensors': [
#   {"gps": "2,3"},
#   {"gps": "4,5"},
#   {"gps": "7,2"}
# ],
#
#
#         'start-position': [4, 4]}
#
#
# a = test_gps(dict, debug=True)
#
#
#
