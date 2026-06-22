"""
    To use this implementation, you simply have to implement `agent_function` such that it returns a legal action.
    You can then let your agent compete on the server by calling
        python3 client_simple.py path/to/your/config.json
    
    The script will keep running forever.
    You can interrupt it at any time.
    The server will remember the actions you have sent.

    Note:
        By default the client bundles multiple requests for efficiency.
        This can complicate debugging.
        You can disable it by setting `single_request=True` in the last line.
"""

import itertools
import json
import logging
import random

import numpy as np
import requests
import time
from collections import deque



class Agent:
    def __init__(self,request_dict):
        #映射关系
        self.char_to_num = {
            'P': 4,
            'W': 0,
            'M': 1,
            'B': 1,
            'C': 1
        }

        self.map = request_dict.get('map').split('\n') # list

        self.max_time = request_dict.get('max-time')
        self.start_echo = request_dict.get('observations').get('echo')
        self.start_cell = request_dict.get('observations').get('current-cell')

        self.time = 0

        self.p_B_conditioned_C = 0.8
        self.p_C_conditioned_C = 0.2
        self.p_B_conditioned_B = 0.8
        self.p_C_conditioned_B = 0.2

        self.creat_map()
        self.map_information()
        self.best_time()
        self.best_actions()
        if len(self.p_positions) != 0:
            self.create_echo_map()

        self.actions()

    def creat_map(self):
        self.char_map = np.array([list(string) for string in self.map]) #没扩张的字符地图

        vectorized_map = np.vectorize(self.char_to_num.get)
        self.nummer_map = vectorized_map(self.char_map) #没扩张数字图

        size = len(self.map)

        self.expand_nummer_map = np.full((size+2, size+2), 1) #这里修改了，注意一下/ 又改回来了/又改了
        self.expand_nummer_map[1:size+1,1:size+1] = self.nummer_map #扩展数字图创建完毕

        self.expand_char_map = np.full((size+2,size+2),'M')
        self.expand_char_map[1:size+1,1:size+1] = self.char_map #扩展字符地图创建完毕


        self.full_size = size + 2





        print(1)

    def map_information(self):
        self.w_positionss = np.where(self.expand_char_map == 'W')
        self.w_positions = list(zip(self.w_positionss[1], self.w_positionss[0]))
        self.w_positions_rc = list(zip(self.w_positionss[0], self.w_positionss[1]))

        self.b_positions = np.where(self.expand_char_map == 'B')
        self.b_positions = list(zip(self.b_positions[1], self.b_positions[0]))

        self.c_positions = np.where(self.expand_char_map == 'C')
        self.c_positions = list(zip(self.c_positions[1], self.c_positions[0]))

        self.p_positions = np.where(self.expand_char_map == 'P')
        self.p_positions = list(zip(self.p_positions[1], self.p_positions[0]))

        self.m_positions = np.where(self.char_map == 'M')
        self.m_positions = list(zip(self.m_positions[1], self.m_positions[0]))
        self.m_positions = [(x + 1, y + 1) for x, y in self.m_positions]


        print(1)
    def create_echo_map(self):
        self.echo_map = np.zeros_like(self.expand_nummer_map,dtype=float)

        for index, _ in np.ndenumerate(self.echo_map):
            distances = []
            for p_position in self.p_positions:
                x = p_position[0] - index[0]
                y = p_position[1] - index[1]
                distances.append(x**2 + y**2)
            distance = min(distances)

            if distance == 0:
                self.echo_map[index[1]][index[0]] = 1
            else:
                self.echo_map[index[1]][index[0]] =  1.0 / distance

       # self.start_echo = False

        if self.start_echo == False:
            m = np.full(self.echo_map.shape,1.0)
            self.echo_map = m - self.echo_map

        for index, value in np.ndenumerate(self.probality):
            self.probality[index] = value * self.echo_map[index]

    #    print(1)

    def best_time(self): #找到对应点的时间

        self.time_map = np.full(self.expand_nummer_map.shape,1000) #创建一个全是1000的数组

        #self.laiyuan = []


        for index in self.w_positions: #这样的话可以节省内存空间
            self.time_map[index[1]][index[0]] = 0
            self.bf_search(index)



    def bf_search(self,index): # 找到边界就停止, 从neighboor里找到最小的和自己相加

        queue = deque([index])

      #  neigboors,_ = self.get_neighboors(index) # 接收的是列表

        while queue:
            y_ori,x_ori  = queue.popleft()
            current_distance = self.time_map[x_ori][y_ori]
            neigboors, _ = self.get_neighboors((y_ori, x_ori))  # 接收的是列表
            for neigboors_index in neigboors:
                new_distance = current_distance + self.expand_nummer_map[neigboors_index[1]][neigboors_index[0]]
                if new_distance < self.time_map[neigboors_index[1]][neigboors_index[0]]:
                    self.time_map[neigboors_index[1]][neigboors_index[0]] = new_distance
                    queue.append(neigboors_index)


        '''''
        if self.laiyuan in neigboors:
            neigboors.remove(self.laiyuan)
        self.laiyuan = index

        
        if index[0]<0 or index[0]>self.full_size - 1 or index[1]<0 or index[1]>self.full_size-1: #超出边界的点
            return None # 这个返回值得琢磨一下
        
        for neigboors_index in neigboors:
            x = neigboors_index[1]
            y = neigboors_index[0]
            n1 = self.time_map[x][y]
            n2 = self.expand_nummer_map[x][y] + self.time_map[index[1]][index[0]] #这里需要修改
            #self.time_map[neigboors_index] = min(self.time_map[neigboors_index],self.expand_nummer_map[neigboors_index] + self.time_map[index])
            self.time_map[x][y] = min(n1,n2)
           # self.bf_search(neigboors_index)

        for neigboors_index in neigboors:
            self.bf_search(neigboors_index)

'''


    def get_neighboors(self,index): #坐标为导向

        actions = ['west','east','south','north']

        neighbors = [
            (index[0] - 1, index[1]),  # 西 走
            (index[0] + 1, index[1]),  # 东
            (index[0], index[1] + 1),  # 南
            (index[0], index[1] - 1)  # 北
        ]

        if index[0] - 1 < 0: #西
            neighbors.remove( (index[0] - 1, index[1]))
            actions.remove('west')

        if index[0] + 1 >= self.full_size: # 东
            neighbors.remove((index[0] + 1, index[1]))
            actions.remove('east')

        if index[1] + 1 >= self.full_size: # 南
            neighbors.remove( (index[0], index[1] + 1))
            actions.remove('south')

        if index[1] - 1 < 0: # 北
            neighbors.remove( (index[0], index[1] - 1)) #北
            actions.remove('north')


        return neighbors,actions #返回的是列表



    def best_actions(self):#找到对应点的最佳路径

        self.probality = np.full(self.expand_nummer_map.shape,0.0)


        if self.start_cell == 'B': # 要考虑没有c的情况
            if len(self.c_positions) == 0: # 观测到B,但没有C
                n1 = 1.0 / len(self.b_positions)
                for index in self.b_positions:
                    self.probality[index[1]][index[0]] = n1
            elif len(self.b_positions) == 0:# 观测到b但没有b

                n1 = 1.0 / len(self.c_positions)
                for index in self.c_positions:
                    self.probality[index[1]][index[0]] = n1

            else: # 观测到B且有C有B 得改
                p_Bo_Br = 0.8
                p_Co_Br = 0.2
                p_Bo_Cr = 0.2
                p_Co_Cr = 0.8
                sum_b = len(self.b_positions)
                sum_c = len(self.c_positions)
                p_Cr = sum_c/(sum_b+sum_c)
                p_Br = sum_b/(sum_b+sum_c)

                p_Bo = p_Bo_Br *p_Br + p_Bo_Cr * p_Cr
                p_Co = p_Co_Br * p_Br + p_Co_Cr * p_Cr

                # 求 p_Br_Bo
                p_Br_Bo = p_Bo_Br * p_Br / p_Bo
                p_Cr_Bo = p_Bo_Cr * p_Cr / p_Bo

                # 求 p_Cr_Co
                p_Cr_Co = p_Co_Cr * sum_c / (sum_c+sum_b) / p_Co
                p_Br_Co = p_Co_Br * p_Br / p_Co



                n1 = 1.0 * p_Br_Bo / sum_b
                n2 = 1.0 * p_Cr_Bo / sum_c
                for index in self.b_positions:
                    self.probality[index[1]][index[0]] = n1
                for index in self.c_positions:
                    self.probality[index[1]][index[0]] = n2

        if self.start_cell == 'C':
            if len(self.b_positions) == 0: # 观测到C但没有B
                n1 = 1.0 / len(self.c_positions)
                for index in self.c_positions:
                    self.probality[index[1]][index[0]] = n1
            elif len(self.c_positions) == 0:# 观测到c但没有C
                n1 = 1.0 / len(self.b_positions)
                for index in self.b_positions:
                    self.probality[index[1]][index[0]] = n1
            else:# 观测到c但有c
                p_Bo_Br = 0.8
                p_Co_Br = 0.2
                p_Bo_Cr = 0.2
                p_Co_Cr = 0.8
                sum_b = len(self.b_positions)
                sum_c = len(self.c_positions)
                p_Cr = sum_c / (sum_b + sum_c)
                p_Br = sum_b / (sum_b + sum_c)

                p_Bo = p_Bo_Br * p_Br + p_Bo_Cr * p_Cr
                p_Co = p_Co_Br * p_Br + p_Co_Cr * p_Cr

                # 求 p_Br_Bo
                p_Br_Bo = p_Bo_Br * p_Br / p_Bo
                p_Cr_Bo = p_Bo_Cr * p_Cr / p_Bo

                # 求 p_Cr_Co
                p_Cr_Co = p_Co_Cr * sum_c / (sum_c + sum_b) / p_Co
                p_Br_Co = p_Co_Br * p_Br / p_Co

                n1 = 1.0 * p_Br_Co / sum_b
                n2 = 1.0 * p_Cr_Co / sum_c


                for index in self.b_positions:
                    self.probality[index[1]][index[0]] = n1
                for index in self.c_positions:
                    self.probality[index[1]][index[0]] = n2



        if self.start_cell == 'P':
            n = 1.0/len(self.p_positions)
            for index in self.p_positions:
                self.probality[index[1]][index[0]] = n

        if self.start_cell == 'M':
            n = 1.0/len(self.m_positions)
            for index in self.m_positions:
                self.probality[index[1]][index[0]] = n





    #    print(1)



    def actions(self):
        # 我现在有概率图 self.probablity
        # 有最短路径时间图
        # 我现在要做的就是找到某一个actions，使得excepted_time最短
        # 没有找到的位置都设置成 最大值
        # 找到位置的都设置成路径的值 找到的记得减0.5， 如果是b或者c或者M的话
        # 我得设置一大批指针

        queue = deque()
        # r,c 南，北，东，西
        '''
        dict = {
            'Go south': (1,0),
            'Go north': (-1,0),
            'Go east': (0,1),
            'Go west': (0,-1)
        }
        '''
        actions_final = []
        maximal_time_map = np.full(self.time_map.shape,0.0) # max_time_map全是0

        for index,value in np.ndenumerate(self.probality):
            if value != 0:
                queue.append(index)
                if self.start_cell == 'B' or self.start_cell == 'C' or self.start_cell == 'M':
                    maximal_time_map[index] = 0.5
                elif(self.start_cell == 'P'):
                    maximal_time_map[index] = float(4)

        # 现在queue中存储了所有可能的起始点的坐标

        #action_select = ['GO south','GO north','GO east','GO west'] #选的
        #direction_select = [(1,0),(-1,0),(0,1),(0,-1)]

        action_select = ['GO south', 'GO east', 'GO west', 'GO north']  # 选的
        direction_select = [(1, 0), (0, 1), (0, -1),(-1, 0)] # 南加北等于3，东加西也等于3

        dict = {} #空字典
        action_list = []

        for position in queue:
            dict[position] = position

        #现在不是空字典了，更新值不更新键

        change = True
        pre_index = -1



        while len(actions_final)<=self.max_time and dict:

            list_direction = [0,0,0,0]  # 南，北，东，西  # 南 东 西 北

            for n in range(0,4): # start是起始位置，now是移动的位置。
                # 如果出界了怎么办，还没有加出界的边界条件，出界了直接最大值得了，把出界点对应点原点去掉，固定为max_time
                for start,now in list(dict.items()):
                    if now[0] + direction_select[n][0] <0 or now[1]+direction_select[n][1]<0 or now[0] + direction_select[n][0] >=self.full_size or now[1]+direction_select[n][1] >=self.full_size:
                        r = max(0,min(now[0] + direction_select[n][0],self.full_size-1))
                        c = max(0,min(now[1] + direction_select[n][1],self.full_size-1))
                        rd = np.abs(r-(now[0] + direction_select[n][0]))
                        cd = np.abs(c-(now[1] + direction_select[n][1]))
                        list_direction[n] += (rd+cd+self.time_map[r][c]) * self.probality[start]
                     #   maximal_time_map[start] = self.max_time
                     #   del dict[start]
                       # print(1)
                    else: # 四个方向的期望
                        list_direction[n] += self.time_map[now[0] + direction_select[n][0]][now[1] + direction_select[n][1]] * self.probality[start]

            # 上面是选择部分
            # 下面是确定部分
            # 所有操作都是通过数字连接的
            # 增加一个防止返回的方法

            #min_value = min(list_direction)  # 找到最小元素
           # index = list_direction.index(min_value)  # 找到最小元素的下标
            chengfa = 0.1
            chengfa2 = 1.002

            arr = [0,1,2,3]

            if change == False:
                list_direction[3-pre_index] += chengfa # 0.2可以进16.5秒 牛逼
                arr.remove(3-pre_index)
                arr.remove(pre_index)
                #list_direction[pre_index] *= 0.98
                list_direction[arr[0]] *= chengfa2
                list_direction[arr[1]] *= chengfa2
               # chengfa += 0.002
                chengfa2 += 0.0003
            else:
                chengfa = 0.1
                chengfa2 = 1.002
                #chengfa += 0.015
                #list_direction[]
            min_value = min(list_direction) # 找到最小元素
            indexes = [i for i, x in enumerate(list_direction) if x == min_value]
            index = random.choice(indexes) # 加了个随机选择最小元素
            pre_index = index



            actions_final.append(action_select[index]) # 找到了方向
            action_list.append(index) # 把动作编号记下来，方便随时使用
            change = False

            #下面是更新部分
            for start,now in list(dict.items()):
               # now[0] += direction_select[index][0]
               # now[1] += direction_select[index][1] #更新一下位置
                new_now = (now[0] + direction_select[index][0], now[1] + direction_select[index][1])
                dict[start] = new_now
                if new_now[0]<0 or new_now[0]>self.full_size-1 or new_now[1]<0 or new_now[1]>self.full_size-1:

                    maximal_time_map[start] += 1

                else:
                   maximal_time_map[start] += self.expand_nummer_map[new_now]


                if new_now in self.w_positions_rc or maximal_time_map[start] >= self.max_time: # 这个点已经找到了洞穴，删除这个点，更新maxmal_time_map，现在这里面全是最大时间
                    # 现在的问题是 通过什么办法简洁有效找到时间

                   del dict[start]
                   change = True

                  #  print(1)

            #    if maximal_time_map[start] >= self.max_time:
             #       del dict[start]


            # 边界条件：max_time_map开始变大了

        if len(actions_final) == 0:
            print(1)


        print(1)

        self.actions_final = actions_final
        sum = np.sum(self.probality)
        probality = 1.0 * self.probality.copy() / sum
        maximal_time_map[maximal_time_map>self.max_time] = self.max_time
        self.expected_time = maximal_time_map * probality
        self.expected_time = np.sum(self.expected_time[self.expected_time != 0 ])
        # self.expected_time = np.mean(maximal_time_map[maximal_time_map != 0]) # 非零部分的平均值

        print(1)

            # 这里用dict表示

#吗的 这代码该怎么写




def agent_function(request_dict): # 传入的就是字典，json文件。
    # TOOD: Implement this function in a better way
    wumpus = Agent(request_dict)
    actions = wumpus.actions_final
    expected_time = wumpus.expected_time

    print('I got the following request:')
    print(request_dict)
    return {"actions": actions, "expected-time": expected_time}

   # return {"actions": ["GO south", "GO east"], "expected-time": 1.5}


def run(config_file, action_function, single_request=False):
    logger = logging.getLogger(__name__)

    with open(config_file, 'r') as fp:
        config = json.load(fp)
    
    logger.info(f'Running agent {config["agent"]} on environment {config["env"]}')
    logger.info(f'Hint: You can see how your agent performs at {config["url"]}agent/{config["env"]}/{config["agent"]}')

    actions = []
    for request_number in itertools.count():
        logger.debug(f'Iteration {request_number} (sending {len(actions)} actions)')
        # send request
        response = requests.put(f'{config["url"]}/act/{config["env"]}', json={
            'agent': config['agent'],
            'pwd': config['pwd'],
            'actions': actions,
            'single_request': single_request,
        })
        if response.status_code == 200:
            response_json = response.json()
            for error in response_json['errors']:
                logger.error(f'Error message from server: {error}')
            for message in response_json['messages']:
                logger.info(f'Message from server: {message}')

            action_requests = response_json['action-requests']
            if not action_requests:
                logger.info('The server has no new action requests - waiting for 1 second.')
                time.sleep(1)  # wait a moment to avoid overloading the server and then try again
            # get actions for next request
            actions = []
            for action_request in action_requests:
                actions.append({'run': action_request['run'], 'action': action_function(action_request['percept'])})
        elif response.status_code == 503:
            logger.warning('Server is busy - retrying in 3 seconds')
            time.sleep(3)  # server is busy - wait a moment and then try again
        else:
            # other errors (e.g. authentication problems) do not benefit from a retry
            logger.error(f'Status code {response.status_code}. Stopping.')
            break


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    import sys
   # dict = {"map": "MMMMMMMMMBBMMMM\nMMMMMMMMMMBMMMM\nMMPPPBMMMBMCMMM\nCMPBBCCPMMMWPMM\nCCCCCWCCCBPPBBM\nMCCPCCWCCBCBPBB\nMMWCMMPMCWBCBBM\nMMMPBMWBBPMMMMM\nMMPMMMMBPCCBBMM\nMMPBCMPMPPPCPMM\nMMPWMPMMPBMWBMM\nMMBBWPMBMPMMMMM\nMMMPCPMPMBBBMMM\nMMBBCCMMMMMBMMM\nMMMBBCMMMMMMMMM", "observations": {"echo": True, "current-cell": "B"}, "initial-equipment": [], "max-time": 24.0}
   # ceshi = Agent(dict)

    json_path = '../ji18faba-2-main/agent-configs/env-5.json'
    run(json_path, agent_function, single_request=False)


   # ceshi = Agent(dict)

  #  run(sys.argv[1], agent_function, single_request=True)




