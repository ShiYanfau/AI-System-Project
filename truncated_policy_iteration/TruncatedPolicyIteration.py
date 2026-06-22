
import pandas as pd
from data_loader import DataLoader
from itertools import product
import numpy as np

from tools import visualize_state_V, cal_success_probability,allocate_greedy
from tools import evaluate_start_value_once, choose_allocation_by_value


# 我决定state变成（x,y,gold_mask，wumpus_mask



class TruncatedPolicyIteration3:

    def __init__(self, dict, discount_factor=0.99, n_truncate=500):
        self.dict = dict
        self.discount_factor = discount_factor
        self.n_truncate = n_truncate
        self.first = True
        self.first_action = True
        self.step_history = []   # 记录走过哪里
        self.action2exit = (1, 1)

        self.intialize_before() # 地图初始化,创立了所有的state



    def step(self,dict=None):

        if self.first:  # 需要返回技能分配
            print('开始技能分配')
            self.first = False

            # 方案1 按数量比分配
            n_b = len(self.map['bridge_position'])
            n_w = len(self.map['w_position'])
            t = n_b+n_w
            p = 12.0/t
            n_b = round(p * n_b)
            n_w = 12-n_b
            self.allocate_skill_points(n_b, n_w)
            a = n_b
            f = n_w


            # 方案2 计算危险度

            # n_b = len(self.map['bridge_position'])
            # n_w = len(self.map['w_position'])
            # a, f = allocate_greedy(K=12, nB=n_b, nW=n_w)
            # self.allocate_skill_points(a, f)

            # 方案3 评估一次

            # start = self.map['start_position'][0]
            # eval_fn = lambda: evaluate_start_value_once(
            #     allowed_states=self.all_states,
            #     start_state=start,
            #     gamma=self.discount_factor,
            #     initialize_policy=self.initialize_policy,
            #     initialize_state_value=self.intialize_state_value,
            #     initialize_reward=self.initialize_reward,
            #     # 关键：先构建，再返回 transition_matrix
            #     initialize_transition=lambda: (self.initialize_transition() or self.transition_matrix),
            # )
            # a, f, _ = choose_allocation_by_value(
            #     K=12,
            #     set_allocation=self.allocate_skill_points,
            #     eval_start_value=eval_fn,
            # )
            # self.allocate_skill_points(a, f)


            print('技能分配结束')

            self.algorithm()

            return {"agility": a,"fighting": f}

        if self.first_action:  # 第一次返回动作，根据初始位置

            state = self.start_state
            self.first_action = False

        else:

            last_history = dict["history"][-1]

            outcome = last_history["outcome"]

            if 'position' in outcome:  # 杀死wumpus没有position
                position = outcome['position']
            else:
                position = outcome['killed-wumpus-at'] #杀死了wumpus

            #position = outcome['position']

            location= (position[0], position[1])  # 找到位置


            d1 = str(self.d1)
            d2 = str(self.d2)

            gold_list = self.map['gold_position']  # 地图上的金币数量，一般是2或者3个
            wumpus_list = self.map['w_position']

            d1_updated = ''.join('0' if pos in self.step_history else ch for pos, ch in zip(gold_list, d1))
            d2_updated = ''.join('0' if pos in self.step_history else ch for pos, ch in zip(wumpus_list, d2))

            self.step_history.append(location) # 把这一步加进去历史




            state = (location,d1_updated,d2_updated)  # 找到状态,当前状态

        # 补上战斗

        location, g, w = state
        if location in self.map['w_position']:
            wi = self.map['w_position'].index(location)
            if w[wi] == '1':  # 该位置的 W 仍然存活
                return 'FIGHT'


        action = self.policy.loc[[state]].idxmax(axis=1).iloc[0]

        direct2action = {
            (0, 1): 'SOUTH',
            (0, -1): 'NORTH',
            (-1, 0): 'WEST',
            (1, 0): 'EAST',
            (1, 1): 'EXIT',
            (2,2):'FIGHT'
        }

        action = direct2action[action]

        return action

    def allocate_skill_points(self, n_b=6, n_w=6):


        # 计算成功率

        p_bridge = cal_success_probability(n_b,12)
        p_wumpus = cal_success_probability(n_w,13)


        self.p_wumpus = p_wumpus
        self.p_bridge = p_bridge




    def intialize_before(self):  # 创建了状态空间，每个位置都有对应的若干个状态，还有一个死亡的location以及一个exit的位置



        self.data = DataLoader(self.dict)

        self.map = self.data.map

        # 包含陷阱桥以及wumpus
        self.allowed_locations = self.map['start_position'] + self.map['gold_position'] + self.map['road_position'] + \
                                 self.map['bridge_position'] + self.map['w_position'] + self.map['pit_position']  # 所有可行的状态都在这

        self.all_l = self.allowed_locations.copy() # 这个是不算吸收位置的位置集合

        self.exit_location = (100,100)
        self.fight_action = (2,2)

        self.allowed_locations.append(self.exit_location)  # 把退出位置加进去，这个退出位置是对应奖励的，达到退出状态可以获得奖励

        gold_list = self.map['gold_position'] # 地图上的金币数量，一般是2或者3个
        wumpus_list = self.map['w_position']

        str_gold = '1' * len(gold_list) # 字符串，1代表金币还在，0代表被收集
        str_wumpus = '1' * len(wumpus_list) # 字符串  1代表存活

        n_gold = len(gold_list)
        n_wumpus = len(wumpus_list)

        all_states = []  # 没有死亡

        str_list_gold = [''.join(p) for p in product('01', repeat=n_gold)]
        str_list_wumpus = [''.join(p) for p in product('01', repeat=n_wumpus)]

        for location in self.allowed_locations:
            for g in str_list_gold:
                for w in str_list_wumpus:
                    state = (location, g, w)
                    all_states.append(state)  # 创建完全部的状态了




        d1 = '1' * n_gold
        d2 = '1' * n_wumpus

        self.dead_location = (-1,-1)

        self.dead_state = ((-1, -1), d1, d2)  # 死亡状态

        all_states.append(self.dead_state) # 加上死亡状态

        self.all_states = all_states   # 所有的状态空间  查验了一下，状态空间数量没问题

        print('初始化完成')


        #下面都是一些补充的东西
        self.start_state = (self.map['start_position'][0],d1,d2)
        self.d1 = d1
        self.d2 = d2


    def algorithm(self):

        print('开始算法')

        state_values = self.intialize_state_value()
        rewards = self.initialize_reward()  # 表格
        self.initialize_transition()
        tran_probability = self.transition_matrix.copy()
        policy = self.initialize_policy()  # 初始随机策略

        # ====== 新增：轻量 NumPy 缓存（不改原变量名） ======

        # 状态索引（与 DataFrame 索引一致）
        state2idx = {s: i for i, s in enumerate(self.all_states)}

        # 常量向量视图（与 rewards 共享内存）
        R_vec = rewards['value'].to_numpy()

        # (state, action) -> (next_state_idx_array, prob_array)
        trans_cache = {}
        tm = tran_probability
        for key, row in tm.iterrows():  # 一次性展开，后面热循环不再 .loc/.items()
            vals = row.to_numpy()
            nz = np.nonzero(vals)[0]
            if nz.size:
                # 直接用当前 dtype 即可；如需更严谨可 .astype(np.float64)
                trans_cache[key] = (nz, vals[nz])

        # 非终止态列表（少做无效迭代）
        non_terminal_states = [s for s in self.all_states
                               if s[0] != (100, 100) and s[0] != (-1, -1)]
        # 提前截断阈值
        tol = 1e-6

        equal_strict = False

        while equal_strict == False:

            # ================= policy evaluation（加速 + 提前截断） =================
            j = 0
            while j < self.n_truncate:
                j = j + 1
                if j%100 == 0:
                    print(j)

                # 用当前 V 的快照做“同步更新”（更稳的收敛判据）
                V_snapshot = state_values['value'].to_numpy().copy()
                delta = 0.0

                for state in non_terminal_states:  # 遍历非终止态
                    pi_s = policy.loc[[state]].squeeze("index")  # 每个状态的策略分布

                    s_v = 0.0
                    for action, prob_pi in pi_s.items():
                        if prob_pi == 0.0:
                            continue

                        key = (state, action)
                        cache = trans_cache.get(key, None)
                        if cache is None:
                            continue

                        ns_idx_arr, p_arr = cache
                        # q = Σ p * (R + γ V) —— NumPy 向量点积
                        q = np.dot(p_arr, R_vec[ns_idx_arr] + self.discount_factor * V_snapshot[ns_idx_arr])
                        s_v += prob_pi * q

                    # 就地更新，同时记录本轮最大变化用于提前截断
                    old = state_values.at[state, 'value']
                    state_values.at[state, 'value'] = s_v
                    diff = abs(s_v - old)
                    if diff > delta:
                        delta = diff

                # 一轮 sweep 后检查是否收敛
                if delta < tol:
                    # print(f"policy evaluation early stop at {j}, delta={delta:.2e}")
                    break

            # ================= policy improvement（保持原流程，内部用缓存提速） =================
            policy_old = policy.copy()

            # 取一次当前 V 的视图，避免在内环重复取值
            V_impr = state_values['value'].to_numpy()

            for state in self.all_states:  # 遍历所有状态
                location, g, w = state
                if location == (100, 100) or location == (-1, -1):  # 终止态不参与迭代
                    continue

                actions = self.action_space(location)  # 所有被允许的动作
                if len(actions) == 0:
                    continue

                max_q = -1000000.0
                best_action = None

                for action in actions:
                    key = (state, action)
                    cache = trans_cache.get(key, None)
                    if cache is None:
                        q = 0.0
                    else:
                        ns_idx_arr, p_arr = cache
                        # q = Σ p * (R + γ V) —— 这里也用向量点积
                        q = np.dot(p_arr, R_vec[ns_idx_arr] + self.discount_factor * V_impr[ns_idx_arr])

                    if q > max_q:
                        max_q = q
                        best_action = action

                policy.loc[[state], :] = 0
                policy.at[state, best_action] = 1  # 更改策略

            equal_strict = policy.equals(policy_old)

        print('algorithm计算结束')

        self.policy = policy

        print(1)

    def initialize_policy(self):

        actions_colum = [(0, 1), (0, -1), (1, 0), (-1, 0),self.action2exit]

        states = self.all_states.copy()

        states.remove(self.dead_state)  # 去掉死亡的动作

        s_c = states.copy()

        # 去掉吸收态动作
        for s in states:
            location, g, w = s
            if location == self.exit_location:
                s_c.remove(s)


        states = s_c

        policy = pd.DataFrame(0.0, index=states, columns=actions_colum)


        for state in policy.index:
            location, g, w = state
            actions = self.action_space(location)
            n = len(actions)
            for action in actions:
                policy.at[state, action] = 1.0 / n


        return policy


    def initialize_transition(self):  # 建立一个p_s'|s,a的表  # 添加dead情况

        col = self.all_states.copy()


        state_action_pairs = []

        for state  in self.all_states:
            location,g,w = state
            actions = self.action_space(location) #找到这个location可能的状态

            if len(actions) == 0:
                continue    # 死亡状态和一些到达不了的状态，没想到把终点状态也算进去了

            for action in actions:
                state_action_pairs.append((state, action)) # 状态-动作  所有状态以及对应的动作的空间

        # 疑问点： 死亡状态，是否需要动作   暂时添加进

        check = state_action_pairs[-1]

        self.transition_matrix = pd.DataFrame(0.0, index=state_action_pairs, columns=col)  # 全是0

        # 更改概率转移矩阵的数值
        for state in self.all_states:
            location,g,w = state

            actions = self.action_space(location)  # 找到了这个位置所有的可行动作

            self.print = False


            for action in actions:

                # if state == ((6, 3), '000', '00') and action == (0,1):
                #
                #     self.print = True


                if len(actions) == 0: #死亡状态
                    self.transition_matrix.at[state,state] = 1
                    continue

                if action == self.action2exit: # 退出动作
                    next_state = (self.exit_location, g, w) #奖励状态
                    self.transition_matrix.at[(state, action), next_state] = 1 #回到了起点，选择退出动作一定变成奖励状态
                    continue

                left = (action[1], -action[0])  # 左转（顺时针公式反过来）
                right = (-action[1], action[0])

                count = 0

                if left in actions:
                    # print('可以左拐')
                    next_location_left = (location[0] + left[0], location[1] + left[1]) # 左转的位置

                    count += 0.1  # 总体的概率

                    self.state_trans_assistant(next_location_left,state,action,g,w,0.1)

                if right in actions:
                    # print('可以右拐')
                    next_location_right = (location[0] + right[0], location[1] + right[1])

                    count += 0.1

                    self.state_trans_assistant(next_location_right, state, action, g, w, 0.1)


                next_location = (location[0] + action[0], location[1] + action[1]) # 下一位置
                self.state_trans_assistant(next_location, state, action, g, w, 1-count)

                # 下一位置是金币，桥，wumpus，坑




        print('状态转移矩阵完成')

        # 检查状态转移矩阵每一行是不是和为1

        row_sum = self.transition_matrix.sum(axis=1)

        # 判断是否等于 1
        is_one = row_sum == 1
        print()




    def state_trans_assistant(self,next_location,state,action,g,w,p_avaiable):


        if next_location in self.map['pit_position']:  # 百分百死亡
            next_state = self.dead_state
            self.transition_matrix.at[(state, action), next_state] += p_avaiable

            if self.print:
                print('死亡状态-坑',next_location,'概率',p_avaiable)

        elif next_location in self.map['gold_position']:  # 更改金币状态
            # 如果金币已经被捡了，如果没被捡
            pos = self.map['gold_position'].index(next_location)  # 找到金币的位置
            if g[pos] == '1':  # 金币还在，没有捡
                g_c = list(g)  # 把字符串变成 list
                g_c[pos] = '0'  # 注意要用字符串 '0' 而不是数字 0
                g_c = ''.join(g_c)
                next_state = (next_location, g_c, w)
                self.transition_matrix.at[(state, action), next_state] = p_avaiable
                if self.print:
                    print('有金币状态', next_location, '概率', p_avaiable)

            elif g[pos] == '0':  # 金币已经被捡了
                next_state = (next_location, g, w)
                self.transition_matrix.at[(state, action), next_state] = p_avaiable
                if self.print:
                    print('无金币状态', next_location, '概率', p_avaiable)

        elif next_location in self.map['bridge_position']:  # 概率死亡

            next_state = (next_location, g, w)  # 过了的下一个状态

            self.transition_matrix.at[(state, action), next_state] = p_avaiable * self.p_bridge


            self.transition_matrix.at[(state, action), self.dead_state] += p_avaiable * (1 - self.p_bridge)  # 没过成

            if self.print:
                print('死亡状态-坑',self.transition_matrix.at[(state, action), next_state],'以及',self.transition_matrix.at[(state, action), self.dead_state])


        elif next_location in self.map['w_position']:  # 更改w状态，概率死亡
            # 如果已经被打死了，如果没被打死
            pos = self.map['w_position'].index(next_location)  # 找到金币的位置
            if w[pos] == '1':  # wumpus还存活
                w_c = list(w)  # 把字符串变成 list
                w_c[pos] = '0'  # 注意要用字符串 '0' 而不是数字 0
                w_c = ''.join(w_c)
                next_state = (next_location, g, w_c)  # 打赢
                self.transition_matrix.at[(state, action), next_state] = p_avaiable * self.p_wumpus

                self.transition_matrix.at[(state, action), self.dead_state] += p_avaiable * (1 - self.p_wumpus)  # 没打赢

            elif w[pos] == '0':  # wumpus已经死了
                next_state = (next_location, g, w)
                self.transition_matrix.at[(state, action), next_state] = p_avaiable

            if self.print:
                print('死亡状态-坑', self.transition_matrix.at[(state, action), next_state], '概率', )


        else:
            next_state = (next_location, g, w)
            self.transition_matrix.at[(state, action), next_state] = p_avaiable
            if self.print:
                print('普通状态,位置',state, '下一状态',next_state, self.transition_matrix.at[(state, action), next_state], '概率', )

    def initialize_reward(self):  # 在确定性的情况下，rewards可以简化成只和next state有关,指的是 进到这个位置，得到的奖励

        # 创建reward table

        states = self.all_states.copy()

        reward_table = pd.DataFrame(0.0, index=states, columns=['value'])

        for state in states:
            location,g,w = state

            if location == self.exit_location:
                n = g.count('0')  # 多少个被捡了
                if n==0:
                    reward_table.at[state, 'value'] = 0.8 #这个大小和鼓励探索的数值有关

                else:

                    reward_table.at[state, 'value'] = n + 1


            elif location == (-1,-1): # 进入死亡状态的惩罚
                reward_table.at[state, 'value'] = 0
            else:
                reward_table.at[state, 'value'] = -0.01 # 步数惩罚


        return reward_table



    def intialize_state_value(self): # 初始化state_value

        states = self.all_states.copy()

        state_value = pd.DataFrame(0.0, index=states, columns=['value'])

        return state_value


    def action_space(self, location):

        if location == (-1, -1):

            return []  # 死亡状态返回死亡动作


        south = (0, 1)
        north = (0, -1)
        east = (1, 0)
        west = (-1, 0)

        self.action2exit = (1,1) # 这是退出动作


        actions = [south, north, east, west]

        available_actions = []

        for action in actions:

            next_state = (location[0] + action[0], location[1] + action[1])

            if next_state in self.allowed_locations:
                available_actions.append(action)

        if location in self.map['start_position']:  # 在出口的话，给一个exit的动作

            available_actions.append(self.action2exit)


        return available_actions

