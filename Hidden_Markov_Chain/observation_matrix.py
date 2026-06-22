
import numpy as np
import pandas as pd


def get_neighbor(position):
    neighbor6 = []
    neighbor2 = []

    for m in [1,0,-1]:
        for n in [1,0,-1]:
            new_position = (position[0] + m, position[1] + n)
            if new_position not in neighbor6:
                neighbor6.append(new_position)

    for m in [2,1, 0, -1,-2]:
        for n in [2,1, 0, -1,-2]:
            new_position = (position[0] + m, position[1] + n)
            if new_position not in neighbor6 and new_position not in neighbor2:
                neighbor2.append(new_position)

    neighbor6.remove(position)


    return neighbor6, neighbor2

def get_distance(position, sensor_position):
    distance_squared = []
    for sensor in sensor_position:
        d2 = np.sum((np.array(sensor) - np.array(position)) ** 2)
        distance_squared.append(d2)

    return distance_squared


def cal_P(d2,min,max):

    if d2 == 0:
        p = [0,0,1]
        return p

    point1 = d2 * 0.25
    point2 = d2

    point1 = np.clip(point1,min,max)
    point2 = np.clip(point2,min,max)

    length1 = point1 - min
    length2 = point2 - point1
    length3 = max - point2

    total_length = 1.0*(max-min)

    p_l3 = length3 / total_length  #    >d2,  d2 ---------
    p_l2 = length2 / total_length  # 1/4 d2 ----- d2
    p_l1 = length1 / total_length   #  ------- 1/4 d2


    p0 = p_l1 * 0.8
    p1 = p_l2 * 0.9 + p_l1 * 0.1
    p2 = p_l3 * 1 + p_l2*0.1 +p_l1*0.1

    p=[p0,p1,p2]

    p=p/sum(p)

    return p

class ObservationMatrix:
    def __init__(self):

        self.observation_matrix = None


    def gps_matrix(self):

        label_x = []

        for i in range(7):
            for j in range(5):
                label_x.append((i, j))

        label_y = []

        for i in range(-2,9):
            for j in range(-2,7):
                label_y.append((i, j))

        n_x = len(label_x)  # 35
        n_y = len(label_y)  # 99

        # 创建 35×99、全为 0 的 DataFrame
        df = pd.DataFrame(
            np.zeros((n_x, n_y), dtype=float),  # 用 numpy 生成全 0 矩阵
            index=label_x,  # 行名
            columns=label_y  # 列名
        )

        for position in label_x:
            df.at[position, position]=0.2
            neighbor6, neighbor2 = get_neighbor(position)
            for n6 in neighbor6:
                df.at[position, n6] = 0.06
            for n2 in neighbor2:
                df.at[position, n2] = 0.02



        array = df.to_numpy()

        # 重复每行5次
        array_repeated = np.repeat(array, repeats=5, axis=0)

        new_index = []
        for idx in df.index:
            for k in [(0, 0),(1, 0),(-1, 0),(0, 1),(0, -1) ]:
                new_index.append((idx, k))

        df_expanded = pd.DataFrame(
            array_repeated,
            index=pd.MultiIndex.from_tuples(new_index, names=["original_position", "copy"]),
            columns=df.columns
        )

       # print(df_expanded.at[((0, 0), (0, 0)),(0, 0)])


        self.gps_matrix = df_expanded


    def microphones_matrix(self,mic_position): # 175x 3的5次方


        label_x = []

        for i in range(7):
            for j in range(5):
                label_x.append(((i, j), (0, 0)))
                label_x.append(((i, j), (1, 0)))
                label_x.append(((i, j), (-1, 0)))
                label_x.append(((i, j), (0, 1)))
                label_x.append(((i, j), (0, -1)))

        label_y = []

        for n1 in range(3):
            for n2 in range(3):
                for n3 in range(3):
                    for n4 in range(3):
                        for n5 in range(3):
                            label_y.append((n1, n2, n3, n4, n5))

        n_x = len(label_x)  # 175
        n_y = len(label_y)  # 3的5次方 243

        # 创建 175×243、全为 0 的 DataFrame
        df_mic = pd.DataFrame(
            np.zeros((n_x, n_y), dtype=float),  # 用 numpy 生成全 0 矩阵
            index=label_x,  # 行名
            columns=label_y  # 列名
        )

        tables = [  # tables[obs][region]  region: 0=III,1=II,2=I
            [0.8, 0, 0],  # obs=0  (silent)
            [0.1, 0.9, 0],  # obs=1  (quiet)
            [0.1, 0.1, 1],  # obs=2  (loud)
        ]

        for state in label_x:  # 175 行
            position, pre_action = state
            d2_list = get_distance(position, mic_position)  # 5 个 d²

            if pre_action == (0, 0):
                n_min, n_max = 0.5, 2.0
            else:
                n_min, n_max = 1.0, 10.0

            # ---------- 1) 切点 ----------
            cuts = {n_min, n_max}
            T_list = []  # 存每麦克风 (T1,T2)
            for d2 in d2_list:
                T1, T2 = d2 * 0.25, d2
                T1 = np.clip(T1, n_min, n_max)
                T2 = np.clip(T2, n_min, n_max)
                cuts.update([T1, T2])
                T_list.append((T1, T2))

            cuts = sorted(cuts)  # ≤12 个 → ≤11 段

            # ---------- 2) 243 列 ----------
            for vec in label_y:  # vec=(s1..s5)
                like = 0.0

                # ----- 3) ≤11 段 -----
                for k in range(1, len(cuts)):
                    left, right = cuts[k - 1], cuts[k]
                    seg_len = right - left
                    if seg_len == 0:
                        continue  # 跳过重复点

                    p_seg = 1.0
                    for m in range(5):  # 5 支麦克风
                        T1, T2 = T_list[m]
                        obs = vec[m]

                        # 判区间：III / II / I
                        if left < T1:
                            region = 0  # III
                        elif left < T2:
                            region = 1  # II
                        else:
                            region = 2  # I

                        p_seg *= tables[obs][region]
                        if p_seg == 0.0:
                            break  # 剪枝

                    like += p_seg * seg_len  # 累加该段贡献

                df_mic.at[state, vec] = like / (n_max - n_min)

        row_sums = df_mic.sum(axis=1)

        # df_mic.to_csv("micphones.csv")

        self.microphones_matrix = df_mic

                # for state in label_x: #这是肯定第一步，遍历所有状态，后续计算肯定都是根据当前状态计算的
        #
        #     position = state[0]
        #     pre_action = state[1]
        #
        #     sensor_distance = get_distance(position,mic_position) # 五个传感器到postion位置的平方，也就是d^2
        #
        #     if pre_action == (0,0):
        #
        #         min = 0.5
        #         max = 2
        #     else:
        #         min = 1
        #         max = 10
        #
        #     sensor_distance = get_distance(position, mic_position)
        #
        #     points = [min, max]
        #
        #     p_mic_points = []
        #
        #     for d2 in sensor_distance:
        #         point1 = d2 * 0.25
        #         point2 = d2
        #
        #         point1 = np.clip(point1, min, max)
        #         point2 = np.clip(point2, min, max)
        #
        #         p_mic_points.append((point1, point2))
        #
        #         points.append(point1)
        #         points.append(point2)
        #
        #     points=list(set(points))
        #
        #     points = sorted(points)  # 排序
        #
        #     tables = [[0.8,0,0],[0.1,0.9,0],[0.1,0.1,1]]
        #
        #
        #
        #     #每一个状态都会给一个范围内的噪声，根据这个相同的噪声来计算麦克风的联合概率
        #
        #     for vec in label_y:
        #
        #
        #         p = 1
        #
        #         for i in range(1, len(points)):  # 最多12个点，遍历线段
        #             c0 = points[i]  # 端点
        #
        #             for j in range(len(mic_position)): # 遍历麦克风
        #
        #                 p_mic_point = p_mic_points[j]
        #
        #                 t = vec[j]
        #                 table = tables[t]
        #
        #
        #                 if c0 < p_mic_point[0]:
        #                     p=p*table[0]
        #                 elif c0 < p_mic_point[1]:
        #
        #                     p=p*table[1]
        #                 else:
        #
        #                     p=p*table[2]
        #
        #













        # for state in label_x:
        #     position = state[0]
        #     pre_action = state[1]
        #
        #     sensor_distance = get_distance(position,mic_position) # 五个传感器到postion位置的平方，也就是d^2
        #
        #     if pre_action == (0,0):
        #
        #         min = 0.5
        #         max = 2
        #     else:
        #         min = 1
        #         max = 10
        #
        #     p_all_sensors = []
        #
        #     for d2 in sensor_distance:
        #         p = cal_P(d2, min, max)  # 返回了一个列表，sensor_n的三个不同取值
        #         p_all_sensors.append(p)
        #
        #     ps1, ps2, ps3, ps4, ps5 = p_all_sensors
        #
        #     for s1 in range(3):
        #         for s2 in range(3):
        #             for s3 in range(3):
        #                 for s4 in range(3):
        #                     for s5 in range(3):
        #                         colum = (s1,s2,s3,s4,s5)
        #                         final_ps = ps1[s1]*ps2[s2]*ps3[s3]*ps4[s4]*ps5[s5]
        #                         df_mic.at[state,colum] = final_ps

        row_sums = df_mic.sum(axis=1)

        #df_mic.to_csv("micphones.csv")

        self.microphones_matrix = df_mic





#
#
# a = ObservationMatrix()
# a.gps_matrix()
# a.microphones_matrix(mic_position=[(2,0),(5,1),(2,4),(6,4),(1,2)])
#






