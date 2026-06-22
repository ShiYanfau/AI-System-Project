import numpy as np

import pandas as pd



def cal_transition_matrix():

    transition_matrix = np.zeros((175, 175))

    label = []

    for i in range(7):
        for j in range(5):
            label.append(((i, j), (0, 0)))
            label.append(((i, j), (1, 0)))
            label.append(((i, j), (-1, 0)))
            label.append(((i, j), (0, 1)))
            label.append(((i, j), (0, -1)))

    n = len(label)  # 175

    # 创建 175×175、全为 0 的 DataFrame，并把行列名都设成这 175 个标签
    df = pd.DataFrame(
        np.zeros((n, n), dtype=float),  # 用 numpy 生成全 0 矩阵
        index=label,  # 行名
        columns=label  # 列名
    )

    for element in label:

        position = element[0]
        pre_action = element[1]

        if element == ((6,3),(0,1)):
            print()

        if pre_action == (0, 0):  # 这个就是stay了

            df.at[element, element] = 0.5

            next_positions = check_position(position)

            num = len(next_positions)

            for pair in next_positions:
                new_position = pair[0]
                action = pair[1]

                column_label = (new_position, action)

                df.at[element, column_label] = 0.5 / num

        else:
            #df.at[element, element] = 0.2 #stay在原地 #就是这里出问题了，我得换一下脑子想想

            stay_p = (position,(0,0))

            df.at[element, stay_p] = 0.2

            same_dir_position = (position[0] + pre_action[0], position[1] + pre_action[1]) #相同动作的下一个位置
            column_label = (same_dir_position, pre_action)

            if isOUT(same_dir_position):  #前进的新格子在界外

                df.at[element, stay_p] += 0.6

            else:
                df.at[element, column_label] = 0.6 # 前进的方向的格子

            left_action = (pre_action[1],-pre_action[0])
            right_action = (-pre_action[1],pre_action[0]) # 方向检查了一下没有问题

            left_position = (position[0]+left_action[0], position[1]+left_action[1])
            right_position = (position[0]+right_action[0], position[1]+right_action[1])

            if isOUT(right_position):#向右拐，新位置在图外
                df.at[element, stay_p] += 0.1
                df.at[element,(left_position,left_action)] = 0.1  #应该是这里有问题，再验证一下左右
            elif isOUT(left_position):
                df.at[element, stay_p] += 0.1
                df.at[element,(right_position,right_action)] = 0.1
            else:
                df.at[element,(left_position,left_action)] = 0.1
                df.at[element,(right_position,right_action)] = 0.1

        #check_transition_matrix(df,element)

    transition_matrix = df.to_numpy()
    df.to_csv("transition.csv")



    #print(1)


    return transition_matrix


def isOUT(position):

    if position[0]<0 or position[0]>6 or position[1]<0 or position[1]>4:
        return True
    else:
        return False


def check_position(position):
    choice = []

    actions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    for action in actions:

        new_position = (position[0] + action[0], position[1] + action[1])

        position_x = new_position[0]
        position_y = new_position[1]

        if position_x < 0 or position_y < 0 or position_x > 6 or position_y > 4:

            continue
        else:
            choice.append((new_position, action))

    return choice


def check_transition_matrix(df, row_label): #按行打印，看看每一行的哪一列数值和列标是对的
    """
        检查DataFrame某一行非零的元素，返回形如：
        行标：列标，数值；列标，数值；
        """
    # 选取该行
    row = df.xs(row_label)
    # 找到不为0的列
    nonzero = row[row != 0]
    # 如果全是0
    if nonzero.empty:
        return f"{row_label}：无非零值"
    # 拼接
    parts = [f"{col},{val}" for col, val in nonzero.items()]

    dayinde = f"{row_label}：" + "；".join(parts) + "；"

    print(dayinde)




cal_transition_matrix()



