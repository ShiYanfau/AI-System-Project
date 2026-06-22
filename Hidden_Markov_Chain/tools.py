
import numpy as np

def debug_test(dict):

    f_175 = np.zeros((1, 175))
    before_start_p = dict['before-start-position']
    start_p = dict['start-position']
    start_p_tuple = tuple(start_p)

    pre_action = (start_p[0] - before_start_p[0], start_p[1] - before_start_p[1])

    state = (start_p_tuple, pre_action)

    f_175 = np.zeros((1, 175))

    # 给state找位置
    label = []
    index = 0

    for i in range(7):
        for j in range(5):
            label.append(((i, j), (0, 0)))
            label.append(((i, j), (1, 0)))
            label.append(((i, j), (-1, 0)))
            label.append(((i, j), (0, 1)))
            label.append(((i, j), (0, -1)))

    for i in range(175):
        if label[i] == state:
            index = i

    f_175[0, index] = 1


    return f_175 # 这个返回的时候已经是t=0的位置了



def visualisation(f_35):


    f_35 = f_35.reshape((5, 7), order='F')
    print()


def state_175to35(f_175):
    f_1d = f_175.flatten()

    # reshape成 (35,5)，每行是5个
    f_groups = f_1d.reshape(35, 5)

    # 对每行求和
    f_35 = f_groups.sum(axis=1)
    s = np.sum(f_35)

    # print(f_35)

    return f_35


def num2position(index):  # 把index变成position

    position = None

    n = 0

    for i in range(7):
        for j in range(5):

            if n == index:
                position = (i, j)
            n = n + 1

    return position


def check_gps_o(o):
    vec = o[::5]
    visualisation(vec)


   # print()
