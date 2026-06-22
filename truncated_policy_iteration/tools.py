
from collections import Counter
from itertools import product
import math

def classify_position(grid):
    positions = {
        'S': [], # 初始位置
        'G': [], # 黄金位置
        'P': [], # 陷阱位置
        'B': [], # 桥的位置
        ' ': [],  # 路的位置 可移动的位置
        'W': []  # wumpus的位置
    }

    for row_idx, row in enumerate(grid):
        for col_idx, cell in enumerate(row):
            if cell in positions:
                positions[cell].append((col_idx, row_idx))

    return positions


from collections import Counter
from functools import lru_cache

def _insert_top3(a, b, c, r):
    # 假设 a>=b>=c，插入新值 r，返回新的非增序三元组
    if r <= c:
        return (a, b, c)
    elif r <= b:
        return (a, b, r)
    elif r <= a:
        return (a, r, b)
    else:
        return (r, a, b)

@lru_cache(maxsize=None)
def best3_distribution_dp(k: int) -> Counter:
    # dp 映射: (a,b,c) -> 计数；初始为(0,0,0)
    dp = {(0, 0, 0): 1}
    for _ in range(k):
        ndp = {}
        for (a, b, c), cnt in dp.items():
            for r in range(1, 7):
                na, nb, nc = _insert_top3(a, b, c, r)
                ndp[(na, nb, nc)] = ndp.get((na, nb, nc), 0) + cnt
        dp = ndp
    # 把 (a,b,c) 映射为和 s=a+b+c 的分布
    dist = Counter()
    for (a, b, c), cnt in dp.items():
        dist[a + b + c] += cnt
    return dist

def cal_success_probability(k: int, threshold: int) -> float:
    dist = best3_distribution_dp(k)
    total = 6 ** k
    success = sum(v for s, v in dist.items() if s >= threshold)
    return success / total * 1.0



import numpy as np
import matplotlib.pyplot as plt

import numpy as np

import matplotlib
matplotlib.use('MacOSX')   # macOS 推荐；不行就试 'TkAgg' 或 'Qt5Agg'
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

def visualize_state_V(param, size: int = 14, fill: float = 0.0):
    """
    将索引为 (x, y) 的 Series/DataFrame('value') 转为 size×size 的 numpy 数组。
    左上角为原点：arr[y, x] = value。
    若坐标是 1..size，会自动转成 0..size-1。
    未出现的位置用 fill 填充（默认 0）。
    """
    # 取成 Series
    if isinstance(param, pd.DataFrame):
        if 'value' in param.columns:
            s = param['value']
        elif param.shape[1] == 1:
            s = param.iloc[:, 0]
        else:
            raise ValueError("DataFrame 需包含 'value' 列或仅有一列。")
    else:
        s = param  # 已是 Series

    arr = np.full((size, size), fill, dtype=float)

    # 拆分坐标
    idx = np.array(list(s.index))
    xs = idx[:, 0].astype(int)
    ys = idx[:, 1].astype(int)

    # 自动识别 1-based 坐标
    one_based = (xs.min() >= 1 and ys.min() >= 1) and (xs.max() <= size and ys.max() <= size)
    if one_based:
        xs -= 0
        ys -= 0

    # 填入数组（左上角为原点 -> arr[y, x]）
    vals = s.astype(float).to_numpy()
    for x, y, v in zip(xs, ys, vals):
        if 0 <= x < size and 0 <= y < size:
            arr[y, x] = v
        else:
            raise ValueError(f"坐标 ({x}, {y}) 超出 0..{size-1} 范围")

    return arr



import json

def save_request_info(request_info, filename="last_request_info.json"):
    info_dict = {
        "run_url": request_info.run_url,
        "action_number": request_info.action_number,
        "run_id": request_info.run_id
    }
    with open(filename, "w") as f:
        json.dump(info_dict, f)

def is_same_request_info(current_info, filename="last_request_info.json"):
    try:
        with open(filename, "r") as f:
            saved = json.load(f)
        return (
            saved["run_url"] == current_info.run_url and
            saved["action_number"] == current_info.action_number and
            saved["run_id"] == current_info.run_id
        )
    except FileNotFoundError:
        save_request_info(current_info)
        return False  # 文件不存在就认为不同



def check_direction():
    south = (0, 1)
    north = (0, -1)
    east = (1, 0)
    west = (-1, 0)


    actions = [south, north, east, west]

    for action in actions:
        left = (action[1], -action[0])  # 左转（顺时针公式反过来）
        right = (-action[1], action[0])

        print(action,'  ','左：',left,' 右:',right)



# ---- 供分配器复用的成功率查询（顶层函数，注意：没有 self）----
@lru_cache(None)
def _pB(k: int) -> float:         # 过桥：阈值12
    return float(cal_success_probability(k, 12))

@lru_cache(None)
def _pW(k: int) -> float:         # 打W：阈值13
    return float(cal_success_probability(k, 13))

# ---- 边际危害下降的贪心均衡分配 ----
def allocate_greedy(K: int = 12, nB: int = None, nW: int = None):
    if nB is None or nW is None:
        raise ValueError("allocate_greedy 需要 nB 和 nW。")
    assert K >= 0

    # 预热到“非零成功率”区间（这是关键修复）
    a = 0
    f = 0
    a_min = 2 if nB > 0 else 0   # 最少2颗敏捷才能 pB>0
    f_min = 3 if nW > 0 else 0   # 最少3颗战斗才能 pW>0

    # 尽可能先补到最小可行
    while a < a_min and (a + f) < K:
        a += 1
    while f < f_min and (a + f) < K:
        f += 1

    # 预计算危害度
    cB = [(-math.log(_pB(k)) if _pB(k) > 0 else float('inf')) for k in range(K + 1)]
    cW = [(-math.log(_pW(k)) if _pW(k) > 0 else float('inf')) for k in range(K + 1)]

    def margin_drop(c_list, k):
        x, y = c_list[k], c_list[k + 1]
        if math.isinf(x) and math.isinf(y):
            return 0.0
        return x - y

    # 贪心分配剩余骰子
    for _ in range(K - (a + f)):
        dB = margin_drop(cB, a) if a < K else -float('inf')
        dW = margin_drop(cW, f) if f < K else -float('inf')

        # 如果又遇到“都为0”的尴尬（极少见，阈值改变时可能），用“谁离非零更近”破平
        if dB == 0.0 and dW == 0.0:
            # 计算还差几颗到非零
            needB = 0 if _pB(a) > 0 else min((m for m in range(1, K - a + 1) if _pB(a + m) > 0), default=K - a + 1)
            needW = 0 if _pW(f) > 0 else min((m for m in range(1, K - f + 1) if _pW(f + m) > 0), default=K - f + 1)
            # 谁更近（若同距，谁出现更频繁）
            if (needB, -nB) <= (needW, -nW):
                a += 1
            else:
                f += 1
            continue

        if nB * dB >= nW * dW:
            a += 1
        else:
            f += 1
    return a, f



# tools.py
from typing import Callable, Any
import pandas as pd

# tools.py
def evaluate_start_value_once(
    allowed_states,
    start_state,
    gamma: float,
    initialize_policy,
    initialize_state_value,
    initialize_reward,
    initialize_transition,
    max_iters: int = 120,
    tol: float = 1e-6,
) -> float:
    policy = initialize_policy()
    V = initialize_state_value()
    R = initialize_reward()
    T = initialize_transition()

    # ✅ 关键1：如果 T 没返回，给出更清晰的错误（或让 A1/A2 解决它）
    if T is None:
        raise ValueError("initialize_transition() returned None. "
                         "Return a DataFrame or wrap it as: lambda: (self.initialize_transition() or self.transition_matrix)")

    # ✅ 关键2：只遍历 policy 的状态（去掉 exit/dead 等不在 policy 的）
    allowed = [s for s in allowed_states if s in policy.index]

    for _ in range(max_iters):
        delta = 0.0
        newV = V.copy()
        for s in allowed:
            pi_s = policy.loc[[s]].squeeze("index")  # s 一定在 policy.index
            v = 0.0
            for a, pi in pi_s.items():
                if pi == 0:
                    continue
                if (s, a) not in T.index:  # 保险：万一策略里出现了不在转移表的动作
                    continue
                p_trans = T.loc[[(s, a)]].squeeze("index")
                q = 0.0
                for s2, p in p_trans.items():
                    if p == 0:
                        continue
                    q += p * (R.at[s2, 'value'] + gamma * V.at[s2, 'value'])
                v += pi * q
            newV.at[s, 'value'] = v
            delta = max(delta, abs(v - V.at[s, 'value']))
        V = newV
        if delta < tol:
            break

    return float(V.at[start_state, 'value'])


def choose_allocation_by_value(
    K: int,
    set_allocation: Callable[[int, int], Any],
    eval_start_value: Callable[[], float],
) -> tuple[int, int, float]:
    """
    穷举 a=0..K（敏捷骰子），f=K-a（战斗骰子）
    - 每次调用 set_allocation(a,f)（你已有的 allocate_skill_points）
    - 再调用 eval_start_value()（上面的 evaluate_start_value_once 的包装）
    - 返回起点价值最大的 (a, f, best_value)
    """
    best_a, best_f, best_v = 0, K, float("-inf")
    for a in range(K + 1):
        f = K - a
        set_allocation(a, f)          # 这一步应写好 self.p_bridge/self.p_wumpus
        v = eval_start_value()        # 在当前分配下评估 V(start)
        if v > best_v:
            best_v = v
            best_a, best_f = a, f
    return best_a, best_f, best_v

#print(cal_success_probability(2,12))


