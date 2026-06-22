


def load_data(path='wordlist.txt'):
    """读取单词文件，过滤不合格的单词，并返回字典（初始值为0）"""
    words_dict = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            word = line.strip()
            # 跳过空字符串
            if not word:
                continue
            # 跳过包含空格或连字符的
            if ' ' in word or '-' in word:
                continue
            # 跳过包含变音符号的（normalize后含有非ASCII字母）
            if any(ord(ch) > 127 for ch in word):
                continue
            words_dict[word.upper()] = 0   # 初始化为0
    return words_dict


def assign_probabilities(words_dict):
    """给含X和不含X的单词分别赋概率"""
    with_x = [w for w in words_dict if "X" in w]
    without_x = [w for w in words_dict if "X" not in w]

    n_with = len(with_x)
    n_without = len(without_x)


    if n_with == 0 or n_without == 0:
        m=1
    else:
        m = 0.5

    # 含X的单词，均匀分布
    for w in with_x:
        words_dict[w] = m / n_with if n_with > 0 else 0

    # 不含X的单词，均匀分布
    for w in without_x:
        words_dict[w] = m / n_without if n_without > 0 else 0

    return words_dict, n_with, n_without


def normalize_dict(d):
    """将字典的值归一化，使所有 value 之和为 1"""
    total = sum(d.values())
    if total == 0:
        return d  # 如果全是0，就直接返回原字典，避免除零
    return {k: v / total for k, v in d.items()}



# words_dict = load_data("wordlist.txt")
# prob_dict, with_x, without_x = assign_probabilities(words_dict)
#
# print("含X的单词数量:", with_x)
# print("不含X的单词数量:", without_x)
#
#     # 打印前10个结果检查
# print("示例:", list(prob_dict.items())[:10])














