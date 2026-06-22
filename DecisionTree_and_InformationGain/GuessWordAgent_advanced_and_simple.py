
import math
import numpy as np

from data_loader import load_data,assign_probabilities,normalize_dict

from collections import defaultdict

class GuessWordAgent(object):
    def __init__(self,advanced):

        self.advanced = advanced  # 高级情况
        #self.advanced = True

        self.word_dict = load_data() # 读取所有单词变为dict，单词：概率
        self.word_dict, n_with_x, n_without_x = assign_probabilities(self.word_dict)  # 把先验知识加进去了
        self.letters = [chr(i) for i in range(65, 91)] # 字母表

        self.make_mask_table()  # 弄掩码表,一般只做一次

        self.first = True  #鉴别是否是第一次运行

        self.letter_not_in = {}  # 不存在的字母的集合

        self.last_feedback = None
        self.last_guess = ''
        self.fix_letter = {} # 被揭示过确定的字母，比如 ‘A’:[2], 已经被确定了位置，不会再出现新的掩码值了，所以在高级规则要遍历一遍这个




    def guess(self, dict): # 拿到字典之后开始猜测


        if self.advanced:

            print(1)


        self.current_feedback = dict['feedback']  # 找到当前的feedback
        self.all_guesses = dict['guesses']  # 所有的猜测

        if len(self.all_guesses) != 0:
            self.deal_guess()  # 处理一下猜测

        self.check_feedback() # 看一下feedback是否变化

        if self.first == True and self.advanced == False:   # 只有第一次做,且只在简单规则做
            self.get_word_length()  # 取词的长度,只做一次(简单情况下)，高级情况也是，因为高级情况拿到反馈会在之后过滤不合格的单词
            self.word_select_by_length()  # 根据词的长度更新word_dict和mask_table
            self.first = False



        self.make_letter_filter()  # 把最新的反馈的mask处理一下 ,感觉可以弄成反馈掩码表
        self.renew_word_dict()  # 根据反馈掩码表，更新总掩码表，更新一下词库和掩码表



        # self.make_letter_filter() # 把最新的反馈的mask处理一下 ,感觉可以弄成反馈掩码表
        # self.renew_word_dict()  # 根据反馈掩码表，更新总掩码表，更新一下词库和掩码表

        best_word,best_prob = self.get_best_word()  # 找到概率最大的单词及其概率

        if self.advanced:
            t = 0.35
        else:
            t = 0.5


        if best_prob >= t:

            return best_word


        self.calculate_entropy() # 计算当前的熵，好像可以把这个弄成通用的

        if self.advanced:
            best_letter = self.calculate_IG_advanced()
        else:
            best_letter = self.calculate_IG_simple()  # 计算IG，获取最好的返回

        return best_letter


    def check_feedback(self): # 检查一下feedback是否变化

        if self.current_feedback == self.last_feedback and len(self.all_guesses[-1]) == 1 : # 反馈没变化,且上一次的猜测是字母

            if self.advanced:
                if self.all_guesses[-1] in self.letter_mask.keys(): # 反馈没变化，且已经有字母被揭示了

                    self.fix_letter[self.all_guesses[-1]] = self.letter_mask[self.all_guesses[-1]] # 确定字母掩码字典的键值等于过滤器中的键值
                    self.letters.remove(self.all_guesses[-1]) # 把已经确定的，不再更新的从字母表中去掉

                else:  # 反馈没变化，且没有该字母被揭示
                    self.letter_not_in[self.all_guesses[-1]] = []  # 把上一个字母加进字典里，值是空列表

            else: # 简单规则，没变化就是没有这个字母
                self.letter_not_in[self.all_guesses[-1]] = []  # 把上一个字母加进字典里，值是空列表

            self.new_feedback = False

            print('feedback没有变化')

        else: # 反馈有变化
            self.new_feedback = True # 反馈有变化


            print('feedback变化')

        self.last_feedback = self.current_feedback # 新的feedback变成旧的feedback

        # if self.advanced and len(self.all_guesses[-1]) == 1 and self.new_feedback == False:
        #
        #     self.letter_not_in[self.all_guesses[-1]] = []

        print('feedback检查完成')

    def deal_guess(self):

        last_guess = self.all_guesses[-1]  # 取出来最后一个猜测

        if len(last_guess) > 1:

            self.word_dict.pop(last_guess,None)
            self.mask_table.pop(last_guess,None)

            print('上一次猜的词，已经从词库里去掉了')

        self.word_dict = normalize_dict(self.word_dict)  # 归一化概率

        self.last_guess = last_guess   # 弄成类变量

        print('处理完guess了')

    def get_word_length(self):

        self.word_lenth= len(self.current_feedback) # 单词的长度



    def word_select_by_length(self):

        for word in list(self.word_dict.keys()):  # 遍历单词，去除掉不满足feedback的单词

            if len(word) != self.word_lenth:  # 长度不满足
                self.word_dict.pop(word, None)  # 更安全
                self.mask_table.pop(word, None)

        self.word_dict = normalize_dict(self.word_dict)  # 归一化概率

        print()

    def make_mask_table(self): # 这是预先计算一个掩码表，这样后续查找就会更快。形式为  单词：（字母：掩码（十进制）） 没出现的字母也有键


        letters = set(self.letters)
        self.mask_table = {
            w: {L: [1 << i for i, c in enumerate(w) if c == L] for L in self.letters}
            for w in self.word_dict.keys()
        }

        print('掩码表计算完成')


    def make_letter_filter(self): # 把feedback弄成 字母：掩码

        masks = defaultdict(list)
        for i, ch in enumerate(self.current_feedback):
            if ch == '-':
                continue
            masks[ch].append(1 << i)  # 2**i

        self.letter_mask = {k: v for k, v in masks.items()}

        self.letter_mask.update(self.letter_not_in)  # 把存在和不存在的feedback整理在一起了

        print('反馈掩码处理完毕')




        # self.letter_mask = {ch: sum(vals) for ch, vals in masks.items()}

        #self.letter_mask = {i: ch for i, ch in enumerate(self.current_feedback) if ch != '-'} # 把字符串变为字典， 位置：字母



    def renew_word_dict(self):


        mask_filter = self.letter_mask  # {letter: [掩码值]}
        mask_table = self.mask_table  # {word: {letter: [掩码值]}}

        for word in list(self.word_dict.keys()):
            word_masks = mask_table.get(word, {})
            for letter, filt_list in mask_filter.items():
                word_list = word_masks.get(letter, [])

                # 规则：
                # 1. filter空 -> word必须也空
                # 2. filter非空 -> 集合必须相等
                if not filt_list:
                    if word_list:  # filter空但word里非空 -> 不满足
                        self.word_dict.pop(word, None)
                        self.mask_table.pop(word, None)
                        break
                else:
                    if self.advanced:

                        if not set(word_list) >= set(filt_list):
                            self.word_dict.pop(word, None)
                            self.mask_table.pop(word, None)
                            break


                    else:
                        if set(word_list) != set(filt_list):
                            self.word_dict.pop(word, None)
                            self.mask_table.pop(word, None)
                            break




        # 给这加一个似然,只考虑高级规则
        # 已经有了last_guess,也已经确认是字母了
        # 还有看一下确实是猜了字母后 这个字母出现了新的位置

        # 在高级规则下，且上一轮猜的是字母，且揭示了该字母的新位置

        if self.advanced == True and self.new_feedback == True and len(self.last_guess) == 1:
            for word in list(self.word_dict.keys()):
                for letter, filt_list in mask_filter.items():

                    if letter == self.last_guess:  # 过滤器中猜测的这个字母和上一次猜测的相同
                        word_masks = mask_table.get(word, {})
                        word_list = word_masks.get(letter, [])

                        n = len(filt_list)
                        m = len(word_list)
                        k = m - n + 1

                        self.word_dict[word] *= (1.0 / k)
                        break


        if self.advanced == True:  #过滤一下确定的键和值
            for word in list(self.word_dict.keys()):
                word_masks = mask_table.get(word, {})
                for letter, filt_list in self.fix_letter.items():
                    word_list = word_masks.get(letter, [])

                    if set(word_list) != set(filt_list):
                        self.word_dict.pop(word, None)
                        self.mask_table.pop(word, None)
                        break


            print()




        # 重新计算概率（同比例归一化）
        self.word_dict = normalize_dict(self.word_dict)


    def get_best_word(self):

        best_word, best_prob = max(self.word_dict.items(), key=lambda x: x[1])

        print('最大概率的单词为：', best_word,'对应的概率为：',best_prob)

        return best_word,best_prob


    def calculate_entropy(self): #计算当前的熵

        self.current_entropy = -sum(p * math.log2(p) for p in self.word_dict.values() if p > 0)


        print('当前熵计算完成')




    def calculate_IG_simple(self):

        max_h = 0
        best_letter = None

        for letter in self.letters: #先写简单规则，猜到字母就完全显露，或者不显露。根据掩码表分桶

            box = {} # 这是一个分桶的字典，形式为 掩码数值：概率


            # 每一个字母对应好几个桶

            for word,p in self.word_dict.items():

                mask_list = self.mask_table[word].get(letter, []) # 这是一个列表
                mask_value = np.sum(mask_list)  # 这是掩码的和

                box.setdefault(mask_value, 0) # 如果没有，设置新桶

                box[mask_value] += p  # 把概率加进桶

            h = -sum(p * math.log(p, 2) for p in box.values())  # 计算熵

            if h > max_h:
                max_h = h
                best_letter = letter

        self.letters.remove(best_letter) # 猜过的就不猜了

        print('信息熵计算成功')

        return best_letter

    def calculate_IG_advanced(self):

        max_h = -1.0
        best_letter = None
        prior_H = self.current_entropy  # 已经在外面算过

        for letter in self.letters:

            box = {}  # 分桶：精确模式
            bucket_words = defaultdict(dict)

            for word, p in self.word_dict.items():
                mask_list = self.mask_table[word].get(letter, [])
                mask_value = tuple(mask_list)  # 关键差异：用精确掩码作为桶键
                box.setdefault(mask_value, 0.0)
                box[mask_value] += p
                bucket_words[mask_value][word] = p

            expected = 0.0  # 期望后验熵
            for key, mass in box.items():
                if mass <= 0:
                    continue
                inv = 1.0 / mass
                post_H = -sum((q * inv) * math.log2(q * inv) for q in bucket_words[key].values() if q > 0)
                expected += mass * post_H

            h = prior_H - expected  # 用同名变量 h 表示 IG
            if h > max_h:
                max_h = h
                best_letter = letter

        # if best_letter in self.letters:
        #     self.letters.remove(best_letter)

        print('信息增益(高级)计算成功')
        return best_letter




















