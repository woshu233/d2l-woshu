import collections
import re
from d2l import torch as d2l

d2l.DATA_HUB['time_machine'] = (d2l.DATA_URL + 'timemachine.txt', '090b5e7e70c295757f55df93cb0a180b9691891a')


def read_time_machine():
    with open(d2l.download('time_machine'), 'r') as f:
        lines = f.readlines()
    # 把每行文本中所有非英文字母替换为空格，去掉首尾空格，并全部转换成小写。
    return [re.sub('[^A-Za-z]+', ' ', line).strip().lower() for line in lines]

lines = read_time_machine()
print(f'文本总行数：{len(lines)}')
print(lines[0], '\n')
print(lines[50])

def tokenize(lines, token='word'):
    if token == 'word':
        return [line.split() for line in lines]
    elif token == 'char':
        return [list(line) for line in lines]
    else:
        print('error')


tokens = tokenize(lines)
for i in range(11):
    print(tokens[i])


def count_corpus(tokens):
    if len(tokens) == 0 or isinstance(tokens[0], list):
        # 展平为列表
        tokens = [token for line in tokens for token in line]
    return collections.Counter(tokens)


class Vocab:
    def __init__(self, tokens=None, min_freq=0, reserved_tokens=None):
        if tokens is None:
            tokens = []
        if reserved_tokens is None:
            reserved_tokens = []
        #按出现频率排序
        counter = count_corpus(tokens)
        self._token_freqs = sorted(counter.items(), key=lambda x: x[1], reverse=True)
        # 将词频统计结果按按元组的第二个元素（频率）从高到低排序
        #未知词元索引为0
        self.unk = 0
        self.idx_to_token = ['<unk>']+ reserved_tokens
        self.token_to_idx = {token:idx
                             for idx, token in enumerate(self.idx_to_token)}
        for token, freq in  self._token_freqs:
            if freq < min_freq:
                break
            if token not in self.token_to_idx:
                self.idx_to_token.append(token)
                self.token_to_idx[token] = len(self.idx_to_token) -1

    def __len__(self):
        return len(self.idx_to_token)

    def __getitem__(self, tokens): # 给一个token，返回index
        if not isinstance(tokens, (list,tuple)):
            return self.token_to_idx.get(tokens,0)
        return [self.__getitem__(token) for token in tokens]

    def to_tokens(self,indices): # 给一个从零开始的index，返回token
        if not isinstance(indices, (list,tuple)):
            return self.idx_to_token[indices]
        return [self.idx_to_token[index] for index in indices]
    @property
    def token_freqs(self):
        return self._token_freqs


vocab = Vocab(tokens)
print(list(vocab.token_to_idx.items())[:25])

#将每个文本行转换为数字索引列表

for i in [0,10]:
    print('文本：',tokens[i])
    print('索引：',vocab[tokens[i]])

def load_corpus_time_machine(max_tokens=-1):
    """返回数据集的词元索引列表和词表"""
    lines = read_time_machine()
    tokens = tokenize(lines, token='char') #为了简化训练，我们逐字符词元化，而非单词
    vocab = Vocab(tokens)


    corpus = [vocab[tokens] for line in tokens for tokens in line] #得到一长串整数
    if max_tokens > 0:
        corpus = corpus[:max_tokens]
    return corpus, vocab

corpus, vocab = load_corpus_time_machine()
print(len(corpus),len(vocab))