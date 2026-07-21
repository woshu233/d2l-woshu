import random
import re

import torch
from d2l import torch as d2l

d2l.DATA_HUB['time_machine'] = (d2l.DATA_URL + 'timemachine.txt', '090b5e7e70c295757f55df93cb0a180b9691891a')
def read_time_machine():
    with open(d2l.download('time_machine'), 'r') as f:
        lines = f.readlines()
    return [re.sub('[^A-Za-z]+', ' ', line).strip().lower() for line in lines]

tokens = d2l.tokenize(read_time_machine())
corpus = [token for line in tokens for token in line]
vocab = d2l.Vocab(corpus)
print(vocab.token_freqs[:10])

freqs = [freq for token, freq in vocab.token_freqs]

bigram_tokens = [f"{a}_{b}" for a, b in zip(corpus[:-1], corpus[1:])]
bigram_vocab = d2l.Vocab(bigram_tokens)
bigram_freqs = [freq for token, freq in bigram_vocab.token_freqs]


trigram_tokens = [f"{a}_{b}_{c}" for a, b, c in zip(corpus[:-2], corpus[1:-1], corpus[2:])]
trigram_vocab = d2l.Vocab(trigram_tokens)
trigram_freqs =[freq for token, freq in trigram_vocab.token_freqs]


d2l.plot([freqs, bigram_freqs, trigram_freqs],xlabel='token:x', ylabel='freq: n(x)',xscale='log',yscale='log',legend=['unigram','bigram','trigram'])

d2l.plt.show()


