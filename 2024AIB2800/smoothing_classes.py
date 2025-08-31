from ngram import NGramBase
from config import *
import numpy as np
import pandas as pd
from collections import defaultdict

class NoSmoothing(NGramBase):

    def __init__(self):

        super(NoSmoothing, self).__init__()
        self.update_config(no_smoothing)

    def probability(self, ngram):
        if ngram in self.ngram_counts:
            return self.ngram_counts[ngram] / self.context_counts.get(ngram[:-1], 1)
        else:
            return 1e-10

class AddK(NGramBase):

    def __init__(self):
        super(AddK, self).__init__()
        self.update_config(add_k)
        self.k = self.current_config['k']

    def probability(self, ngram: tuple) -> float:
        context = ngram[:-1]
        return (self.ngram_counts[ngram] + self.k) / (self.context_counts[context] + self.k * len(self.vocab))


class StupidBackoff(NGramBase):

    def __init__(self):
        super(StupidBackoff, self).__init__()
        self.update_config(stupid_backoff)
        self.alpha = self.current_config['alpha']

    def probability(self, ngram: tuple) -> float:
        if self.ngram_counts[ngram] > 0:
            return self.ngram_counts[ngram] / self.context_counts[ngram[:-1]]
        elif len(ngram) > 1:
            return self.alpha * self.probability(ngram[1:])
        else:
            return 1 / len(self.vocab)


class GoodTuring(NGramBase):

    def __init__(self):
        super(GoodTuring, self).__init__()
        self.update_config(good_turing)
        self.Nr = defaultdict(int)

    def fit(self, data):
        super().fit(data)
        for count in self.ngram_counts.values():
            self.Nr[count] += 1
    
    def probability(self, ngram: tuple) -> float:
        c = self.ngram_counts[ngram]
        if c == 0:
            return self.Nr[1] / sum(self.context_counts.values())
        elif (c + 1) in self.Nr:
            return ((c + 1) * self.Nr[c + 1]) / (self.Nr[c] * sum(self.context_counts.values()))
        else:
            return c / sum(self.context_counts.values())



class Interpolation(NGramBase):

    def __init__(self):
        super(Interpolation, self).__init__()
        self.update_config(interpolation)
        self.lambdas = self.current_config['lambdas']

    def probability(self, ngram):
        prob = 0
        for i in range(len(ngram)):
            context = ngram[:i]
            if self.context_counts.get(context, 0) == 0:
                continue
            prob += self.lambdas[i] * (self.ngram_counts.get(ngram, 0) / max(self.context_counts[context], 1))
        return max(prob, 1e-10)


class KneserNey(NGramBase):

    def __init__(self):
        super(KneserNey, self).__init__()
        self.update_config(kneser_ney)
        self.discount = self.current_config['discount']
        self.continuation_counts = defaultdict(int)
        self.backoff_probs = {}
       
    def fit(self, data):
        super().fit(data)

        for ngram in self.ngram_counts:
            if len(ngram) > 1:
                self.continuation_counts[(ngram[-1],)] += 1

        self.compute_backoff_probs()

    def compute_backoff_probs(self):
        for context in self.context_counts:
            unique_bigrams = len({ngram for ngram in self.ngram_counts if ngram[:-1] == context})
            self.backoff_probs[context] = unique_bigrams / max(1, self.context_counts[context])

    def probability(self, ngram):
        if len(ngram) < 2:
            return self.unigram_probs.get(ngram, 1e-10)

        context = ngram[:-1]
        word = ngram[-1]

        if context not in self.context_counts:
            return self.continuation_counts.get((word,), 0) / sum(self.continuation_counts.values()) + 1e-10

        discount = min(self.discount, self.ngram_counts.get(ngram, 0))
        continuation_prob = self.continuation_counts.get((word,), 0) / sum(self.continuation_counts.values())
        prob = max(self.ngram_counts.get(ngram, 0) - discount, 0) / self.context_counts[context]

        backoff_weight = self.backoff_probs.get(context, 0)
        prob += (self.discount / self.context_counts[context]) * backoff_weight * continuation_prob

        return max(prob, 1e-10)


if __name__=="__main__":
    ns = NoSmoothing()
    ns.method_name()
