import numpy as np
import pandas as pd
from typing import List
import re
from collections import defaultdict
from config import ngram_config


class NGramBase:
    def __init__(self):
        """
        Initialize basic n-gram configuration.
        :param n: The order of the n-gram (e.g., 2 for bigram, 3 for trigram).
        :param lowercase: Whether to convert text to lowercase.
        :param remove_punctuation: Whether to remove punctuation from text.
        """
        self.current_config = {}

        # change code beyond this point
        #
        self.n = ngram_config["n"]
        self.lowercase = True
        self.remove_punctuation = True
        self.vocab = set()
        self.ngram_counts = defaultdict(int)
        self.context_counts = defaultdict(int)


    def method_name(self) -> str:

        return f"Method Name: {self.current_config['method_name']}"

    def fit(self, data: List[List[str]]) -> None:
        """
        Fit the n-gram model to the data.
        :param data: The input data. Each sentence is a list of tokens.
        """
        for sentence in data:
            for i in range(len(sentence) - self.n + 1):
                ngram = tuple(sentence[i:i + self.n])
                context = tuple(sentence[i:i + self.n - 1])
                self.ngram_counts[ngram] += 1
                self.context_counts[context] += 1
                self.vocab.update(ngram)
        # raise NotImplementedError


    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize the input text.
        :param text: The input text.
        :return: The list of tokens.
        """
        return text.split()
        # raise NotImplementedError

    def prepare_data_for_fitting(self, data: List[str], use_fixed = False) -> List[List[str]]:
        """
        Prepare data for fitting.
        :param data: The input data.
        :return: The prepared data.
        """
        processed = []
        if not use_fixed:
            for text in data:
                processed.append(self.tokenize(self.preprocess(text)))
        else:
            for text in data:
                processed.append(self.fixed_tokenize(self.fixed_preprocess(text)))

        return processed

    def update_config(self, config) -> None:
        """
        Override the current configuration. You can use this method to update
        the config if required
        :param config: The new configuration.
        """
        self.current_config = config

    def preprocess(self, text: str) -> str:
        """
        Preprocess text before n-gram extraction.
        :param text: The input text.
        :return: The preprocessed text.
        """
        if self.lowercase:
            text = text.lower()
        if self.remove_punctuation:
            text = re.sub(r"'", "", text)
            text = re.sub(r'[^\w\s]', '', text)

        tokens = self.tokenize(text)
        padded_sentence = ["<s>"] * (self.n - 1) + tokens + ["</s>"]
        
        padded_text = " ".join(padded_sentence)
        return padded_text

    def fixed_preprocess(self, text: str) -> str:
        """
        Removes punctuation and converts text to lowercase.
        """
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        return text

    def fixed_tokenize(self, text: str) -> List[str]:
        """
        Tokenizes the input text by splitting at spaces.
        """
        return text.split()


    def perplexity(self, text: str) -> float:
        """
        Compute the perplexity of the model given the text.
        :param text: The input text.
        :return: The perplexity of the model.
        """
        ngrams = [tuple(text[i:i + self.n]) for i in range(len(text) - self.n + 1)]

        sum_of_log_probab = 0
        e = 1e-8

        for ngram in ngrams:
            prob = self.probability(ngram)
            smoothed_prob = max(prob, e)
            sum_of_log_probab += np.log(smoothed_prob)

        avg_log_probab = sum_of_log_probab / len(ngrams)  # perplexity = perplexity of avg log prob of all ngrams
        return np.exp(-avg_log_probab)

    def probability(self, ngram: tuple) -> float:
        context = ngram[:-1]
        if self.context_counts[context] == 0:
            return 1e-5
        return self.ngram_counts[ngram] / self.context_counts[context]


# def load_training_datasets(raw_training_texts, paths: List[str] = ['./data/train1.txt', './data/train2.txt']) -> None:
#         for file in paths:
#             with open(file, 'r') as f:
#                 lines = f.readlines()
#             for line in lines:
#                 raw_training_texts.append(line)

# if __name__ == "__main__":

# # Train Load
#     tester_ngram = NGramBase()
#     test_sentence = "This, is a ;test sentence."


#     raw_training_texts = []
#     training_paths = ['../data/train1.txt', '../data/train2.txt']
#     load_training_datasets(raw_training_texts, training_paths)

#     prepared_data = tester_ngram.prepare_data_for_fitting(raw_training_texts)
#     tester_ngram.fit(prepared_data)

#     print(f"Bigram Probability ('this', 'is'): {tester_ngram.probability(('this', 'is'))}")
#     print(f"Perplexity of test sentence: {tester_ngram.perplexity('this is a test sentence')}")
