from smoothing_classes import *
from config import error_correction
import numpy as np
import pandas as pd
from collections import defaultdict
import editdistance
from typing import List
import json
class SpellingCorrector:

    def __init__(self):
        self.correction_config = error_correction
        self.internal_ngram_name = self.correction_config['internal_ngram_best_config']['method_name']

        if self.internal_ngram_name == "NO_SMOOTH":
            self.internal_ngram = NoSmoothing()
        elif self.internal_ngram_name == "ADD_K":
            self.internal_ngram = AddK()
        elif self.internal_ngram_name == "STUPID_BACKOFF":
            self.internal_ngram = StupidBackoff()
        elif self.internal_ngram_name == "GOOD_TURING":
            self.internal_ngram = GoodTuring()
        elif self.internal_ngram_name == "INTERPOLATION":
            self.internal_ngram = Interpolation()
        elif self.internal_ngram_name == "KNESER_NEY":
            self.internal_ngram = KneserNey()

        self.internal_ngram.update_config(self.correction_config['internal_ngram_best_config'])
        self.vocab = set()
        # 
        self.vocab2 = set()
        self.error_model = defaultdict(lambda: 1e-5)  # Default small probability for unseen errors

    def text_to_json(self, file_path):
        self.vocab2 = {}

        with open(file_path, 'r', encoding='utf-8') as file:
            words = [line.strip() for line in file if line.strip()]
        
        self.vocab2 = {word: i for i, word in enumerate(words)}


    def fit(self, data: List[str]) -> None:
        """
        Fit the spelling corrector model to the data.
        :param data: The input data.
        """
        processed_data = self.internal_ngram.prepare_data_for_fitting(data, use_fixed=True)
        self.internal_ngram.fit(processed_data)
        
        # Extract vocabulary from training data
        for sentence in processed_data:
            self.vocab.update(sentence)

    def generate_candidates(self, word: str) -> List[str]:
        """
        Generate possible corrections for a misspelled word.
        :param word: The misspelled word.
        :return: A list of candidate corrections.
        """
        # return [w for w in self.vocab2 if editdistance.eval(word, w) <= 3]
        # return [w for w in self.vocab.union(self.vocab2) if editdistance.eval(word, w) <= 1]
        return [w for w in self.vocab if editdistance.eval(word, w) <= self.correction_config['max_edit_distance']]
        # return [w for w in self.vocab if editdistance.eval(word, w) <= 5]

    def correct(self, texts: List[List[str]]) -> List[str]:

        self.text_to_json("words_list.txt")

        corrected_texts = [] 
        # itr = 0
        for text in texts:
            # itr += 1
            merged_text = []
            temp_word = ""

            for token in text.split():
                if len(token) == 1:
                    temp_word += token
                else:
                    if temp_word:
                        merged_text.append(temp_word)
                        temp_word = ""
                    merged_text.append(token)

            if temp_word:
                merged_text.append(temp_word)
            
            corrected_text = [] 
            i = 0
            while i < len(merged_text):
                word = merged_text[i]
                if word in self.vocab.union(self.vocab2):
                    corrected_text.append(word)
                else:
                    # print("out of vocab")
                    # print(token)
                    # Try merging with the next word if possible
                    if i < len(merged_text) - 1:
                        merged_word = word + merged_text[i + 1]
                        if merged_word in self.vocab.union(self.vocab2):
                            corrected_text.append(merged_word)
                            i += 1
                        else:
                            candidates = self.generate_candidates(word)
                            if candidates:
                                best_candidate = min(
                                    candidates, 
                                    key=lambda c: self.internal_ngram.perplexity(" ".join(corrected_text + [c] + merged_text[i+1:]))
                                )
                                corrected_text.append(best_candidate)
                            else:
                                corrected_text.append(word)  
                    else:
                        candidates = self.generate_candidates(word)
                        if candidates:
                            best_candidate = min(
                                candidates, 
                                key=lambda c: self.internal_ngram.perplexity(" ".join(corrected_text + [c] + merged_text[i+1:]))
                            )
                            corrected_text.append(best_candidate)
                        else:
                            corrected_text.append(word)  
                i += 1

            corrected_sentence = " ".join(corrected_text)  
            corrected_texts.append(corrected_sentence) 

            # print(f"Corrected: {corrected_sentence}")
            # print("\n---------------------------")

            # # 
            # if itr>5:
            #     print(itr)
            #     break

        return corrected_texts

