
ngram_config = {
    "n": 2, 
}

no_smoothing = {
    "method_name": "NO_SMOOTH",
}

add_k = {
    "method_name": "ADD_K",
    "k": 13,
}

stupid_backoff = {
    "method_name": "STUPID_BACKOFF",
    "alpha": 0.4,
}

good_turing = {
    "method_name": "GOOD_TURING",
}

interpolation = {
    "method_name": "INTERPOLATION",
    "lambdas": [0.1, 0.3, 0.6],
}

kneser_ney = {
    "method_name": "KNESER_NEY",
    "discount": 0.75,
}


error_correction = {
    "internal_ngram_best_config": {
        "method_name": "ADD_K",
    },
    "max_edit_distance": 1,
    # "error_probability": 0.05,
}

