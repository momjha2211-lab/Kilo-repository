import random
import string

WORDS = [
    "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
    "hello", "world", "python", "torch", "model", "train", "generate",
    "data", "learn", "network", "layer", "weight", "bias", "loss",
    "gradient", "optimize", "predict", "sequence", "tensor", "device",
    "cat", "bat", "rat", "hat", "mat", "sat", "fat", "pat",
]

SENTENCE_STARTERS = [
    "the ", "a ", "hello ", "python ", "train ", "generate ",
]


def generate_sentences(n=2000, min_len=3, max_len=12, seed=42):
    random.seed(seed)
    sentences = []
    for _ in range(n):
        length = random.randint(min_len, max_len)
        words = random.choices(WORDS, k=length)
        starter = random.choice(SENTENCE_STARTERS)
        sentence = starter + " ".join(words) + "."
        sentences.append(sentence)
    return sentences


def save_sentences(sentences, path):
    with open(path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s + "\n")


def load_sentences(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]
