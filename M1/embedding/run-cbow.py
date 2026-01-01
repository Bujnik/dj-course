"""
Backward-compatible CBOW training script.

This script maintains the original behavior but now uses the new cbow_lib functions.
For new projects, consider using train_cbow.py instead.

Usage:
    python run-cbow.py
"""

import numpy as np
import json
import logging
from gensim.models import Word2Vec
from tokenizers import Tokenizer
import os
import glob
# import z corpora (zakładam, że jest to plik pomocniczy)
from corpora import CORPORA_FILES # type: ignore 
from cbow_lib import load_tokenizer, load_corpora, tokenize_to_tokens, train_cbow

# Ustawienie logowania dla gensim
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

# --- KONFIGURACJA ŚCIEŻEK I PARAMETRÓW ---
# files = CORPORA_FILES["WOLNELEKTURY"]
# files = CORPORA_FILES["PAN_TADEUSZ"]
files = CORPORA_FILES["ALL"]

TOKENIZER_FILE = "../tokenizer/tokenizers/custom_bpe_tokenizer.json"
# TOKENIZER_FILE = "../tokenizer/tokenizers/bielik-v1-tokenizer.json"
# TOKENIZER_FILE = "../tokenizer/tokenizers/bielik-v3-tokenizer.json"

OUTPUT_TENSOR_FILE = "embedding_tensor_cbow.npy"
OUTPUT_MAP_FILE = "embedding_token_to_index_map.json"
OUTPUT_MODEL_FILE = "embedding_word2vec_cbow_model.model"

# Parametry treningu Word2Vec (CBOW)
VECTOR_LENGTH = 20
WINDOW_SIZE = 6
MIN_COUNT = 2         
WORKERS = 4           
EPOCHS = 20          
SAMPLE_RATE = 1e-2
SG_MODE = 0 # 0 dla CBOW, 1 dla Skip-gram

try:
    print(f"Ładowanie tokenizera z pliku: {TOKENIZER_FILE}")
    tokenizer = load_tokenizer(TOKENIZER_FILE)
except FileNotFoundError:
    print(f"BŁĄD: Nie znaleziono pliku '{TOKENIZER_FILE}'. Upewnij się, że plik istnieje.")
    raise

# loading r& aggregating aw sentences from files
def aggregate_raw_sentences(files):
    """Legacy function - now uses cbow_lib.load_corpora internally."""
    corpus_paths = [str(f) for f in files]
    return load_corpora(corpus_paths)

raw_sentences = aggregate_raw_sentences(files)

# Tokenizacja całej partii zdań przy użyciu tokenizera BPE
print(f"Tokenizacja {len(raw_sentences)} zdań...")
tokenized_sentences = tokenize_to_tokens(tokenizer, raw_sentences)
print(f"Przygotowano {len(tokenized_sentences)} sekwencji do treningu.")

# --- ETAP 2: Trening Word2Vec (CBOW) ---

print("\n--- Rozpoczynanie Treningu Word2Vec (CBOW) ---")
model = train_cbow(
    tokenized_sentences,
    vector_size=VECTOR_LENGTH,
    window=WINDOW_SIZE,
    min_count=MIN_COUNT,
    workers=WORKERS,
    epochs=EPOCHS,
    sample=SAMPLE_RATE,
    seed=42
)
print("Trening zakończony pomyślnie.")

# --- ETAP 3: Eksport i Zapis Wyników ---

# Eksport tensora embeddingowego
embedding_matrix_np = model.wv.vectors
embedding_matrix_tensor = np.array(embedding_matrix_np, dtype=np.float32)

print(f"\nKształt finalnego tensora: {embedding_matrix_tensor.shape} (Tokeny x Wymiar)")

# 1. Zapisanie tensora NumPy (.npy)
np.save(OUTPUT_TENSOR_FILE, embedding_matrix_tensor)
print(f"Tensor embeddingowy zapisany jako: '{OUTPUT_TENSOR_FILE}'.")

# 2. Zapisanie mapowania tokenów na indeksy
token_to_index = {token: model.wv.get_index(token) for token in model.wv.index_to_key}
with open(OUTPUT_MAP_FILE, "w", encoding="utf-8") as f:
    json.dump(token_to_index, f, ensure_ascii=False, indent=4)
print(f"Mapa tokenów do indeksów zapisana jako: '{OUTPUT_MAP_FILE}'.")

# 3. Zapisanie całego modelu gensim (opcjonalne, ale zalecane)
model.save(OUTPUT_MODEL_FILE)
print(f"Pełny model Word2Vec zapisany jako: '{OUTPUT_MODEL_FILE}'.")

# --- DODANA FUNKCJA: OBLICZANIE WEKTORA DLA CAŁEGO SŁOWA ---
# Now uses cbow_lib functions internally

from cbow_lib import get_word_vector, most_similar

def get_word_vector_and_similar(word: str, tokenizer: Tokenizer, model: Word2Vec, topn: int = 20):
    """
    Legacy function - now uses cbow_lib.get_word_vector and most_similar internally.
    """
    word_vector = get_word_vector(tokenizer, model, word)
    
    if word_vector is None:
        print(f"BŁĄD: Słowo '{word}' nie zostało przetworzone na wektory (sprawdź tokenizację).")
        return None, None
    
    # Find most similar tokens
    similar_words = most_similar(model, tokenizer, word, topk=topn, exclude_self=False)
    
    return word_vector, similar_words

# --- WERYFIKACJA UŻYCIA NOWEJ FUNKCJI ---

print("\n--- Weryfikacja: Szukanie podobieństw dla całych SŁÓW (uśrednianie wektorów tokenów) ---")

# Przykłady, które wcześniej mogły nie działać
words_to_test = ['wojsko', 'szlachta', 'choroba', 'król'] 

for word in words_to_test:
    word_vector, similar_tokens = get_word_vector_and_similar(word, tokenizer, model, topn=10)
    
    if word_vector is not None:
        print(f"\n10 tokenów najbardziej podobnych do SŁOWA '{word}' (uśrednione wektory tokenów {tokenizer.encode(word).tokens}):")
        # Wyświetlanie wektora (pierwsze 5 elementów)
        print(f"  > Wektor słowa (początek): {word_vector[:5]}...")
        for token, similarity in similar_tokens:
            print(f"  - {token}: {similarity:.4f}")

# --- WERYFIKACJA DLA WZORCA MATEMATYCZNEGO (Analogia wektorowa) ---

tokens_analogy = ['dziecko', 'kobieta']

# Używamy uśredniania wektorów dla tokenów
if tokens_analogy[0] in model.wv and tokens_analogy[1] in model.wv:
    similar_to_combined = model.wv.most_similar(
        positive=tokens_analogy,
        topn=10
    )

    print(f"\n10 tokenów najbardziej podobnych do kombinacji tokenów: {tokens_analogy}")
    for token, similarity in similar_to_combined:
        print(f"  - {token}: {similarity:.4f}")
else:
    print(f"\nOstrzeżenie: Co najmniej jeden z tokenów '{tokens_analogy}' nie znajduje się w słowniku. Pomięto analogię.")