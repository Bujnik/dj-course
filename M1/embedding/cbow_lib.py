"""
Shared library for CBOW training and inference.

This module provides reusable functions for:
- Loading tokenizers and corpora
- Tokenization
- Training CBOW models
- Saving/loading models
- Computing similarity queries
"""

import json
import os
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from tokenizers import Tokenizer
from gensim.models import Word2Vec
import logging

logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)


def discover_tokenizers(tokenizers_dir: Path) -> Dict[str, Path]:
    """
    Auto-discover tokenizer JSON files in the tokenizers directory.
    
    Args:
        tokenizers_dir: Path to directory containing tokenizer JSON files
        
    Returns:
        Dictionary mapping tokenizer names (without .json) to their paths
    """
    tokenizers = {}
    if not tokenizers_dir.exists():
        return tokenizers
    
    for json_file in tokenizers_dir.glob("*.json"):
        name = json_file.stem  # filename without .json
        tokenizers[name] = json_file
    
    return tokenizers


def load_tokenizer(tokenizer_path_or_name: str, tokenizers_dir: Optional[Path] = None) -> Tokenizer:
    """
    Load a tokenizer from a path or by name.
    
    Args:
        tokenizer_path_or_name: Either a full path to a tokenizer JSON file,
                                or a tokenizer name (will be looked up in tokenizers_dir)
        tokenizers_dir: Directory to search for tokenizers if name is provided.
                        Defaults to ../tokenizer/tokenizers/
    
    Returns:
        Loaded Tokenizer instance
    """
    tokenizer_path = Path(tokenizer_path_or_name)
    
    # If it's not an absolute path and doesn't exist, try to find it by name
    if not tokenizer_path.is_absolute() and not tokenizer_path.exists():
        if tokenizers_dir is None:
            # Default to ../tokenizer/tokenizers/ relative to this file
            script_dir = Path(__file__).parent
            tokenizers_dir = script_dir.parent / "tokenizer" / "tokenizers"
        
        tokenizers = discover_tokenizers(tokenizers_dir)
        if tokenizer_path_or_name in tokenizers:
            tokenizer_path = tokenizers[tokenizer_path_or_name]
        else:
            # Try with .json extension
            if f"{tokenizer_path_or_name}.json" in [p.name for p in tokenizers_dir.glob("*.json")]:
                tokenizer_path = tokenizers_dir / f"{tokenizer_path_or_name}.json"
            else:
                raise FileNotFoundError(
                    f"Tokenizer '{tokenizer_path_or_name}' not found. "
                    f"Available tokenizers: {list(tokenizers.keys())}"
                )
    
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")
    
    return Tokenizer.from_file(str(tokenizer_path))


def load_corpora(corpus_paths: List[str]) -> List[str]:
    """
    Load and aggregate raw sentences from corpus files.
    
    Args:
        corpus_paths: List of paths to corpus text files
        
    Returns:
        List of sentences (lines) from all corpus files
    """
    raw_sentences = []
    
    for corpus_path in corpus_paths:
        path = Path(corpus_path)
        if not path.is_absolute():
            # Try relative to embedding directory
            script_dir = Path(__file__).parent
            path = script_dir / corpus_path
        
        if not path.exists():
            # Try with ../ prefix
            script_dir = Path(__file__).parent
            path = script_dir.parent / corpus_path
        
        if not path.exists():
            logging.warning(f"Corpus file not found: {corpus_path}. Skipping.")
            continue
        
        try:
            with open(path, 'r', encoding='utf-8') as f:
                lines = [line.strip() for line in f if line.strip()]
                raw_sentences.extend(lines)
        except Exception as e:
            logging.warning(f"Error reading corpus file '{path}': {e}. Skipping.")
            continue
    
    if not raw_sentences:
        raise ValueError("No sentences loaded from corpus files. Check file paths.")
    
    return raw_sentences


def tokenize_to_ids(tokenizer: Tokenizer, sentences: List[str]) -> List[List[int]]:
    """
    Tokenize sentences to token IDs.
    
    Args:
        tokenizer: Tokenizer instance
        sentences: List of raw sentence strings
        
    Returns:
        List of lists of token IDs
    """
    encodings = tokenizer.encode_batch(sentences)
    return [encoding.ids for encoding in encodings]


def tokenize_to_tokens(tokenizer: Tokenizer, sentences: List[str]) -> List[List[str]]:
    """
    Tokenize sentences to token strings.
    
    Args:
        tokenizer: Tokenizer instance
        sentences: List of raw sentence strings
        
    Returns:
        List of lists of token strings
    """
    encodings = tokenizer.encode_batch(sentences)
    return [encoding.tokens for encoding in encodings]


def train_cbow(
    tokenized_sentences: List[List[str]],
    vector_size: int = 20,
    window: int = 6,
    min_count: int = 2,
    workers: int = 4,
    epochs: int = 20,
    sample: float = 1e-2,
    seed: int = 42,
    max_tokens: Optional[int] = None
) -> Word2Vec:
    """
    Train a CBOW Word2Vec model.
    
    Args:
        tokenized_sentences: List of tokenized sentences (list of token strings)
        vector_size: Dimension of embedding vectors
        window: Context window size
        min_count: Minimum token frequency to include in vocabulary
        workers: Number of worker threads
        epochs: Number of training epochs
        sample: Subsampling rate
        seed: Random seed for reproducibility
        max_tokens: Optional limit on number of tokens to process (for quick tests)
        
    Returns:
        Trained Word2Vec model
    """
    # Limit tokens if requested
    if max_tokens is not None:
        total_tokens = sum(len(s) for s in tokenized_sentences)
        if total_tokens > max_tokens:
            # Truncate sentences to fit within max_tokens
            truncated = []
            token_count = 0
            for sent in tokenized_sentences:
                if token_count + len(sent) <= max_tokens:
                    truncated.append(sent)
                    token_count += len(sent)
                else:
                    remaining = max_tokens - token_count
                    if remaining > 0:
                        truncated.append(sent[:remaining])
                    break
            tokenized_sentences = truncated
    
    # Set random seeds for reproducibility
    import random
    random.seed(seed)
    np.random.seed(seed)
    
    model = Word2Vec(
        sentences=tokenized_sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        sg=0,  # 0 = CBOW, 1 = Skip-gram
        epochs=epochs,
        sample=sample,
        seed=seed
    )
    
    return model


def save_model(
    model: Word2Vec,
    tokenizer_path: str,
    corpus_paths: List[str],
    output_dir: Path,
    hyperparams: Dict[str, Any],
    vocab_size: int
) -> Path:
    """
    Save a trained CBOW model and metadata.
    
    Args:
        model: Trained Word2Vec model
        tokenizer_path: Path or name of tokenizer used
        corpus_paths: List of corpus file paths used
        output_dir: Directory to save model artifacts
        hyperparams: Dictionary of hyperparameters used
        vocab_size: Vocabulary size
        
    Returns:
        Path to the saved model directory
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save gensim model
    model_path = output_dir / "model.model"
    model.save(str(model_path))
    
    # Save embedding matrix as numpy array
    embedding_matrix = np.array(model.wv.vectors, dtype=np.float32)
    np.save(output_dir / "model.npy", embedding_matrix)
    
    # Save token-to-index mapping
    token_to_index = {token: model.wv.get_index(token) for token in model.wv.index_to_key}
    with open(output_dir / "token_to_index.json", "w", encoding="utf-8") as f:
        json.dump(token_to_index, f, ensure_ascii=False, indent=2)
    
    # Save metadata
    metadata = {
        "tokenizer": tokenizer_path,
        "corpus_paths": [str(p) for p in corpus_paths],
        "hyperparams": hyperparams,
        "vocab_size": vocab_size,
        "embedding_dim": embedding_matrix.shape[1],
        "num_vectors": embedding_matrix.shape[0]
    }
    
    with open(output_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    return output_dir


def load_model(model_dir: Path) -> Tuple[Word2Vec, Dict[str, Any], Tokenizer]:
    """
    Load a saved CBOW model, metadata, and tokenizer.
    
    Args:
        model_dir: Directory containing saved model artifacts
        
    Returns:
        Tuple of (model, metadata dict, tokenizer)
    """
    # Load metadata
    with open(model_dir / "meta.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    
    # Load model
    model_path = model_dir / "model.model"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    model = Word2Vec.load(str(model_path))
    
    # Load tokenizer
    tokenizer_path = metadata["tokenizer"]
    script_dir = Path(__file__).parent
    tokenizers_dir = script_dir.parent / "tokenizer" / "tokenizers"
    tokenizer = load_tokenizer(tokenizer_path, tokenizers_dir)
    
    return model, metadata, tokenizer


def get_word_vector(tokenizer: Tokenizer, model: Word2Vec, word: str) -> Optional[np.ndarray]:
    """
    Get embedding vector for a word by averaging token vectors.
    
    Args:
        tokenizer: Tokenizer instance
        model: Trained Word2Vec model
        word: Word string to encode
        
    Returns:
        Averaged embedding vector, or None if word cannot be encoded
    """
    # Tokenize the word (add spaces to handle BPE properly)
    encoding = tokenizer.encode(" " + word + " ")
    word_tokens = [t.strip() for t in encoding.tokens if t.strip()]
    
    # Remove special tokens
    special_tokens = ['[CLS]', '<s>', '</s>', '[SEP]', '[PAD]', '[MASK]']
    word_tokens = [t for t in word_tokens if t not in special_tokens]
    
    if not word_tokens:
        return None
    
    # Collect vectors for each token
    valid_vectors = []
    for token in word_tokens:
        if token in model.wv:
            valid_vectors.append(model.wv[token])
    
    if not valid_vectors:
        return None
    
    # Average the vectors
    word_vector = np.mean(valid_vectors, axis=0)
    return word_vector


def most_similar(
    model: Word2Vec,
    tokenizer: Tokenizer,
    query: str,
    topk: int = 10,
    exclude_self: bool = True
) -> List[Tuple[str, float]]:
    """
    Find most similar tokens to a query word or combination of words.
    
    Args:
        model: Trained Word2Vec model
        tokenizer: Tokenizer instance
        query: Query string (single word or comma-separated words like "dziecko,kobieta")
        topk: Number of top results to return
        exclude_self: Whether to exclude exact query tokens from results
        
    Returns:
        List of (token, similarity_score) tuples
    """
    # Handle combination queries
    if ',' in query:
        words = [w.strip() for w in query.split(',')]
        vectors = []
        for word in words:
            vec = get_word_vector(tokenizer, model, word)
            if vec is not None:
                vectors.append(vec)
        
        if not vectors:
            return []
        
        query_vector = np.mean(vectors, axis=0)
    else:
        query_vector = get_word_vector(tokenizer, model, query)
        if query_vector is None:
            return []
    
    # Find most similar tokens
    similar = model.wv.most_similar(positive=[query_vector], topn=topk + 100)  # Get extra to filter
    
    # Filter out query tokens if exclude_self
    if exclude_self:
        # Get tokens that make up the query
        query_tokens = set()
        if ',' in query:
            words = [w.strip() for w in query.split(',')]
        else:
            words = [query]
        
        for word in words:
            encoding = tokenizer.encode(" " + word + " ")
            for token in encoding.tokens:
                token_clean = token.strip()
                if token_clean and token_clean not in ['[CLS]', '<s>', '</s>', '[SEP]']:
                    query_tokens.add(token_clean)
        
        filtered = [(token, sim) for token, sim in similar if token not in query_tokens]
        return filtered[:topk]
    
    return similar[:topk]


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.
    
    Args:
        vec1: First vector
        vec2: Second vector
        
    Returns:
        Cosine similarity score (between -1 and 1)
    """
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


def evaluate_pair_similarity(
    model: Word2Vec,
    tokenizer: Tokenizer,
    word1: str,
    word2: str
) -> Optional[float]:
    """
    Evaluate cosine similarity between two words.
    
    Args:
        model: Trained Word2Vec model
        tokenizer: Tokenizer instance
        word1: First word
        word2: Second word
        
    Returns:
        Cosine similarity score, or None if either word cannot be encoded
    """
    vec1 = get_word_vector(tokenizer, model, word1)
    vec2 = get_word_vector(tokenizer, model, word2)
    
    if vec1 is None or vec2 is None:
        return None
    
    return cosine_similarity(vec1, vec2)
