#!/usr/bin/env python3
"""
CBOW Training Script

Trains a CBOW embedding model on specified corpora using a tokenizer.

Usage:
    python train_cbow.py --tokenizer bielik-v3 --corpus ../korpus-wolnelektury/pan-tadeusz-ksiega-1.txt
    python train_cbow.py --tokenizer bielik-v3 --corpus ../korpus-wolnelektury/pan-tadeusz-ksiega-1.txt --corpus ../korpus-mini/fryderyk-chopin-wikipedia.txt --window 8 --embed-dim 50 --epochs 30
    python train_cbow.py --tokenizer bielik-v3 --corpus ../korpus-wolnelektury/pan-tadeusz-ksiega-1.txt --output-dir outputs/ --model-name my-model
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime
import json
import time

from cbow_lib import (
    load_tokenizer,
    load_corpora,
    tokenize_to_tokens,
    train_cbow,
    save_model
)


def generate_run_id(tokenizer_name: str, corpus_names: list, hyperparams: dict) -> str:
    """Generate a unique run ID based on configuration."""
    corpus_str = "_".join([Path(c).stem for c in corpus_names[:2]])  # Limit length
    if len(corpus_names) > 2:
        corpus_str += f"_+{len(corpus_names)-2}more"
    
    tokenizer_short = Path(tokenizer_name).stem if '/' in tokenizer_name else tokenizer_name
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    return f"cbow_{tokenizer_short}_{corpus_str}_{timestamp}"


def main():
    parser = argparse.ArgumentParser(
        description="Train a CBOW embedding model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="Tokenizer path or name (e.g., 'bielik-v3' or path to .json file)"
    )
    parser.add_argument(
        "--corpus",
        type=str,
        action="append",
        required=True,
        help="Path to corpus file (can be specified multiple times)"
    )
    
    # Output arguments
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for saved models"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional model name (default: auto-generated from config)"
    )
    
    # Hyperparameters
    parser.add_argument(
        "--window",
        type=int,
        default=6,
        help="Context window size"
    )
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=20,
        help="Embedding dimension"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (not used by gensim Word2Vec, kept for compatibility)"
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=2,
        help="Minimum token frequency to include in vocabulary"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional limit on number of tokens (for quick tests)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of worker threads"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    
    args = parser.parse_args()
    
    # Load tokenizer
    print(f"Loading tokenizer: {args.tokenizer}")
    try:
        tokenizer = load_tokenizer(args.tokenizer)
        print(f"✓ Tokenizer loaded successfully")
    except Exception as e:
        print(f"✗ Error loading tokenizer: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Load corpora
    print(f"Loading {len(args.corpus)} corpus file(s)...")
    try:
        raw_sentences = load_corpora(args.corpus)
        print(f"✓ Loaded {len(raw_sentences)} sentences")
    except Exception as e:
        print(f"✗ Error loading corpora: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Tokenize
    print(f"Tokenizing {len(raw_sentences)} sentences...")
    tokenized_sentences = tokenize_to_tokens(tokenizer, raw_sentences)
    total_tokens = sum(len(s) for s in tokenized_sentences)
    print(f"✓ Tokenized into {total_tokens} total tokens across {len(tokenized_sentences)} sentences")
    
    # Prepare hyperparameters
    hyperparams = {
        "vector_size": args.embed_dim,
        "window": args.window,
        "min_count": args.min_count,
        "epochs": args.epochs,
        "workers": args.workers,
        "seed": args.seed,
        "max_tokens": args.max_tokens
    }
    
    # Train model
    print("\n" + "="*60)
    print("Training CBOW model...")
    print("="*60)
    print(f"Hyperparameters:")
    for key, value in hyperparams.items():
        print(f"  {key}: {value}")
    print()
    
    start_time = time.time()
    try:
        model = train_cbow(
            tokenized_sentences,
            vector_size=args.embed_dim,
            window=args.window,
            min_count=args.min_count,
            workers=args.workers,
            epochs=args.epochs,
            seed=args.seed,
            max_tokens=args.max_tokens
        )
        training_time = time.time() - start_time
        print(f"✓ Training completed in {training_time:.2f} seconds")
    except Exception as e:
        print(f"✗ Error during training: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Get vocabulary size
    vocab_size = len(model.wv.index_to_key)
    print(f"✓ Vocabulary size: {vocab_size}")
    
    # Generate output directory
    output_base = Path(args.output_dir)
    if args.model_name:
        run_id = args.model_name
    else:
        run_id = generate_run_id(args.tokenizer, args.corpus, hyperparams)
    
    output_dir = output_base / run_id
    
    # Save model
    print(f"\nSaving model to: {output_dir}")
    try:
        save_model(
            model=model,
            tokenizer_path=args.tokenizer,
            corpus_paths=args.corpus,
            output_dir=output_dir,
            hyperparams=hyperparams,
            vocab_size=vocab_size
        )
        print(f"✓ Model saved successfully")
    except Exception as e:
        print(f"✗ Error saving model: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Print summary
    print("\n" + "="*60)
    print("Training Summary")
    print("="*60)
    print(f"Model directory: {output_dir}")
    print(f"Tokenizer: {args.tokenizer}")
    print(f"Corpora: {len(args.corpus)} file(s)")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Embedding dimension: {args.embed_dim}")
    print(f"Training time: {training_time:.2f} seconds")
    print("\nTo use this model for inference, run:")
    print(f"  python infer_cbow.py --model-dir {output_dir} --query <word>")


if __name__ == "__main__":
    main()
