#!/usr/bin/env python3
"""
CBOW Inference Script

Loads a trained CBOW model and performs similarity queries.

Usage:
    python infer_cbow.py --model-dir outputs/cbow_bielik-v3_pan-tadeusz-ksiega-1_20240101-120000 --query król
    python infer_cbow.py --model-dir outputs/cbow_bielik-v3_pan-tadeusz-ksiega-1_20240101-120000 --query król --query "dziecko,kobieta" --topk 20
"""

import argparse
import sys
from pathlib import Path

from cbow_lib import load_model, most_similar, get_word_vector


def main():
    parser = argparse.ArgumentParser(
        description="Run similarity queries on a trained CBOW model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Directory containing saved model (with meta.json and model.model)"
    )
    parser.add_argument(
        "--query",
        type=str,
        action="append",
        required=True,
        help="Query word or comma-separated words (can be specified multiple times)"
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=10,
        help="Number of top similar tokens to return"
    )
    parser.add_argument(
        "--language",
        type=str,
        default="pl",
        help="Language for output formatting (not used currently)"
    )
    parser.add_argument(
        "--exclude-self",
        action="store_true",
        default=True,
        help="Exclude exact query tokens from results"
    )
    parser.add_argument(
        "--no-exclude-self",
        dest="exclude_self",
        action="store_false",
        help="Include exact query tokens in results"
    )
    
    args = parser.parse_args()
    
    # Load model
    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        print(f"✗ Error: Model directory not found: {model_dir}", file=sys.stderr)
        sys.exit(1)
    
    print(f"Loading model from: {model_dir}")
    try:
        model, metadata, tokenizer = load_model(model_dir)
        print(f"✓ Model loaded successfully")
        print(f"  Vocabulary size: {metadata['vocab_size']}")
        print(f"  Embedding dimension: {metadata['embedding_dim']}")
        print(f"  Tokenizer: {metadata['tokenizer']}")
    except Exception as e:
        print(f"✗ Error loading model: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Process queries
    print("\n" + "="*60)
    print("Similarity Queries")
    print("="*60)
    
    for query in args.query:
        print(f"\nQuery: '{query}'")
        print("-" * 60)
        
        # Get word vector for display
        if ',' in query:
            words = [w.strip() for w in query.split(',')]
            vectors = []
            for word in words:
                vec = get_word_vector(tokenizer, model, word)
                if vec is not None:
                    vectors.append(vec)
            
            if vectors:
                query_vector = sum(vectors) / len(vectors)
                print(f"Query vector (average of {len(words)} words): {query_vector[:5]}...")
        else:
            query_vector = get_word_vector(tokenizer, model, query)
            if query_vector is not None:
                print(f"Query vector: {query_vector[:5]}...")
        
        # Find most similar
        try:
            results = most_similar(
                model=model,
                tokenizer=tokenizer,
                query=query,
                topk=args.topk,
                exclude_self=args.exclude_self
            )
            
            if not results:
                print("⚠ No similar tokens found. The query may not be in the vocabulary.")
                continue
            
            # Display results
            print(f"\n{args.topk} tokenów najbardziej podobnych do '{query}':")
            for i, (token, similarity) in enumerate(results, 1):
                print(f"  {i:2d}. {token:30s} {similarity:7.4f}")
                
        except Exception as e:
            print(f"✗ Error processing query: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()
