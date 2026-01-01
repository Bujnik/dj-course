#!/usr/bin/env python3
"""
CBOW Experiment Runner

Runs a grid of experiments across tokenizers, corpora, and hyperparameters,
then evaluates them on a fixed set of similarity pairs and queries.

Usage:
    python experiment_cbow.py
    python experiment_cbow.py --output-dir outputs/experiments
"""

import argparse
import json
import csv
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import time
from datetime import datetime

try:
    import matplotlib.pyplot as plt
    import matplotlib
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not available. Charts will be skipped.")

from cbow_lib import (
    discover_tokenizers,
    load_tokenizer,
    load_corpora,
    tokenize_to_tokens,
    train_cbow,
    save_model,
    load_model,
    evaluate_pair_similarity,
    most_similar
)


def convert_to_json_serializable(obj):
    """
    Recursively convert numpy types and other non-JSON-serializable types
    to native Python types.
    Compatible with both NumPy 1.x and 2.x.
    """
    import numpy as np
    
    # Check for numpy scalars using abstract base classes (compatible with NumPy 1.x and 2.x)
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_json_serializable(item) for item in obj]
    else:
        return obj


# Evaluation pairs (word pairs that should have high similarity)
EVALUATION_PAIRS = [
    ("król", "książę"),
    ("kobieta", "dziewczyna"),
    ("wojsko", "wojska"),
    ("szlachta", "arystokracja"),
]

# Combination queries (query words, expected word in top results)
COMBINATION_QUERIES = [
    (["dziecko", "kobieta"], "dziewczyna"),
    (["król", "książę"], "szlachta"),
]


def generate_comparison_charts(results: List[Dict[str, Any]], output_base: Path):
    """
    Generate comparison charts for tokenizers across different configurations.
    Groups results by corpus and compares tokenizer performance.
    """
    if not results:
        return
    
    # Filter successful results only
    successful_results = [r for r in results if r["status"] == "success" and r["metrics"].get("mean_pair_similarity") is not None]
    
    if not successful_results:
        print("  ⚠ No successful results with valid metrics to plot.")
        return
    
    # Group by corpus
    corpus_groups = {}
    for result in successful_results:
        corpus = result["corpus_label"]
        if corpus not in corpus_groups:
            corpus_groups[corpus] = []
        corpus_groups[corpus].append(result)
    
    # Create charts directory
    charts_dir = output_base / "charts"
    charts_dir.mkdir(exist_ok=True)
    
    # Chart 1: Mean similarity by tokenizer (grouped by corpus)
    fig, axes = plt.subplots(len(corpus_groups), 1, figsize=(14, 5 * len(corpus_groups)))
    if len(corpus_groups) == 1:
        axes = [axes]
    
    for idx, (corpus, corpus_results) in enumerate(corpus_groups.items()):
        ax = axes[idx]
        
        # Group by tokenizer
        tokenizer_data = {}
        for result in corpus_results:
            tok = result["tokenizer"]
            if tok not in tokenizer_data:
                tokenizer_data[tok] = []
            tokenizer_data[tok].append(result["metrics"]["mean_pair_similarity"])
        
        # Calculate means per tokenizer
        tokenizer_means = {tok: sum(vals) / len(vals) for tok, vals in tokenizer_data.items()}
        
        # Sort by mean similarity
        sorted_tokenizers = sorted(tokenizer_means.items(), key=lambda x: x[1], reverse=True)
        names = [t[0] for t in sorted_tokenizers]
        means = [t[1] for t in sorted_tokenizers]
        
        # Create bar chart
        bars = ax.bar(range(len(names)), means, alpha=0.7)
        ax.set_xlabel("Tokenizer", fontsize=10)
        ax.set_ylabel("Mean Pair Similarity", fontsize=10)
        ax.set_title(f"Mean Pair Similarity by Tokenizer - {corpus}", fontsize=12, fontweight='bold')
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for i, (bar, mean) in enumerate(zip(bars, means)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{mean:.4f}',
                   ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    chart_path = charts_dir / "tokenizer_comparison_by_corpus.png"
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved chart: {chart_path}")
    plt.close()
    
    # Chart 2: Scatter plot - Epochs vs Mean Similarity (colored by tokenizer)
    fig, axes = plt.subplots(len(corpus_groups), 1, figsize=(14, 5 * len(corpus_groups)))
    if len(corpus_groups) == 1:
        axes = [axes]
    
    for idx, (corpus, corpus_results) in enumerate(corpus_groups.items()):
        ax = axes[idx]
        
        # Group by tokenizer
        tokenizer_data = {}
        for result in corpus_results:
            tok = result["tokenizer"]
            if tok not in tokenizer_data:
                tokenizer_data[tok] = {"epochs": [], "similarity": []}
            epochs = result["hyperparams"].get("epochs", 0)
            similarity = result["metrics"]["mean_pair_similarity"]
            tokenizer_data[tok]["epochs"].append(epochs)
            tokenizer_data[tok]["similarity"].append(similarity)
        
        # Plot scatter for each tokenizer
        colors = plt.cm.tab10(range(len(tokenizer_data)))
        for (tok, data), color in zip(tokenizer_data.items(), colors):
            ax.scatter(data["epochs"], data["similarity"], label=tok, alpha=0.6, s=50, c=color)
        
        ax.set_xlabel("Epochs", fontsize=10)
        ax.set_ylabel("Mean Pair Similarity", fontsize=10)
        ax.set_title(f"Epochs vs Mean Similarity by Tokenizer - {corpus}", fontsize=12, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    chart_path = charts_dir / "epochs_vs_similarity_by_tokenizer.png"
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved chart: {chart_path}")
    plt.close()
    
    # Chart 3: Vector size vs Mean Similarity (colored by tokenizer)
    fig, axes = plt.subplots(len(corpus_groups), 1, figsize=(14, 5 * len(corpus_groups)))
    if len(corpus_groups) == 1:
        axes = [axes]
    
    for idx, (corpus, corpus_results) in enumerate(corpus_groups.items()):
        ax = axes[idx]
        
        # Group by tokenizer
        tokenizer_data = {}
        for result in corpus_results:
            tok = result["tokenizer"]
            if tok not in tokenizer_data:
                tokenizer_data[tok] = {"vector_size": [], "similarity": []}
            vector_size = result["hyperparams"].get("vector_size", 0)
            similarity = result["metrics"]["mean_pair_similarity"]
            tokenizer_data[tok]["vector_size"].append(vector_size)
            tokenizer_data[tok]["similarity"].append(similarity)
        
        # Plot scatter for each tokenizer
        colors = plt.cm.tab10(range(len(tokenizer_data)))
        for (tok, data), color in zip(tokenizer_data.items(), colors):
            ax.scatter(data["vector_size"], data["similarity"], label=tok, alpha=0.6, s=50, c=color)
        
        ax.set_xlabel("Vector Size", fontsize=10)
        ax.set_ylabel("Mean Pair Similarity", fontsize=10)
        ax.set_title(f"Vector Size vs Mean Similarity by Tokenizer - {corpus}", fontsize=12, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    chart_path = charts_dir / "vector_size_vs_similarity_by_tokenizer.png"
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved chart: {chart_path}")
    plt.close()
    
    # Chart 4: Max tokens vs Mean Similarity (colored by tokenizer)
    fig, axes = plt.subplots(len(corpus_groups), 1, figsize=(14, 5 * len(corpus_groups)))
    if len(corpus_groups) == 1:
        axes = [axes]
    
    for idx, (corpus, corpus_results) in enumerate(corpus_groups.items()):
        ax = axes[idx]
        
        # Group by tokenizer
        tokenizer_data = {}
        for result in corpus_results:
            tok = result["tokenizer"]
            if tok not in tokenizer_data:
                tokenizer_data[tok] = {"max_tokens": [], "similarity": []}
            max_tokens = result["hyperparams"].get("max_tokens", 0)
            similarity = result["metrics"]["mean_pair_similarity"]
            tokenizer_data[tok]["max_tokens"].append(max_tokens)
            tokenizer_data[tok]["similarity"].append(similarity)
        
        # Plot scatter for each tokenizer
        colors = plt.cm.tab10(range(len(tokenizer_data)))
        for (tok, data), color in zip(tokenizer_data.items(), colors):
            ax.scatter(data["max_tokens"], data["similarity"], label=tok, alpha=0.6, s=50, c=color)
        
        ax.set_xlabel("Max Tokens", fontsize=10)
        ax.set_ylabel("Mean Pair Similarity", fontsize=10)
        ax.set_title(f"Max Tokens vs Mean Similarity by Tokenizer - {corpus}", fontsize=12, fontweight='bold')
        ax.set_xscale('log')  # Log scale for max_tokens
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    chart_path = charts_dir / "max_tokens_vs_similarity_by_tokenizer.png"
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved chart: {chart_path}")
    plt.close()
    
    print(f"  ✓ All charts saved to: {charts_dir}")


def get_corpus_label(corpus_paths: List[str]) -> str:
    """Generate a short label for corpus paths."""
    if len(corpus_paths) == 1:
        return Path(corpus_paths[0]).stem
    else:
        return f"{len(corpus_paths)}_corpora"


def evaluate_model(model_dir: Path, tokenizer, model) -> Dict[str, Any]:
    """
    Evaluate a trained model on the evaluation set.
    
    Returns a dictionary with metrics.
    """
    metrics = {}
    
    # Evaluate pair similarities
    pair_similarities = []
    for word1, word2 in EVALUATION_PAIRS:
        sim = evaluate_pair_similarity(model, tokenizer, word1, word2)
        if sim is not None:
            pair_similarities.append(sim)
            metrics[f"pair_{word1}_{word2}"] = sim
        else:
            metrics[f"pair_{word1}_{word2}"] = None
    
    if pair_similarities:
        metrics["mean_pair_similarity"] = sum(pair_similarities) / len(pair_similarities)
    else:
        metrics["mean_pair_similarity"] = None
    
    # Evaluate combination queries
    for query_words, expected_word in COMBINATION_QUERIES:
        query_str = ",".join(query_words)
        results = most_similar(model, tokenizer, query_str, topk=100, exclude_self=True)
        
        # Find rank of expected word
        rank = None
        for i, (token, _) in enumerate(results, 1):
            if token == expected_word or expected_word in token or token in expected_word:
                rank = i
                break
        
        if rank is None:
            rank = 999  # Not found in top 100
        
        query_key = f"rank_{'_'.join(query_words)}_expect_{expected_word}"
        metrics[query_key] = rank
    
    return metrics


def run_experiment(
    tokenizer_name: str,
    tokenizer_path: Path,
    corpus_paths: List[str],
    hyperparams: Dict[str, Any],
    output_base: Path,
    run_id: str
) -> Dict[str, Any]:
    """
    Run a single experiment: train model and evaluate.
    
    Returns a dictionary with experiment results.
    """
    result = {
        "run_id": run_id,
        "tokenizer": tokenizer_name,
        "corpus_label": get_corpus_label(corpus_paths),
        "corpus_paths": corpus_paths,
        "hyperparams": hyperparams.copy(),
        "status": "success",
        "error": None,
        "training_time": None,
        "vocab_size": None,
        "metrics": {}
    }
    
    try:
        # Load tokenizer
        tokenizer = load_tokenizer(str(tokenizer_path))
        
        # Load corpora
        raw_sentences = load_corpora(corpus_paths)
        
        # Tokenize
        tokenized_sentences = tokenize_to_tokens(tokenizer, raw_sentences)
        
        # Train model
        start_time = time.time()
        model = train_cbow(
            tokenized_sentences,
            **hyperparams
        )
        training_time = time.time() - start_time
        
        vocab_size = len(model.wv.index_to_key)
        result["training_time"] = training_time
        result["vocab_size"] = vocab_size
        
        # Save model
        output_dir = output_base / run_id
        save_model(
            model=model,
            tokenizer_path=tokenizer_name,
            corpus_paths=corpus_paths,
            output_dir=output_dir,
            hyperparams=hyperparams,
            vocab_size=vocab_size
        )
        
        # Evaluate model
        metrics = evaluate_model(output_dir, tokenizer, model)
        result["metrics"] = metrics
        
    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)
        import traceback
        result["traceback"] = traceback.format_exc()
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run CBOW experiments across tokenizers, corpora, and hyperparameters",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/experiments",
        help="Base output directory for experiments"
    )
    parser.add_argument(
        "--tokenizers",
        type=str,
        nargs="+",
        default=None,
        help="Specific tokenizers to use (default: auto-discover all)"
    )
    parser.add_argument(
        "--max-experiments",
        type=int,
        default=None,
        help="Limit number of experiments (for quick tests)"
    )
    
    args = parser.parse_args()
    
    # Discover tokenizers
    script_dir = Path(__file__).parent
    tokenizers_dir = script_dir.parent / "tokenizer" / "tokenizers"
    all_tokenizers = discover_tokenizers(tokenizers_dir)
    
    if not all_tokenizers:
        print(f"✗ Error: No tokenizers found in {tokenizers_dir}", file=sys.stderr)
        sys.exit(1)
    
    # Filter tokenizers if specified
    if args.tokenizers:
        tokenizers_to_use = {}
        for name in args.tokenizers:
            if name in all_tokenizers:
                tokenizers_to_use[name] = all_tokenizers[name]
            else:
                print(f"⚠ Warning: Tokenizer '{name}' not found. Skipping.", file=sys.stderr)
        if not tokenizers_to_use:
            print(f"✗ Error: No valid tokenizers specified", file=sys.stderr)
            sys.exit(1)
    else:
        tokenizers_to_use = all_tokenizers
    
    print(f"Using {len(tokenizers_to_use)} tokenizer(s): {list(tokenizers_to_use.keys())}")
    
    # Define corpora (hardcoded)
    corpora_configs = [
        ["../korpus-wolnelektury/pan-tadeusz-ksiega-1.txt"],
        ["../korpus-mini/the-pickwick-papers-gutenberg.txt"],
        ["../korpus-mini/fryderyk-chopin-wikipedia.txt"],
    ]
    
    # Generate hyperparameter grid
    # Epochs: 20-500 with increment of 30
    epochs_range = [20,200]  # 20, 50, 80, ..., 500
    
    # Vector size: 20-100 with increment of 10
    vector_sizes = [10,100]  # 20, 30, 40, ..., 100
    
    # Max tokens: 100, 1k, 10k, 100k, 1M
    max_tokens_list = [100, 10000, 1000000]
    
    # Generate all combinations
    hyperparam_grid = []
    for epochs in epochs_range:
        for vector_size in vector_sizes:
            for max_tokens in max_tokens_list:
                hyperparam_grid.append({
                    "vector_size": vector_size,
                    "window": 6,  # Fixed window size
                    "min_count": 2,  # Fixed min_count
                    "epochs": epochs,
                    "workers": 4,  # Fixed workers
                    "seed": 42,  # Fixed seed
                    "sample": 1e-2,  # Fixed sample rate
                    "max_tokens": max_tokens
                })
    
    print(f"Generated {len(hyperparam_grid)} hyperparameter combinations:")
    print(f"  - Epochs: {len(epochs_range)} values ({epochs_range[0]}-{epochs_range[-1]}, step 30)")
    print(f"  - Vector sizes: {len(vector_sizes)} values ({vector_sizes[0]}-{vector_sizes[-1]}, step 10)")
    print(f"  - Max tokens: {len(max_tokens_list)} values {max_tokens_list}")
    
    # Generate experiment configurations
    experiments = []
    for tokenizer_name, tokenizer_path in tokenizers_to_use.items():
        for corpus_paths in corpora_configs:
            for hyperparams in hyperparam_grid:
                # Generate shorter run_id
                epochs = hyperparams.get('epochs', 0)
                vec_size = hyperparams.get('vector_size', 0)
                max_tok = hyperparams.get('max_tokens', 0)
                if max_tok >= 1000000:
                    max_tok_str = f"{max_tok//1000000}M"
                elif max_tok >= 1000:
                    max_tok_str = f"{max_tok//1000}k"
                else:
                    max_tok_str = str(max_tok)
                run_id = f"exp_{tokenizer_name}_{get_corpus_label(corpus_paths)}_{vec_size}d_{epochs}e_{max_tok_str}t_{datetime.now().strftime('%H%M%S')}"
                experiments.append({
                    "tokenizer_name": tokenizer_name,
                    "tokenizer_path": tokenizer_path,
                    "corpus_paths": corpus_paths,
                    "hyperparams": hyperparams,
                    "run_id": run_id
                })
    
    if args.max_experiments:
        experiments = experiments[:args.max_experiments]
    
    print(f"\nRunning {len(experiments)} experiment(s)...")
    print("="*80)
    
    # Run experiments
    results = []
    output_base = Path(args.output_dir)
    output_base.mkdir(parents=True, exist_ok=True)
    
    for i, exp_config in enumerate(experiments, 1):
        print(f"\n[{i}/{len(experiments)}] Running: {exp_config['run_id']}")
        print(f"  Tokenizer: {exp_config['tokenizer_name']}")
        print(f"  Corpus: {exp_config['corpus_paths']}")
        print(f"  Hyperparams: {exp_config['hyperparams']}")
        
        result = run_experiment(
            tokenizer_name=exp_config["tokenizer_name"],
            tokenizer_path=exp_config["tokenizer_path"],
            corpus_paths=exp_config["corpus_paths"],
            hyperparams=exp_config["hyperparams"],
            output_base=output_base,
            run_id=exp_config["run_id"]
        )
        
        results.append(result)
        
        if result["status"] == "success":
            mean_sim = result["metrics"].get("mean_pair_similarity", None)
            if mean_sim is not None:
                print(f"  ✓ Success - Mean pair similarity: {mean_sim:.4f}")
            else:
                print(f"  ✓ Success - No valid pair similarities")
        else:
            print(f"  ✗ Error: {result['error']}")
    
    # Sort results by mean_pair_similarity (best first)
    def get_sort_key(r):
        mean_sim = r["metrics"].get("mean_pair_similarity")
        if mean_sim is None:
            return -999
        return mean_sim
    
    results_sorted = sorted(results, key=get_sort_key, reverse=True)
    
    # Print summary table
    print("\n" + "="*80)
    print("EXPERIMENT RESULTS (sorted by mean_pair_similarity, best first)")
    print("="*80)
    print(f"{'Run ID':<40} {'Tokenizer':<20} {'Corpus':<20} {'Mean Sim':<10} {'Status':<10}")
    print("-"*80)
    
    for result in results_sorted:
        run_id = result["run_id"][:38]  # Truncate if too long
        tokenizer = result["tokenizer"][:18]
        corpus = result["corpus_label"][:18]
        mean_sim = result["metrics"].get("mean_pair_similarity")
        mean_sim_str = f"{mean_sim:.4f}" if mean_sim is not None else "N/A"
        status = result["status"][:8]
        print(f"{run_id:<40} {tokenizer:<20} {corpus:<20} {mean_sim_str:<10} {status:<10}")
    
    # Save results to JSON (convert numpy types first)
    json_path = output_base / "experiment_results.json"
    results_serializable = convert_to_json_serializable(results)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_serializable, f, ensure_ascii=False, indent=2)
    print(f"\n✓ Results saved to: {json_path}")
    
    # Save results to CSV
    csv_path = output_base / "experiment_results.csv"
    if results:
        # Flatten results for CSV
        csv_rows = []
        for result in results:
            row = {
                "run_id": result["run_id"],
                "tokenizer": result["tokenizer"],
                "corpus_label": result["corpus_label"],
                "status": result["status"],
                "error": result.get("error", ""),
                "training_time": result.get("training_time", ""),
                "vocab_size": result.get("vocab_size", ""),
            }
            
            # Add hyperparams
            for key, value in result["hyperparams"].items():
                row[f"hp_{key}"] = value
            
            # Add metrics
            for key, value in result["metrics"].items():
                row[f"metric_{key}"] = value if value is not None else ""
            
            csv_rows.append(row)
        
        # Write CSV
        if csv_rows:
            fieldnames = list(csv_rows[0].keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(csv_rows)
            print(f"✓ Results saved to: {csv_path}")
    
    # Generate comparison charts
    if HAS_MATPLOTLIB and results:
        print("\n" + "="*80)
        print("Generating comparison charts...")
        generate_comparison_charts(results, output_base)
    
    print("\n" + "="*80)
    print("Experiment run completed!")


if __name__ == "__main__":
    main()
