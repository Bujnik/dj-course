#!/usr/bin/env python3
"""
Tokenizer Benchmarking Script

This script automatically discovers all tokenizers in the tokenizers/ directory,
runs them on specified input files, counts tokens, and presents results as
sorted tables and bar charts.

Usage:
    python benchmark_tokenizers.py
    python benchmark_tokenizers.py --tokenizers bielik-v1,bielik-v2
    python benchmark_tokenizers.py --no-charts
    python benchmark_tokenizers.py --output-dir custom_output
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import time

try:
    from tokenizers import Tokenizer
except ImportError:
    print("Error: 'tokenizers' library not found. Install it with: pip install tokenizers")
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not available. Charts will be skipped.")


# Input files configuration
INPUT_FILES = [
    {
        "path": "../korpus-wolnelektury/pan-tadeusz-ksiega-1.txt",
        "display_name": "Pan Tadeusz, Księga 1"
    },
    {
        "path": "../korpus-mini/the-pickwick-papers-gutenberg.txt",
        "display_name": "The Pickwick Papers"
    },
    {
        "path": "../korpus-mini/fryderyk-chopin-wikipedia.txt",
        "display_name": "Fryderyk Chopin"
    }
]


def discover_tokenizers(tokenizers_dir: Path) -> List[Tuple[str, Path]]:
    """
    Discover all tokenizer JSON files in the tokenizers directory.
    
    Returns:
        List of tuples (tokenizer_name, tokenizer_path)
    """
    tokenizers = []
    if not tokenizers_dir.exists():
        print(f"Error: Tokenizers directory not found: {tokenizers_dir}")
        return tokenizers
    
    for json_file in tokenizers_dir.glob("*.json"):
        # Extract name without extension
        name = json_file.stem
        tokenizers.append((name, json_file))
    
    return sorted(tokenizers, key=lambda x: x[0])


def load_tokenizer(tokenizer_path: Path) -> Optional[Tokenizer]:
    """Load a tokenizer from a JSON file."""
    try:
        return Tokenizer.from_file(str(tokenizer_path))
    except Exception as e:
        return None


def read_text_file(file_path: Path) -> Optional[str]:
    """Read a text file with UTF-8 encoding, handling errors gracefully."""
    try:
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            return f.read()
    except Exception as e:
        return None


def tokenize_text(tokenizer: Tokenizer, text: str) -> Tuple[int, Optional[str]]:
    """
    Tokenize text and return token count.
    
    Returns:
        Tuple of (token_count, error_message)
    """
    try:
        encoding = tokenizer.encode(text)
        token_count = len(encoding.ids)
        return token_count, None
    except Exception as e:
        return 0, str(e)


def format_table(results: List[Tuple[str, int, Optional[str]]]) -> str:
    """Format results as a markdown table."""
    lines = []
    lines.append("| Tokenizer | Token Count | Error |")
    lines.append("|-----------|-------------|-------|")
    
    for tokenizer_name, token_count, error in results:
        error_str = error if error else ""
        lines.append(f"| {tokenizer_name} | {token_count:,} | {error_str} |")
    
    return "\n".join(lines)


def create_bar_chart(results: List[Tuple[str, int, Optional[str]]], 
                     title: str, output_path: Path):
    """Create a bar chart from results."""
    if not HAS_MATPLOTLIB:
        return
    
    # Filter out errors for chart
    valid_results = [(name, count) for name, count, error in results if error is None]
    if not valid_results:
        print(f"Warning: No valid results to plot for {title}")
        return
    
    tokenizer_names = [name for name, _ in valid_results]
    token_counts = [count for _, count in valid_results]
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(tokenizer_names)), token_counts)
    plt.xlabel('Tokenizer', fontsize=10)
    plt.ylabel('Token Count', fontsize=10)
    plt.title(title, fontsize=12, fontweight='bold')
    plt.xticks(range(len(tokenizer_names)), tokenizer_names, rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, count) in enumerate(zip(bars, token_counts)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{count:,}',
                ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def run_benchmark(tokenizers_dir: Path, 
                 input_files: List[Dict],
                 selected_tokenizers: Optional[List[str]] = None,
                 generate_charts: bool = True,
                 output_dir: Path = Path("outputs")) -> Dict:
    """
    Run the benchmark on all tokenizers and input files.
    
    Returns:
        Dictionary with results structure: {
            "file_name": {
                "tokenizer_name": {
                    "token_count": int,
                    "error": Optional[str],
                    "time_seconds": float
                }
            }
        }
    """
    # Discover tokenizers
    all_tokenizers = discover_tokenizers(tokenizers_dir)
    
    if not all_tokenizers:
        print("Error: No tokenizers found!")
        return {}
    
    # Filter if specific tokenizers requested
    if selected_tokenizers:
        tokenizer_dict = {name: path for name, path in all_tokenizers}
        filtered = []
        for name in selected_tokenizers:
            if name in tokenizer_dict:
                filtered.append((name, tokenizer_dict[name]))
            else:
                print(f"Warning: Tokenizer '{name}' not found, skipping.")
        all_tokenizers = filtered
    
    if not all_tokenizers:
        print("Error: No valid tokenizers to benchmark!")
        return {}
    
    print(f"Found {len(all_tokenizers)} tokenizer(s) to benchmark")
    print(f"Processing {len(input_files)} input file(s)\n")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Results structure
    results = {}
    
    # Process each input file
    for file_info in input_files:
        file_path = Path(file_info["path"])
        display_name = file_info["display_name"]
        
        if not file_path.exists():
            print(f"Warning: Input file not found: {file_path}")
            continue
        
        print(f"Processing: {display_name} ({file_path.name})")
        
        # Read text
        text = read_text_file(file_path)
        if text is None:
            print(f"  Error: Could not read file {file_path}")
            continue
        
        file_results = {}
        results[display_name] = file_results
        
        # Process each tokenizer
        for tokenizer_name, tokenizer_path in all_tokenizers:
            print(f"  Running {tokenizer_name}...", end=" ", flush=True)
            
            # Load tokenizer
            tokenizer = load_tokenizer(tokenizer_path)
            if tokenizer is None:
                error_msg = f"Failed to load tokenizer"
                print(f"ERROR: {error_msg}")
                file_results[tokenizer_name] = {
                    "token_count": 0,
                    "error": error_msg,
                    "time_seconds": 0.0
                }
                continue
            
            # Tokenize and measure time
            start_time = time.time()
            token_count, error = tokenize_text(tokenizer, text)
            elapsed_time = time.time() - start_time
            
            if error:
                print(f"ERROR: {error}")
            else:
                print(f"OK ({token_count:,} tokens, {elapsed_time:.2f}s)")
            
            file_results[tokenizer_name] = {
                "token_count": token_count,
                "error": error,
                "time_seconds": elapsed_time
            }
        
        print()
    
    return results


def print_results(results: Dict):
    """Print results as sorted tables."""
    for display_name, file_results in results.items():
        print(f"\n{'='*70}")
        print(f"Results for: {display_name}")
        print(f"{'='*70}")
        
        # Prepare data for sorting
        table_data = []
        for tokenizer_name, data in file_results.items():
            table_data.append((
                tokenizer_name,
                data["token_count"],
                data["error"]
            ))
        
        # Sort by token count (ascending)
        table_data.sort(key=lambda x: x[1])
        
        # Print table
        print(format_table(table_data))
        print()


def save_json_results(results: Dict, output_path: Path):
    """Save results as JSON."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved JSON results to: {output_path}")


def save_csv_results(results: Dict, output_path: Path):
    """Save results as CSV."""
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["File", "Tokenizer", "Token Count", "Error", "Time (seconds)"])
        
        for display_name, file_results in results.items():
            for tokenizer_name, data in file_results.items():
                writer.writerow([
                    display_name,
                    tokenizer_name,
                    data["token_count"],
                    data["error"] or "",
                    f"{data['time_seconds']:.4f}"
                ])
    
    print(f"Saved CSV results to: {output_path}")


def generate_charts(results: Dict, output_dir: Path):
    """Generate bar charts for each file."""
    if not HAS_MATPLOTLIB:
        print("Skipping chart generation (matplotlib not available)")
        return
    
    print("\nGenerating charts...")
    
    for display_name, file_results in results.items():
        # Prepare data for sorting
        table_data = []
        for tokenizer_name, data in file_results.items():
            table_data.append((
                tokenizer_name,
                data["token_count"],
                data["error"]
            ))
        
        # Sort by token count (ascending)
        table_data.sort(key=lambda x: x[1])
        
        # Generate chart filename
        # Sanitize display name for filename
        safe_name = display_name.lower().replace(" ", "-").replace(",", "").replace("ę", "e")
        chart_filename = f"token_counts_{safe_name}.png"
        chart_path = output_dir / chart_filename
        
        create_bar_chart(table_data, display_name, chart_path)
        print(f"  Saved chart: {chart_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark tokenizers on multiple input files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python benchmark_tokenizers.py
  python benchmark_tokenizers.py --tokenizers bielik-v1,bielik-v2
  python benchmark_tokenizers.py --no-charts
  python benchmark_tokenizers.py --output-dir custom_output
        """
    )
    
    parser.add_argument(
        "--tokenizers",
        type=str,
        help="Comma-separated list of tokenizer names to run (default: all)"
    )
    
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Skip chart generation"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for charts and result files (default: outputs)"
    )
    
    args = parser.parse_args()
    
    # Parse selected tokenizers
    selected_tokenizers = None
    if args.tokenizers:
        selected_tokenizers = [name.strip() for name in args.tokenizers.split(",")]
    
    # Setup paths
    script_dir = Path(__file__).parent
    tokenizers_dir = script_dir / "tokenizers"
    output_dir = script_dir / args.output_dir
    
    # Resolve input file paths relative to script directory
    input_files = []
    for file_info in INPUT_FILES:
        file_path = (script_dir / file_info["path"]).resolve()
        input_files.append({
            "path": str(file_path),
            "display_name": file_info["display_name"]
        })
    
    # Run benchmark
    results = run_benchmark(
        tokenizers_dir=tokenizers_dir,
        input_files=input_files,
        selected_tokenizers=selected_tokenizers,
        generate_charts=not args.no_charts,
        output_dir=output_dir
    )
    
    if not results:
        print("No results to display. Exiting.")
        sys.exit(1)
    
    # Print tables
    print_results(results)
    
    # Generate charts
    if not args.no_charts:
        generate_charts(results, output_dir)
    
    # Save results
    json_path = output_dir / "tokenizer_benchmark.json"
    save_json_results(results, json_path)
    
    csv_path = output_dir / "tokenizer_benchmark.csv"
    save_csv_results(results, csv_path)
    
    # Summary
    print(f"\n{'='*70}")
    print("Benchmark Summary")
    print(f"{'='*70}")
    
    total_tokenizers = set()
    total_files = len(results)
    failed_runs = 0
    
    for file_results in results.values():
        for tokenizer_name, data in file_results.items():
            total_tokenizers.add(tokenizer_name)
            if data["error"]:
                failed_runs += 1
    
    print(f"Files processed: {total_files}")
    print(f"Tokenizers tested: {len(total_tokenizers)}")
    print(f"Failed runs: {failed_runs}")
    print(f"Results saved to: {output_dir}")
    
    if failed_runs > 0:
        print(f"\nWarning: {failed_runs} tokenizer run(s) failed. Check the tables above for details.")
        sys.exit(0)  # Exit with 0 as requested, even if some failed


if __name__ == "__main__":
    main()

