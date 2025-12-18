#!/usr/bin/env python3
"""
Main script to run all Földiák (1990) experiments.

This script reproduces the two main demonstrations from the paper:
1. Example 1: Learning Lines - detecting horizontal/vertical lines on 8x8 grid
2. Example 2: Learning Alphabet - sparse coding of letters with English frequencies

Usage:
    python run_experiments.py           # Run both examples
    python run_experiments.py --lines   # Run only Example 1
    python run_experiments.py --alphabet # Run only Example 2

The results will be saved to the results/ directory.
"""

import sys
import os
import argparse
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from examples.example1_lines import run_example1
from examples.example2_alphabet import run_example2


def main():
    parser = argparse.ArgumentParser(
        description='Run Földiák (1990) sparse coding experiments',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run_experiments.py           # Run both examples
    python run_experiments.py --lines   # Run only the lines experiment
    python run_experiments.py --alphabet # Run only the alphabet experiment
    python run_experiments.py --seed 123 # Set random seed
        """
    )

    parser.add_argument('--lines', action='store_true',
                        help='Run only Example 1 (Learning Lines)')
    parser.add_argument('--alphabet', action='store_true',
                        help='Run only Example 2 (Learning Alphabet)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--quiet', action='store_true',
                        help='Reduce output verbosity')

    args = parser.parse_args()

    # If neither specific example requested, run both
    run_both = not args.lines and not args.alphabet

    print("=" * 70)
    print("FÖLDIÁK (1990) - SPARSE REPRESENTATIONS BY LOCAL ANTI-HEBBIAN LEARNING")
    print("=" * 70)
    print()
    print("Paper: Földiák, P. (1990). Forming sparse representations by local")
    print("       anti-Hebbian learning. Biological Cybernetics, 64, 165-170.")
    print()

    # Create results directory
    results_base = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_base, exist_ok=True)

    all_results = {}

    if args.lines or run_both:
        print("\n" + "=" * 70)
        print("RUNNING EXAMPLE 1: LEARNING LINES")
        print("=" * 70)

        start_time = time.time()
        results_dir = os.path.join(results_base, 'example1_lines')

        network1, history1, redundancy1 = run_example1(
            n_training_trials=1200,
            results_dir=results_dir,
            seed=args.seed,
            verbose=not args.quiet
        )

        elapsed = time.time() - start_time
        print(f"\nExample 1 completed in {elapsed:.1f} seconds")

        all_results['example1'] = {
            'network': network1,
            'history': history1,
            'redundancy': redundancy1,
            'elapsed_time': elapsed
        }

    if args.alphabet or run_both:
        print("\n" + "=" * 70)
        print("RUNNING EXAMPLE 2: LEARNING THE ALPHABET")
        print("=" * 70)

        start_time = time.time()
        results_dir = os.path.join(results_base, 'example2_alphabet')

        network2, history2, redundancy2 = run_example2(
            n_training_trials=8000,
            results_dir=results_dir,
            seed=args.seed,
            verbose=not args.quiet
        )

        elapsed = time.time() - start_time
        print(f"\nExample 2 completed in {elapsed:.1f} seconds")

        all_results['example2'] = {
            'network': network2,
            'history': history2,
            'redundancy': redundancy2,
            'elapsed_time': elapsed
        }

    # Print summary
    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)

    if 'example1' in all_results:
        r = all_results['example1']['redundancy']
        print("\nExample 1 (Lines):")
        print(f"  - Redundancy: {r['redundancy']*100:.1f}%")
        print(f"  - Output entropy: {r['output_entropy']:.3f} bits")
        print(f"  - Unique patterns: {r['n_unique_patterns']}")
        print(f"  - Results saved to: results/example1_lines/")

    if 'example2' in all_results:
        r = all_results['example2']['redundancy']
        print("\nExample 2 (Alphabet):")
        print(f"  - Redundancy: {r['redundancy']*100:.1f}%")
        print(f"  - Output entropy: {r['output_entropy']:.3f} bits")
        print(f"  - Unique patterns: {r['n_unique_patterns']}")
        print(f"  - Results saved to: results/example2_alphabet/")

    print("\n" + "=" * 70)
    print("All experiments complete!")
    print("=" * 70)

    return all_results


if __name__ == '__main__':
    results = main()
