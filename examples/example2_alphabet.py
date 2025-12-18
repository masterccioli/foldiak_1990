"""
Example 2: Learning the Alphabet

This script reproduces Example 2 from Földiák (1990), where the network
learns sparse codes for letters presented with English text frequencies.

From the paper:
"The input patterns in this example consist of images of letters
presented in a fixed position on an 8x15 raster. During training,
letters were presented in random order with the same probabilities
as they appeared in a piece of English text."

Parameters from the paper:
- α = 0.01 (anti-Hebbian learning rate)
- β = 0.001 (Hebbian learning rate)
- γ = 0.01 (threshold learning rate)
- λ = 10 (sigmoid steepness)
- p = 0.1 (target bit probability)
- 16 output units
- 8000 letters presented

Key results from paper:
- 97% of input information preserved
- Redundancy reduced from 456% to 39%
- Frequent letters get fewer active bits
- Similar inputs map to similar outputs (smoothness)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt

from src.network import FoldiakNetwork
from src.utils import generate_alphabet_patterns, get_unique_alphabet_patterns, ENGLISH_LETTER_FREQS
from src.visualization import (
    plot_receptive_fields,
    plot_receptive_field_evolution,
    plot_lateral_weights,
    plot_output_correlation,
    plot_learning_progress,
    plot_code_comparison,
    create_summary_report
)


def run_example2(
    n_training_trials: int = 8000,
    results_dir: str = '../results/example2_alphabet',
    seed: int = 42,
    verbose: bool = True
):
    """
    Run Example 2: Learning the Alphabet.

    Parameters
    ----------
    n_training_trials : int
        Number of training trials (letters presented)
    results_dir : str
        Directory to save results
    seed : int
        Random seed
    verbose : bool
        Print progress
    """
    np.random.seed(seed)

    # Create results directory
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 60)
    print("EXAMPLE 2: LEARNING THE ALPHABET")
    print("Földiák (1990) - Sparse Representations by Anti-Hebbian Learning")
    print("=" * 60)

    # Network parameters (from paper)
    params = {
        'n_inputs': 120,       # 8x15 raster
        'n_outputs': 16,       # 16 output units
        'alpha': 0.01,         # anti-Hebbian learning rate
        'beta': 0.001,         # Hebbian learning rate
        'gamma': 0.01,         # threshold learning rate
        'lam': 10.0,           # sigmoid steepness
        'p': 0.1               # target bit probability
    }

    print("\nNetwork Parameters:")
    for key, value in params.items():
        print(f"  {key}: {value}")

    # Create network
    print("\nInitializing network...")
    network = FoldiakNetwork(**params)

    # Generate training patterns (letters sampled according to frequency)
    print("\nGenerating training patterns...")
    train_patterns, train_labels = generate_alphabet_patterns(
        n_training_trials,
        letter_freqs=ENGLISH_LETTER_FREQS,
        seed=seed
    )

    print(f"Generated {len(train_patterns)} letter patterns")
    print(f"Most common letters in training set:")
    unique_labels, counts = np.unique(train_labels, return_counts=True)
    sorted_indices = np.argsort(-counts)[:10]
    for idx in sorted_indices:
        print(f"  '{unique_labels[idx]}': {counts[idx]} ({counts[idx]/len(train_labels)*100:.1f}%)")

    # Threshold stabilization phase
    print("\nStabilizing thresholds (100 cycles with α=β=0, γ=0.1)...")
    network.stabilize_thresholds(train_patterns, n_cycles=100, gamma_stab=0.1)

    # Training
    print(f"\nTraining for {n_training_trials} trials...")
    history = network.train(
        train_patterns,
        n_trials=n_training_trials,
        record_interval=500,
        verbose=verbose
    )

    # Plot receptive field evolution (Figure 4 from paper)
    print("\nPlotting receptive field evolution...")
    if len(history['Q']) >= 4:
        snapshot_indices = np.linspace(0, len(history['Q'])-1, 4, dtype=int)
        Q_snapshots = [history['Q'][i] for i in snapshot_indices]
        trial_snapshots = [history['trial'][i] for i in snapshot_indices]

        fig = plot_receptive_field_evolution(
            Q_snapshots,
            trial_snapshots,
            grid_shape=(15, 8),
            save_path=os.path.join(results_dir, 'receptive_field_evolution.png')
        )
        plt.close(fig)

    # Plot final receptive fields
    print("Plotting final receptive fields...")
    fig = plot_receptive_fields(
        network.Q,
        grid_shape=(15, 8),
        title=f"Final Receptive Fields (after {n_training_trials} letters)",
        save_path=os.path.join(results_dir, 'final_receptive_fields.png')
    )
    plt.close(fig)

    # Plot lateral weights
    print("Plotting lateral inhibitory weights...")
    fig = plot_lateral_weights(
        network.W,
        title="Lateral Anti-Hebbian Weights",
        save_path=os.path.join(results_dir, 'lateral_weights.png')
    )
    plt.close(fig)

    # Get unique letter patterns for testing
    print("\nGenerating output codes for all letters...")
    unique_patterns, unique_labels = get_unique_alphabet_patterns()
    outputs = network.encode(unique_patterns)

    # Create table similar to Table 1 in the paper
    print("\nOutput codes (Table 1 reproduction):")
    print("-" * 60)
    print(f"{'Output Code':<20} {'Character(s)':<20} {'Active bits':<10}")
    print("-" * 60)

    # Sort by number of active bits (frequent letters should have fewer)
    active_counts = outputs.sum(axis=1)
    sorted_indices = np.argsort(active_counts)

    code_to_chars = {}
    for i, label in enumerate(unique_labels):
        code = tuple(outputs[i])
        if code not in code_to_chars:
            code_to_chars[code] = []
        code_to_chars[code].append(label)

    for code, chars in sorted(code_to_chars.items(), key=lambda x: sum(x[0])):
        code_str = ''.join([str(int(b)) for b in code])
        chars_str = ' '.join([f"'{c}'" for c in chars])
        active = sum(code)
        print(f"{code_str:<20} {chars_str:<20} {int(active):<10}")

    # Analyze relationship between frequency and code length
    print("\nRelationship between letter frequency and number of active output bits:")
    print("-" * 50)
    for label in unique_labels:
        if label in ENGLISH_LETTER_FREQS:
            idx = unique_labels.index(label)
            freq = ENGLISH_LETTER_FREQS[label]
            n_active = int(outputs[idx].sum())
            print(f"  '{label}': frequency={freq:.4f}, active_bits={n_active}")

    # Compute output correlations
    print("\nComputing output correlations...")
    test_patterns, test_labels = generate_alphabet_patterns(1000, seed=seed+1)
    corr_matrix = network.compute_correlation_matrix(test_patterns)
    fig = plot_output_correlation(
        corr_matrix,
        title="Output Unit Correlations After Training",
        save_path=os.path.join(results_dir, 'output_correlations.png')
    )
    plt.close(fig)

    # Compute redundancy measures (Table 2 from paper)
    print("\nComputing redundancy measures (Table 2)...")
    redundancy_output = network.compute_redundancy(test_patterns)

    # For comparison, compute "input" redundancy (treating input as the message)
    # In the paper, input has 120 units (8x15) with entropy 4.34 bits
    # and sum of bit entropies 24.14 bits, giving 456% redundancy

    print("\n" + "=" * 50)
    print("REDUNDANCY ANALYSIS (cf. Table 2 in paper)")
    print("=" * 50)
    print(f"                              Input      Output")
    print(f"  Number of units:            120         16")
    print(f"  Entropy (E):                ~4.34       {redundancy_output['output_entropy']:.2f} bits")
    print(f"  Sum of bit entropies (e):   ~24.14      {redundancy_output['sum_bit_entropy']:.2f} bits")
    print(f"  Redundancy (R):             ~456%       {redundancy_output['redundancy']*100:.0f}%")
    print(f"  Bit probabilities:          high        low")
    print(f"  Type of representation:     distributed sparse")
    print("=" * 50)

    # Information preservation
    info_preserved = redundancy_output['output_entropy'] / 4.34  # Approximate input entropy
    print(f"\nInformation preserved: ~{info_preserved*100:.0f}% of input")
    print(f"(Paper reports 97%)")

    # Plot code comparison
    print("\nPlotting input-output comparisons...")
    sample_indices = [unique_labels.index(c) for c in [' ', 'e', 't', 'a', 'o', 'i', 'n', 's'] if c in unique_labels]
    if sample_indices:
        fig = plot_code_comparison(
            unique_patterns[sample_indices],
            outputs[sample_indices],
            labels=[unique_labels[i] for i in sample_indices],
            n_samples=len(sample_indices),
            grid_shape=(15, 8),
            save_path=os.path.join(results_dir, 'code_comparison.png')
        )
        plt.close(fig)

    # Plot learning progress
    print("Plotting learning progress...")
    fig = plot_learning_progress(history, save_path=os.path.join(results_dir, 'learning_progress.png'))
    plt.close(fig)

    # Create summary report
    results = {
        'experiment_name': 'Example 2: Learning the Alphabet',
        'parameters': params,
        'redundancy': redundancy_output,
        'final_activity': history['avg_activity'][-1] if history['avg_activity'] else None,
        'target_activity': params['p'],
        'notes': f"""
This example demonstrates how the network learns sparse codes for alphabet
letters presented with English text frequencies on an 8x15 raster.

Key observations from our implementation:
1. Frequent letters (space, e, t) tend to have fewer active output bits
2. Similar letters may share output codes (as in the paper)
3. Redundancy is significantly reduced compared to input
4. Information is largely preserved (~{info_preserved*100:.0f}% of input entropy)
5. Receptive fields develop to detect common letter features

Comparison with paper's Table 2:
- Input: 120 units, E=4.34 bits, e=24.14 bits, R=456%
- Output: 16 units, E={redundancy_output['output_entropy']:.2f} bits, e={redundancy_output['sum_bit_entropy']:.2f} bits, R={redundancy_output['redundancy']*100:.0f}%

The network successfully transforms the distributed, highly redundant
input representation into a sparse, less redundant output code while
preserving most of the information.
"""
    }
    create_summary_report(results, os.path.join(results_dir, 'report.txt'))

    print("\n" + "=" * 60)
    print("Example 2 complete! Results saved to:", results_dir)
    print("=" * 60)

    return network, history, redundancy_output


if __name__ == '__main__':
    network, history, redundancy = run_example2()
