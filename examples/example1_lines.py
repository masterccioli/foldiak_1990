"""
Example 1: Learning Lines

This script reproduces Example 1 from Földiák (1990), where the network
learns to detect horizontal and vertical lines on an 8x8 grid.

From the paper:
"On an 8x8 grid, each of the 16 possible lines are drawn with a fixed
probability (1/8) independently from all the others. Pixels that are
part of a drawn line have the value 1, all others are 0."

Parameters from the paper:
- α = 0.1 (anti-Hebbian learning rate)
- β = γ = 0.02 (Hebbian and threshold learning rates)
- λ = 10 (sigmoid steepness)
- p = 1/8 (target bit probability)
- 16 output units
- 100 cycles of threshold pre-training
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt

from src.network import FoldiakNetwork
from src.utils import generate_line_patterns, generate_all_single_lines
from src.visualization import (
    plot_receptive_fields,
    plot_receptive_field_evolution,
    plot_lateral_weights,
    plot_output_correlation,
    plot_learning_progress,
    plot_sample_patterns,
    create_summary_report
)


def run_example1(
    n_training_trials: int = 1200,
    results_dir: str = '../results/example1_lines',
    seed: int = 42,
    verbose: bool = True
):
    """
    Run Example 1: Learning Lines.

    Parameters
    ----------
    n_training_trials : int
        Number of training trials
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
    print("EXAMPLE 1: LEARNING LINES")
    print("Földiák (1990) - Sparse Representations by Anti-Hebbian Learning")
    print("=" * 60)

    # Network parameters (from paper)
    params = {
        'n_inputs': 64,        # 8x8 grid
        'n_outputs': 16,       # 16 output units (matching 16 possible lines)
        'alpha': 0.1,          # anti-Hebbian learning rate
        'beta': 0.02,          # Hebbian learning rate
        'gamma': 0.02,         # threshold learning rate
        'lam': 10.0,           # sigmoid steepness
        'p': 1/8               # target bit probability
    }

    print("\nNetwork Parameters:")
    for key, value in params.items():
        print(f"  {key}: {value}")

    # Create network
    print("\nInitializing network...")
    network = FoldiakNetwork(**params)

    # Generate training patterns
    print("\nGenerating training patterns...")
    n_train_patterns = 5000
    train_patterns, train_line_indicators = generate_line_patterns(
        n_train_patterns,
        grid_size=8,
        line_prob=1/8,
        seed=seed
    )

    # Plot sample patterns
    print("Plotting sample training patterns...")
    fig = plot_sample_patterns(
        train_patterns,
        grid_shape=(8, 8),
        n_samples=20,
        title="Sample Training Patterns (Random Lines)",
        save_path=os.path.join(results_dir, 'sample_patterns.png')
    )
    plt.close(fig)

    # Threshold stabilization phase
    print("\nStabilizing thresholds (100 cycles with α=β=0, γ=0.1)...")
    network.stabilize_thresholds(train_patterns, n_cycles=100, gamma_stab=0.1)

    # Record initial receptive fields
    Q_history = [network.Q.copy()]
    trial_history = [0]

    # Training
    print(f"\nTraining for {n_training_trials} trials...")
    record_intervals = [400, 800, 1200]

    history = network.train(
        train_patterns,
        n_trials=n_training_trials,
        record_interval=100,
        verbose=verbose
    )

    # Get receptive fields at key intervals
    for i, trial in enumerate(history['trial']):
        if trial in [0, 400, 800, 1200]:
            Q_history.append(history['Q'][i])
            trial_history.append(trial)

    # Plot receptive field evolution (Figure 3 from paper)
    print("\nPlotting receptive field evolution...")
    if len(Q_history) >= 4:
        # Select 4 snapshots
        snapshot_indices = np.linspace(0, len(Q_history)-1, 4, dtype=int)
        Q_snapshots = [Q_history[i] for i in snapshot_indices]
        trial_snapshots = [trial_history[i] for i in snapshot_indices]

        fig = plot_receptive_field_evolution(
            Q_snapshots,
            trial_snapshots,
            grid_shape=(8, 8),
            save_path=os.path.join(results_dir, 'receptive_field_evolution.png')
        )
        plt.close(fig)

    # Plot final receptive fields
    print("Plotting final receptive fields...")
    fig = plot_receptive_fields(
        network.Q,
        grid_shape=(8, 8),
        title=f"Final Receptive Fields (after {n_training_trials} trials)",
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

    # Test on single lines
    print("\nTesting on single line patterns...")
    single_line_patterns = generate_all_single_lines(grid_size=8)
    outputs = network.encode(single_line_patterns)

    print("\nOutput codes for individual lines:")
    print("-" * 50)
    for i in range(8):
        code = ''.join([str(int(b)) for b in outputs[i]])
        print(f"  Horizontal line {i}: {code} (active: {int(outputs[i].sum())})")
    for i in range(8, 16):
        code = ''.join([str(int(b)) for b in outputs[i]])
        print(f"  Vertical line {i-8}:   {code} (active: {int(outputs[i].sum())})")

    # Compute output correlations
    print("\nComputing output correlations...")
    corr_matrix = network.compute_correlation_matrix(train_patterns[:1000])
    fig = plot_output_correlation(
        corr_matrix,
        title="Output Unit Correlations After Training",
        save_path=os.path.join(results_dir, 'output_correlations.png')
    )
    plt.close(fig)

    # Compute redundancy measures
    print("\nComputing redundancy measures...")
    redundancy = network.compute_redundancy(train_patterns[:1000])

    print("\nRedundancy Analysis:")
    print(f"  Output entropy: {redundancy['output_entropy']:.4f} bits")
    print(f"  Sum of bit entropies: {redundancy['sum_bit_entropy']:.4f} bits")
    print(f"  Redundancy: {redundancy['redundancy']:.2%}")
    print(f"  Unique output patterns: {redundancy['n_unique_patterns']}")
    print(f"  Average bit probability: {np.mean(redundancy['bit_probabilities']):.4f} (target: {params['p']:.4f})")

    # Plot learning progress
    print("\nPlotting learning progress...")
    fig = plot_learning_progress(history, save_path=os.path.join(results_dir, 'learning_progress.png'))
    plt.close(fig)

    # Create summary report
    results = {
        'experiment_name': 'Example 1: Learning Lines',
        'parameters': params,
        'redundancy': redundancy,
        'final_activity': history['avg_activity'][-1] if history['avg_activity'] else None,
        'target_activity': params['p'],
        'notes': """
This example demonstrates how the network learns to detect individual
horizontal and vertical lines from patterns containing random combinations
of lines. The feedforward weights (receptive fields) develop to become
line detectors, while the anti-Hebbian lateral connections reduce
correlations between output units.

Key observations:
1. Each output unit becomes selective for a specific line position
2. The code preserves information about which lines are present
3. Redundancy is reduced through decorrelation
4. The representation is sparse (only ~12.5% of units active on average)
"""
    }
    create_summary_report(results, os.path.join(results_dir, 'report.txt'))

    print("\n" + "=" * 60)
    print("Example 1 complete! Results saved to:", results_dir)
    print("=" * 60)

    return network, history, redundancy


if __name__ == '__main__':
    network, history, redundancy = run_example1()
