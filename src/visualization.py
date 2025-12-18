"""
Visualization utilities for the Földiák (1990) network.

Provides functions to visualize:
- Receptive fields (feedforward weights) over time
- Lateral weight matrices
- Learning progress
- Output codes and their properties
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple
import os


def plot_receptive_fields(
    Q: np.ndarray,
    grid_shape: Tuple[int, int],
    title: str = "Receptive Fields",
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None
):
    """
    Plot receptive fields (feedforward weights) of all units.

    Parameters
    ----------
    Q : np.ndarray
        Feedforward weight matrix (shape: n_units x n_inputs)
    grid_shape : tuple
        Shape to reshape each weight vector for display (e.g., (8, 8) for lines)
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    figsize : tuple, optional
        Figure size
    """
    n_units = Q.shape[0]

    # Determine grid layout for subplots
    n_cols = int(np.ceil(np.sqrt(n_units)))
    n_rows = int(np.ceil(n_units / n_cols))

    if figsize is None:
        figsize = (n_cols * 1.5, n_rows * 1.5)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = np.array(axes).flatten()

    for i in range(n_units):
        ax = axes[i]
        weights = Q[i].reshape(grid_shape)
        im = ax.imshow(weights, cmap='gray', vmin=weights.min(), vmax=weights.max())
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f'{i+1}', fontsize=8)

    # Hide unused subplots
    for i in range(n_units, len(axes)):
        axes[i].axis('off')

    plt.suptitle(title, fontsize=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    return fig


def plot_receptive_field_evolution(
    Q_history: List[np.ndarray],
    trial_history: List[int],
    grid_shape: Tuple[int, int],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 10)
):
    """
    Plot evolution of receptive fields over training.

    Creates a figure similar to Figure 3 in the paper, showing
    how feedforward weights develop over time.

    Parameters
    ----------
    Q_history : list
        List of Q matrices at different time points
    trial_history : list
        List of trial numbers corresponding to Q_history
    grid_shape : tuple
        Shape to reshape weight vectors
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    """
    n_snapshots = len(Q_history)
    n_units = Q_history[0].shape[0]

    fig, axes = plt.subplots(n_snapshots, n_units, figsize=figsize)

    for row, (Q, trial) in enumerate(zip(Q_history, trial_history)):
        for col in range(n_units):
            ax = axes[row, col] if n_snapshots > 1 else axes[col]
            weights = Q[col].reshape(grid_shape)
            ax.imshow(weights, cmap='gray', vmin=weights.min(), vmax=weights.max())
            ax.set_xticks([])
            ax.set_yticks([])

            if col == n_units - 1:
                ax.set_ylabel(f'{trial}', rotation=0, labelpad=30, fontsize=10)

    plt.suptitle('Receptive Field Evolution During Training', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    return fig


def plot_lateral_weights(
    W: np.ndarray,
    title: str = "Lateral Inhibitory Weights",
    save_path: Optional[str] = None
):
    """
    Plot the lateral weight matrix.

    Parameters
    ----------
    W : np.ndarray
        Lateral weight matrix (shape: n_units x n_units)
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(W, cmap='RdBu_r', aspect='equal')
    plt.colorbar(im, ax=ax, label='Weight')

    ax.set_xlabel('Unit j')
    ax.set_ylabel('Unit i')
    ax.set_title(title)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    return fig


def plot_output_correlation(
    corr_matrix: np.ndarray,
    title: str = "Output Unit Correlations",
    save_path: Optional[str] = None
):
    """
    Plot correlation matrix of output units.

    Parameters
    ----------
    corr_matrix : np.ndarray
        Correlation matrix (shape: n_units x n_units)
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='equal')
    plt.colorbar(im, ax=ax, label='Correlation')

    ax.set_xlabel('Unit j')
    ax.set_ylabel('Unit i')
    ax.set_title(title)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    return fig


def plot_learning_progress(
    history: dict,
    save_path: Optional[str] = None
):
    """
    Plot learning progress over training.

    Parameters
    ----------
    history : dict
        Training history dictionary
    save_path : str, optional
        Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Plot average activity
    if 'avg_activity' in history and 'trial' in history:
        ax = axes[0]
        trials = history['trial'][:-1]  # Exclude final recording
        activity = history['avg_activity']
        ax.plot(trials, activity, 'b-', linewidth=2)
        ax.axhline(y=activity[-1] if activity else 0, color='r', linestyle='--',
                   label=f'Target: {activity[-1]:.3f}' if activity else '')
        ax.set_xlabel('Training Trial')
        ax.set_ylabel('Average Activity')
        ax.set_title('Output Activity Over Training')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Plot threshold evolution
    if 'thresholds' in history:
        ax = axes[1]
        thresholds = np.array(history['thresholds'])
        for i in range(thresholds.shape[1]):
            ax.plot(history['trial'], thresholds[:, i], alpha=0.5)
        ax.set_xlabel('Training Trial')
        ax.set_ylabel('Threshold')
        ax.set_title('Threshold Evolution')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    return fig


def plot_sample_patterns(
    patterns: np.ndarray,
    grid_shape: Tuple[int, int],
    n_samples: int = 20,
    title: str = "Sample Input Patterns",
    save_path: Optional[str] = None
):
    """
    Plot a sample of input patterns.

    Parameters
    ----------
    patterns : np.ndarray
        Input patterns
    grid_shape : tuple
        Shape to reshape patterns for display
    n_samples : int
        Number of samples to show
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    """
    n_samples = min(n_samples, len(patterns))
    indices = np.random.choice(len(patterns), n_samples, replace=False)

    n_cols = int(np.ceil(np.sqrt(n_samples)))
    n_rows = int(np.ceil(n_samples / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.5, n_rows * 1.5))
    axes = np.array(axes).flatten()

    for i, idx in enumerate(indices):
        ax = axes[i]
        pattern = patterns[idx].reshape(grid_shape)
        ax.imshow(pattern, cmap='gray')
        ax.set_xticks([])
        ax.set_yticks([])

    for i in range(n_samples, len(axes)):
        axes[i].axis('off')

    plt.suptitle(title, fontsize=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    return fig


def plot_code_comparison(
    patterns: np.ndarray,
    codes: np.ndarray,
    labels: Optional[List[str]] = None,
    n_samples: int = 15,
    grid_shape: Tuple[int, int] = (8, 8),
    save_path: Optional[str] = None
):
    """
    Plot input patterns alongside their output codes.

    Parameters
    ----------
    patterns : np.ndarray
        Input patterns
    codes : np.ndarray
        Output codes
    labels : list, optional
        Labels for patterns
    n_samples : int
        Number of samples to show
    grid_shape : tuple
        Shape for displaying patterns
    save_path : str, optional
        Path to save figure
    """
    n_samples = min(n_samples, len(patterns))

    fig, axes = plt.subplots(n_samples, 2, figsize=(8, n_samples * 0.8))

    for i in range(n_samples):
        # Input pattern
        ax = axes[i, 0]
        pattern = patterns[i].reshape(grid_shape)
        ax.imshow(pattern, cmap='gray')
        ax.set_xticks([])
        ax.set_yticks([])
        if labels:
            ax.set_ylabel(f"'{labels[i]}'", rotation=0, labelpad=20)

        # Output code
        ax = axes[i, 1]
        code = codes[i].reshape(1, -1)
        ax.imshow(code, cmap='gray', aspect='auto')
        ax.set_xticks([])
        ax.set_yticks([])

        # Show code as text
        code_str = ''.join([str(int(b)) for b in codes[i]])
        ax.set_xlabel(code_str, fontsize=8)

    axes[0, 0].set_title('Input')
    axes[0, 1].set_title('Output Code')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    return fig


def create_summary_report(
    results: dict,
    save_path: str
):
    """
    Create a text summary report of the experiment results.

    Parameters
    ----------
    results : dict
        Dictionary containing experiment results
    save_path : str
        Path to save the report
    """
    with open(save_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("FÖLDIÁK (1990) NETWORK - EXPERIMENT REPORT\n")
        f.write("=" * 60 + "\n\n")

        if 'experiment_name' in results:
            f.write(f"Experiment: {results['experiment_name']}\n\n")

        if 'parameters' in results:
            f.write("PARAMETERS:\n")
            f.write("-" * 40 + "\n")
            for key, value in results['parameters'].items():
                f.write(f"  {key}: {value}\n")
            f.write("\n")

        if 'redundancy' in results:
            f.write("REDUNDANCY ANALYSIS:\n")
            f.write("-" * 40 + "\n")
            red = results['redundancy']
            f.write(f"  Output entropy: {red.get('output_entropy', 'N/A'):.4f} bits\n")
            f.write(f"  Sum of bit entropies: {red.get('sum_bit_entropy', 'N/A'):.4f} bits\n")
            f.write(f"  Redundancy: {red.get('redundancy', 'N/A'):.2%}\n")
            f.write(f"  Unique patterns: {red.get('n_unique_patterns', 'N/A')}\n")
            f.write("\n")

        if 'final_activity' in results:
            f.write("FINAL NETWORK STATE:\n")
            f.write("-" * 40 + "\n")
            f.write(f"  Average activity: {results['final_activity']:.4f}\n")
            f.write(f"  Target activity: {results.get('target_activity', 'N/A')}\n")
            f.write("\n")

        if 'notes' in results:
            f.write("NOTES:\n")
            f.write("-" * 40 + "\n")
            f.write(results['notes'] + "\n")

    print(f"Report saved to {save_path}")
