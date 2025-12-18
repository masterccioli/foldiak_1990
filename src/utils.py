"""
Utility functions for generating input patterns and visualization.

This module provides:
1. Pattern generators for the two examples in the paper:
   - Random horizontal/vertical lines on 8x8 grid (Example 1)
   - Alphabet letters on 8x15 raster (Example 2)
2. Visualization utilities for receptive fields and learning progress
"""

import numpy as np
from typing import Tuple, List, Optional
import string


def generate_line_patterns(
    n_patterns: int,
    grid_size: int = 8,
    line_prob: float = 0.125,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate random horizontal and vertical line patterns.

    From the paper (Example 1):
    "On an 8x8 grid, each of the 16 possible lines are drawn with a
    fixed probability (1/8) independently from all the others. Pixels
    that are part of a drawn line have the value 1, all others are 0."

    Parameters
    ----------
    n_patterns : int
        Number of patterns to generate
    grid_size : int
        Size of the grid (default 8 for 8x8)
    line_prob : float
        Probability of drawing each line (default 1/8)
    seed : int, optional
        Random seed for reproducibility

    Returns
    -------
    patterns : np.ndarray
        Generated patterns (shape: n_patterns x grid_size^2)
    line_indicators : np.ndarray
        Binary indicators for which lines are present
        (shape: n_patterns x 2*grid_size)
    """
    if seed is not None:
        np.random.seed(seed)

    n_pixels = grid_size * grid_size
    n_lines = 2 * grid_size  # horizontal + vertical lines

    patterns = np.zeros((n_patterns, n_pixels))
    line_indicators = np.zeros((n_patterns, n_lines))

    for i in range(n_patterns):
        grid = np.zeros((grid_size, grid_size))

        # Randomly draw each line with given probability
        for line_idx in range(n_lines):
            if np.random.random() < line_prob:
                line_indicators[i, line_idx] = 1

                if line_idx < grid_size:
                    # Horizontal line
                    grid[line_idx, :] = 1
                else:
                    # Vertical line
                    col_idx = line_idx - grid_size
                    grid[:, col_idx] = 1

        patterns[i] = grid.flatten()

    return patterns, line_indicators


def generate_all_single_lines(grid_size: int = 8) -> np.ndarray:
    """
    Generate patterns with exactly one line each (for testing).

    Parameters
    ----------
    grid_size : int
        Size of the grid

    Returns
    -------
    np.ndarray
        Patterns for all 16 single lines (shape: 16 x 64)
    """
    n_lines = 2 * grid_size
    n_pixels = grid_size * grid_size
    patterns = np.zeros((n_lines, n_pixels))

    for line_idx in range(n_lines):
        grid = np.zeros((grid_size, grid_size))

        if line_idx < grid_size:
            # Horizontal line
            grid[line_idx, :] = 1
        else:
            # Vertical line
            col_idx = line_idx - grid_size
            grid[:, col_idx] = 1

        patterns[line_idx] = grid.flatten()

    return patterns


# English letter frequencies (approximate, from typical English text)
# Based on values similar to those used in Barlow et al. (1989)
ENGLISH_LETTER_FREQS = {
    ' ': 0.1831,  # space is most common
    'e': 0.1026,
    't': 0.0751,
    'a': 0.0653,
    'o': 0.0616,
    'i': 0.0567,
    'n': 0.0574,
    's': 0.0508,
    'h': 0.0492,
    'r': 0.0498,
    'l': 0.0331,
    'd': 0.0328,
    'c': 0.0223,
    'u': 0.0228,
    'm': 0.0202,
    'w': 0.0170,
    'f': 0.0182,
    'g': 0.0162,
    'y': 0.0152,
    'p': 0.0150,
    'b': 0.0127,
    'v': 0.0079,
    'k': 0.0056,
    'j': 0.0010,
    'x': 0.0013,
    'q': 0.0008,
    'z': 0.0005,
}


def create_bitmap_font() -> dict:
    """
    Create simple 8x15 bitmap representations of ASCII characters.

    Returns a dictionary mapping characters to their bitmap arrays.
    """
    font = {}

    # Define characters using simple 8x15 bitmaps
    # Each character is defined as a list of 15 rows, each row is 8 bits

    # Space
    font[' '] = np.zeros((15, 8))

    # Lowercase letters - simplified blocky font
    font['a'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,1,1,1,1,1,0,0],
        [0,0,0,0,0,1,1,0],
        [0,1,1,1,1,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,1,1,1,0],
        [0,1,1,1,0,1,1,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['b'] = np.array([
        [0,0,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,1,1,1,1,0,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,1,1,1,1,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['c'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,1,1,1,1,1,0,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,1,1,0],
        [0,1,1,1,1,1,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['d'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,1,1,0],
        [0,0,0,0,0,1,1,0],
        [0,0,0,0,0,1,1,0],
        [0,1,1,1,1,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [0,1,1,1,1,1,1,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['e'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,1,1,1,1,1,0,0],
        [1,1,0,0,0,1,1,0],
        [1,1,1,1,1,1,1,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,1,1,0],
        [0,1,1,1,1,1,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['f'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,1,1,1,0,0],
        [0,0,1,1,0,0,0,0],
        [0,0,1,1,0,0,0,0],
        [1,1,1,1,1,1,0,0],
        [0,0,1,1,0,0,0,0],
        [0,0,1,1,0,0,0,0],
        [0,0,1,1,0,0,0,0],
        [0,0,1,1,0,0,0,0],
        [0,0,1,1,0,0,0,0],
        [0,0,1,1,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['g'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,1,1,1,1,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [0,1,1,1,1,1,1,0],
        [0,0,0,0,0,1,1,0],
        [0,0,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [0,1,1,1,1,1,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['h'] = np.array([
        [0,0,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,1,1,1,1,0,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['i'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,1,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,1,1,1,1,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['j'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,1,1,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,1,1,1,0,0],
        [0,0,0,0,1,1,0,0],
        [0,0,0,0,1,1,0,0],
        [0,0,0,0,1,1,0,0],
        [0,0,0,0,1,1,0,0],
        [0,0,0,0,1,1,0,0],
        [0,0,0,0,1,1,0,0],
        [1,1,0,0,1,1,0,0],
        [0,1,1,1,1,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['k'] = np.array([
        [0,0,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,1,1,0,0],
        [1,1,0,1,1,0,0,0],
        [1,1,1,1,0,0,0,0],
        [1,1,1,1,0,0,0,0],
        [1,1,0,1,1,0,0,0],
        [1,1,0,0,1,1,0,0],
        [1,1,0,0,0,1,1,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['l'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,1,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,1,1,1,1,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['m'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [1,0,1,1,1,0,0,0],
        [1,1,0,1,0,1,1,0],
        [1,1,0,1,0,1,1,0],
        [1,1,0,1,0,1,1,0],
        [1,1,0,1,0,1,1,0],
        [1,1,0,1,0,1,1,0],
        [1,1,0,1,0,1,1,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['n'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [1,1,1,1,1,1,0,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['o'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,1,1,1,1,1,0,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [0,1,1,1,1,1,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['p'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [1,1,1,1,1,1,0,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,1,1,1,1,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['q'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,1,1,1,1,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [0,1,1,1,1,1,1,0],
        [0,0,0,0,0,1,1,0],
        [0,0,0,0,0,1,1,0],
        [0,0,0,0,0,1,1,0],
        [0,0,0,0,0,1,1,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['r'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [1,1,0,1,1,1,0,0],
        [1,1,1,0,0,1,1,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['s'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,1,1,1,1,1,1,0],
        [1,1,0,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [0,1,1,1,1,1,0,0],
        [0,0,0,0,0,1,1,0],
        [0,0,0,0,0,1,1,0],
        [1,1,1,1,1,1,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['t'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [1,1,1,1,1,1,1,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,0,0,1,1,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['u'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,1,1,1,0],
        [0,1,1,1,0,1,1,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['v'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [0,1,1,0,1,1,0,0],
        [0,1,1,0,1,1,0,0],
        [0,0,1,1,1,0,0,0],
        [0,0,1,1,1,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['w'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,1,0,1,1,0],
        [1,1,0,1,0,1,1,0],
        [1,1,0,1,0,1,1,0],
        [1,1,1,1,1,1,1,0],
        [0,1,1,0,1,1,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['x'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [1,1,0,0,0,1,1,0],
        [0,1,1,0,1,1,0,0],
        [0,0,1,1,1,0,0,0],
        [0,0,0,1,0,0,0,0],
        [0,0,1,1,1,0,0,0],
        [0,1,1,0,1,1,0,0],
        [1,1,0,0,0,1,1,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['y'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [0,1,1,1,1,1,1,0],
        [0,0,0,0,0,1,1,0],
        [0,0,0,0,0,1,1,0],
        [1,1,0,0,0,1,1,0],
        [0,1,1,1,1,1,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    font['z'] = np.array([
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [1,1,1,1,1,1,1,0],
        [0,0,0,0,1,1,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,1,1,0,0,0,0],
        [0,1,1,0,0,0,0,0],
        [1,1,0,0,0,0,0,0],
        [1,1,1,1,1,1,1,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0],
    ])

    return font


def generate_alphabet_patterns(
    n_patterns: int,
    letter_freqs: Optional[dict] = None,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, List[str]]:
    """
    Generate letter patterns sampled according to English text frequencies.

    From the paper (Example 2):
    "The input patterns in this example consist of images of letters
    presented in a fixed position on an 8x15 raster. During training,
    letters were presented in random order with the same probabilities
    as they appeared in a piece of English text."

    Parameters
    ----------
    n_patterns : int
        Number of patterns to generate
    letter_freqs : dict, optional
        Dictionary mapping characters to probabilities
    seed : int, optional
        Random seed for reproducibility

    Returns
    -------
    patterns : np.ndarray
        Generated patterns (shape: n_patterns x 120)
    labels : list
        Character labels for each pattern
    """
    if seed is not None:
        np.random.seed(seed)

    if letter_freqs is None:
        letter_freqs = ENGLISH_LETTER_FREQS

    # Create font
    font = create_bitmap_font()

    # Filter to available characters
    available_chars = list(font.keys())
    char_probs = []
    chars = []

    for char in available_chars:
        if char in letter_freqs:
            chars.append(char)
            char_probs.append(letter_freqs[char])

    # Normalize probabilities
    char_probs = np.array(char_probs)
    char_probs = char_probs / char_probs.sum()

    # Sample characters
    labels = np.random.choice(chars, size=n_patterns, p=char_probs)

    # Generate patterns
    patterns = []
    for char in labels:
        bitmap = font[char].flatten()
        patterns.append(bitmap)

    patterns = np.array(patterns)

    # Normalize to unit length (as mentioned in the paper)
    norms = np.sqrt(np.sum(patterns ** 2, axis=1, keepdims=True))
    norms = np.maximum(norms, 1e-8)  # Avoid division by zero
    patterns = patterns / norms

    return patterns, list(labels)


def get_unique_alphabet_patterns() -> Tuple[np.ndarray, List[str]]:
    """
    Get all unique letter patterns (one per character).

    Returns
    -------
    patterns : np.ndarray
        All letter patterns (shape: n_chars x 120)
    labels : list
        Character labels
    """
    font = create_bitmap_font()

    patterns = []
    labels = []

    for char, bitmap in sorted(font.items()):
        patterns.append(bitmap.flatten())
        labels.append(char)

    patterns = np.array(patterns)

    # Normalize to unit length
    norms = np.sqrt(np.sum(patterns ** 2, axis=1, keepdims=True))
    norms = np.maximum(norms, 1e-8)
    patterns = patterns / norms

    return patterns, labels
