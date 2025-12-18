"""
Földiák (1990) - Forming sparse representations by local anti-Hebbian learning

This package implements the neural network model from:
Földiák, P. (1990). Forming sparse representations by local anti-Hebbian learning.
Biological Cybernetics, 64, 165-170.

The model demonstrates how a layer of Hebbian units with anti-Hebbian lateral
connections can learn sparse, decorrelated representations of input patterns.
"""

from .network import FoldiakNetwork
from .utils import generate_line_patterns, generate_alphabet_patterns

__all__ = ['FoldiakNetwork', 'generate_line_patterns', 'generate_alphabet_patterns']
