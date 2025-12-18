"""
Core implementation of the Földiák (1990) network.

The network consists of:
- Feedforward Hebbian connections (Q) from inputs to output units
- Lateral anti-Hebbian inhibitory connections (W) between output units
- Adaptive thresholds (t) for each output unit

Key equations from the paper:

    Network dynamics (differential equation):
        dy*/dt = f(Σ q_ij*x_j + Σ w_ij*y_j* - t_i) - y*
        where f(u) = 1/(1 + exp(-λu))

    Learning rules:
        Anti-Hebbian:  Δw_ij = -α(y_i*y_j - p²)
        Hebbian:       Δq_ij = β*y_i*(x_j - q_ij)
        Threshold:     Δt_i  = γ(y_i - p)
"""

import numpy as np
from scipy.integrate import odeint
from typing import Tuple, Optional, List
import warnings


class FoldiakNetwork:
    """
    Implements the Földiák (1990) sparse coding network.

    The network learns to form sparse, decorrelated representations
    through a combination of:
    1. Hebbian learning on feedforward weights (detecting "suspicious coincidences")
    2. Anti-Hebbian learning on lateral weights (reducing correlations between outputs)
    3. Threshold adaptation (maintaining target sparsity)

    Parameters
    ----------
    n_inputs : int
        Number of input units (m in the paper)
    n_outputs : int
        Number of output units (n in the paper)
    alpha : float
        Learning rate for anti-Hebbian lateral weights (α)
    beta : float
        Learning rate for Hebbian feedforward weights (β)
    gamma : float
        Learning rate for threshold adaptation (γ)
    lam : float
        Steepness parameter for sigmoid activation (λ)
    p : float
        Target probability of unit activation (sparsity level)
    """

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        alpha: float = 0.1,
        beta: float = 0.02,
        gamma: float = 0.02,
        lam: float = 10.0,
        p: float = 0.125
    ):
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.lam = lam
        self.p = p

        # Initialize feedforward weights Q (from inputs to outputs)
        # Paper: "Selected from a uniform distribution on [0, 1] and
        # normalised to unit length (Σ_j q_ij² = 1)"
        self.Q = np.random.uniform(0, 1, (n_outputs, n_inputs))
        self._normalize_feedforward_weights()

        # Initialize lateral weights W (between output units)
        # Paper: "the feedback weights are 0"
        self.W = np.zeros((n_outputs, n_outputs))

        # Initialize thresholds
        # Will be set during threshold stabilization phase
        self.thresholds = np.zeros(n_outputs)

        # For tracking learning progress
        self.training_history = {
            'Q': [],
            'W': [],
            'thresholds': [],
            'outputs': []
        }

    def _normalize_feedforward_weights(self):
        """Normalize feedforward weight vectors to unit length."""
        norms = np.sqrt(np.sum(self.Q ** 2, axis=1, keepdims=True))
        norms = np.maximum(norms, 1e-8)  # Avoid division by zero
        self.Q = self.Q / norms

    def sigmoid(self, u: np.ndarray) -> np.ndarray:
        """
        Sigmoid activation function.

        f(u) = 1 / (1 + exp(-λu))

        Parameters
        ----------
        u : np.ndarray
            Input to the activation function

        Returns
        -------
        np.ndarray
            Activated values in range (0, 1)
        """
        # Clip to avoid overflow
        u_clipped = np.clip(self.lam * u, -500, 500)
        return 1.0 / (1.0 + np.exp(-u_clipped))

    def _dynamics(self, y_star: np.ndarray, t: float, x: np.ndarray) -> np.ndarray:
        """
        Compute the dynamics of the network for settling to equilibrium.

        dy*/dt = f(Σ q_ij*x_j + Σ w_ij*y_j* - t_i) - y*

        Parameters
        ----------
        y_star : np.ndarray
            Current state of output units
        t : float
            Time (not used, but required by odeint)
        x : np.ndarray
            Input pattern

        Returns
        -------
        np.ndarray
            Rate of change of output units
        """
        # Feedforward input: Σ q_ij * x_j
        feedforward = self.Q @ x

        # Lateral feedback: Σ w_ij * y_j*
        lateral = self.W @ y_star

        # Total input to each unit
        total_input = feedforward + lateral - self.thresholds

        # Compute derivative
        dy_dt = self.sigmoid(total_input) - y_star

        return dy_dt

    def compute_output(
        self,
        x: np.ndarray,
        t_max: float = 50.0,
        n_steps: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the network output for a given input pattern.

        The network settles to equilibrium by solving the differential equation,
        then outputs are rounded to binary values.

        Parameters
        ----------
        x : np.ndarray
            Input pattern (shape: n_inputs)
        t_max : float
            Maximum time for settling dynamics
        n_steps : int
            Number of time steps for integration

        Returns
        -------
        y_binary : np.ndarray
            Binary output (0 or 1 for each unit)
        y_continuous : np.ndarray
            Continuous output values at equilibrium
        """
        # Initial state: start from 0.5 (midpoint)
        y0 = 0.5 * np.ones(self.n_outputs)

        # Time points for integration
        t_span = np.linspace(0, t_max, n_steps)

        # Solve the differential equation
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solution = odeint(self._dynamics, y0, t_span, args=(x,))

        # Get equilibrium state (final time point)
        y_star = solution[-1]

        # Round to binary: y_i = 1 if y_i* > 0.5, else 0
        y_binary = (y_star > 0.5).astype(float)

        return y_binary, y_star

    def learn(self, x: np.ndarray, y: np.ndarray):
        """
        Apply learning rules to update weights and thresholds.

        Anti-Hebbian rule: Δw_ij = -α(y_i*y_j - p²)
            (if i=j or w_ij > 0 then w_ij := 0)

        Hebbian rule: Δq_ij = β*y_i*(x_j - q_ij)

        Threshold modification: Δt_i = γ(y_i - p)

        Parameters
        ----------
        x : np.ndarray
            Input pattern
        y : np.ndarray
            Output pattern (binary)
        """
        # Anti-Hebbian rule for lateral weights
        # Δw_ij = -α(y_i*y_j - p²)
        y_outer = np.outer(y, y)  # y_i * y_j
        delta_W = -self.alpha * (y_outer - self.p ** 2)

        # Update lateral weights
        self.W += delta_W

        # Constraints: w_ii = 0 (no self-connections)
        np.fill_diagonal(self.W, 0)

        # Constraints: w_ij must be <= 0 (inhibitory only)
        self.W = np.minimum(self.W, 0)

        # Hebbian rule for feedforward weights
        # Δq_ij = β*y_i*(x_j - q_ij)
        # This can be written as: ΔQ = β * outer(y, x - Q_row)
        for i in range(self.n_outputs):
            self.Q[i] += self.beta * y[i] * (x - self.Q[i])

        # Threshold modification
        # Δt_i = γ(y_i - p)
        self.thresholds += self.gamma * (y - self.p)

    def stabilize_thresholds(
        self,
        patterns: np.ndarray,
        n_cycles: int = 100,
        gamma_stab: float = 0.1
    ):
        """
        Pre-training phase to stabilize thresholds before main learning.

        Paper: "Thresholds were allowed to reach stable values by running
        the network with α = β = 0, γ = 0.1 for 100 cycles before training"

        Parameters
        ----------
        patterns : np.ndarray
            Training patterns (shape: n_patterns x n_inputs)
        n_cycles : int
            Number of cycles to run
        gamma_stab : float
            Learning rate for threshold stabilization
        """
        # Store original learning rates
        orig_alpha, orig_beta, orig_gamma = self.alpha, self.beta, self.gamma

        # Set rates for threshold stabilization
        self.alpha = 0
        self.beta = 0
        self.gamma = gamma_stab

        n_patterns = patterns.shape[0]

        for _ in range(n_cycles):
            # Present random pattern
            idx = np.random.randint(0, n_patterns)
            x = patterns[idx]

            # Compute output
            y, _ = self.compute_output(x)

            # Only update thresholds
            self.thresholds += self.gamma * (y - self.p)

        # Restore original learning rates
        self.alpha, self.beta, self.gamma = orig_alpha, orig_beta, orig_gamma

    def train(
        self,
        patterns: np.ndarray,
        n_trials: int,
        record_interval: int = 100,
        verbose: bool = True
    ) -> dict:
        """
        Train the network on a set of patterns.

        Parameters
        ----------
        patterns : np.ndarray
            Training patterns (shape: n_patterns x n_inputs)
        n_trials : int
            Number of learning trials
        record_interval : int
            Interval for recording training history
        verbose : bool
            Whether to print progress

        Returns
        -------
        dict
            Training history containing snapshots of weights and outputs
        """
        n_patterns = patterns.shape[0]

        # Clear history
        self.training_history = {
            'Q': [],
            'W': [],
            'thresholds': [],
            'trial': [],
            'avg_activity': []
        }

        for trial in range(n_trials):
            # Select random pattern
            idx = np.random.randint(0, n_patterns)
            x = patterns[idx]

            # Compute output
            y, y_continuous = self.compute_output(x)

            # Apply learning rules
            self.learn(x, y)

            # Record history at intervals
            if trial % record_interval == 0:
                self.training_history['Q'].append(self.Q.copy())
                self.training_history['W'].append(self.W.copy())
                self.training_history['thresholds'].append(self.thresholds.copy())
                self.training_history['trial'].append(trial)

                # Compute average activity over all patterns
                avg_act = self._compute_average_activity(patterns)
                self.training_history['avg_activity'].append(avg_act)

                if verbose:
                    print(f"Trial {trial}/{n_trials}, Avg activity: {avg_act:.3f} (target: {self.p:.3f})")

        # Final recording
        self.training_history['Q'].append(self.Q.copy())
        self.training_history['W'].append(self.W.copy())
        self.training_history['thresholds'].append(self.thresholds.copy())
        self.training_history['trial'].append(n_trials)

        return self.training_history

    def _compute_average_activity(self, patterns: np.ndarray) -> float:
        """Compute average output activity across all patterns."""
        total_activity = 0.0
        for x in patterns:
            y, _ = self.compute_output(x)
            total_activity += np.mean(y)
        return total_activity / len(patterns)

    def encode(self, patterns: np.ndarray) -> np.ndarray:
        """
        Encode a batch of patterns using the trained network.

        Parameters
        ----------
        patterns : np.ndarray
            Input patterns (shape: n_patterns x n_inputs)

        Returns
        -------
        np.ndarray
            Binary output codes (shape: n_patterns x n_outputs)
        """
        outputs = []
        for x in patterns:
            y, _ = self.compute_output(x)
            outputs.append(y)
        return np.array(outputs)

    def compute_correlation_matrix(self, patterns: np.ndarray) -> np.ndarray:
        """
        Compute correlation matrix of outputs for given patterns.

        Parameters
        ----------
        patterns : np.ndarray
            Input patterns

        Returns
        -------
        np.ndarray
            Correlation matrix of outputs
        """
        outputs = self.encode(patterns)

        # Center outputs
        outputs_centered = outputs - np.mean(outputs, axis=0)

        # Compute correlation
        n = outputs.shape[0]
        cov = (outputs_centered.T @ outputs_centered) / n

        # Normalize to get correlation
        std = np.sqrt(np.diag(cov))
        std = np.maximum(std, 1e-8)  # Avoid division by zero
        corr = cov / np.outer(std, std)

        return corr

    def compute_redundancy(self, patterns: np.ndarray) -> dict:
        """
        Compute redundancy measures as described in the paper.

        R = [e(A, b) - E(A)] / E(A)

        where:
        - e(A, b) = sum of individual bit entropies
        - E(A) = entropy of the input distribution

        Parameters
        ----------
        patterns : np.ndarray
            Input patterns

        Returns
        -------
        dict
            Dictionary containing entropy and redundancy measures
        """
        outputs = self.encode(patterns)
        n_patterns, n_bits = outputs.shape

        # Compute bit probabilities
        bit_probs = np.mean(outputs, axis=0)

        # Compute sum of individual bit entropies: e(A, b)
        def entropy(p):
            if p <= 0 or p >= 1:
                return 0
            return -p * np.log2(p) - (1 - p) * np.log2(1 - p)

        bit_entropies = np.array([entropy(p) for p in bit_probs])
        sum_bit_entropy = np.sum(bit_entropies)

        # Compute output pattern entropy (unique patterns)
        unique_patterns, counts = np.unique(outputs, axis=0, return_counts=True)
        probs = counts / n_patterns
        output_entropy = -np.sum(probs * np.log2(probs + 1e-10))

        # Redundancy
        if output_entropy > 0:
            redundancy = (sum_bit_entropy - output_entropy) / output_entropy
        else:
            redundancy = float('inf')

        return {
            'bit_probabilities': bit_probs,
            'sum_bit_entropy': sum_bit_entropy,
            'output_entropy': output_entropy,
            'redundancy': redundancy,
            'n_unique_patterns': len(unique_patterns)
        }

    def get_receptive_fields(self) -> np.ndarray:
        """
        Get the receptive fields (feedforward weights) of all units.

        Returns
        -------
        np.ndarray
            Feedforward weight matrix Q (shape: n_outputs x n_inputs)
        """
        return self.Q.copy()
