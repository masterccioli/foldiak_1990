# Földiák (1990) - Sparse Representations by Local Anti-Hebbian Learning

This project implements the neural network model from:

> Földiák, P. (1990). **Forming sparse representations by local anti-Hebbian learning.**
> *Biological Cybernetics*, 64, 165-170.

## Overview

The paper introduces a network that learns sparse, decorrelated representations through a combination of:

1. **Hebbian learning** on feedforward connections (detecting "suspicious coincidences")
2. **Anti-Hebbian learning** on lateral connections (reducing correlations between outputs)
3. **Threshold adaptation** (maintaining target sparsity)

## Network Architecture

```
    x₁ ──────┐
    x₂ ──────┼─── Q (Hebbian) ───> y₁ ←──┐
     ⋮       │                     y₂ ←──┼── W (anti-Hebbian)
    xₘ ──────┘                      ⋮    │     lateral inhibition
                                   yₙ ←──┘
```

- **Inputs (x)**: m input units
- **Outputs (y)**: n output units with sigmoid activation
- **Q**: Feedforward weights (Hebbian excitatory)
- **W**: Lateral weights (anti-Hebbian inhibitory)
- **t**: Adaptive thresholds

## Key Equations

### Network Dynamics

The output is computed by settling a differential equation:

```
dy*/dt = f(Σⱼ qᵢⱼxⱼ + Σⱼ wᵢⱼy*ⱼ - tᵢ) - y*
```

where f(u) = 1/(1 + exp(-λu)) is the sigmoid activation.

### Learning Rules

**Anti-Hebbian rule** (decorrelation):
```
Δwᵢⱼ = -α(yᵢyⱼ - p²)
```
(with constraints: wᵢᵢ = 0, wᵢⱼ ≤ 0)

**Hebbian rule** (feature detection):
```
Δqᵢⱼ = β·yᵢ·(xⱼ - qᵢⱼ)
```

**Threshold adaptation** (sparsity control):
```
Δtᵢ = γ(yᵢ - p)
```

Where:
- α, β, γ are learning rates
- p is the target probability of unit activation (sparsity)

## Implemented Examples

### Example 1: Learning Lines

Random horizontal and vertical lines on an 8×8 grid. The network learns to detect individual lines as features.

**Parameters:**
- α = 0.1, β = γ = 0.02, λ = 10, p = 1/8
- 16 output units (matching 16 possible lines)

### Example 2: Learning the Alphabet

Letters on an 8×15 raster, presented with English text frequencies. The network learns sparse codes that preserve information while reducing redundancy.

**Parameters:**
- α = 0.01, β = 0.001, γ = 0.01, λ = 10, p = 0.1
- 16 output units

**Key Results:**
- ~97% of input information preserved
- Redundancy reduced from ~456% to ~39%
- Frequent letters get codes with fewer active bits

## Project Structure

```
foldiak_1990/
├── src/
│   ├── __init__.py
│   ├── network.py         # Core FoldiakNetwork implementation
│   ├── utils.py           # Pattern generation utilities
│   └── visualization.py   # Plotting functions
├── examples/
│   ├── example1_lines.py  # Lines experiment
│   └── example2_alphabet.py  # Alphabet experiment
├── run_experiments.py     # Main entry point
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

Results are saved to `results/` when running experiments.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run both examples
python run_experiments.py
```

Results will be saved to the `results/` directory.

## Usage

```bash
# Run both examples
python run_experiments.py

# Run only lines example
python run_experiments.py --lines

# Run only alphabet example
python run_experiments.py --alphabet

# Set random seed
python run_experiments.py --seed 123

# Reduce output verbosity
python run_experiments.py --quiet
```

## Dependencies

- numpy >= 1.20.0
- scipy >= 1.7.0
- matplotlib >= 3.4.0

## Understanding Hebbian vs Anti-Hebbian Learning

### Hebbian Learning (Feedforward Weights Q)

"Neurons that fire together, wire together."

- **Purpose**: Detect frequently co-occurring input patterns
- **Effect**: When output unit yᵢ is active, strengthen connections from active inputs
- **Result**: Units become selective for specific input features

### Anti-Hebbian Learning (Lateral Weights W)

"Neurons that fire together, inhibit each other."

- **Purpose**: Decorrelate output units
- **Effect**: When two outputs are frequently co-active, increase inhibition between them
- **Result**: Reduces redundancy; different units represent different features

### Threshold Adaptation

- **Purpose**: Maintain target sparsity level
- **Effect**: Frequently active units raise their threshold; inactive units lower it
- **Result**: All units participate, achieving desired sparsity p

## Biological Relevance

The model demonstrates principles that may underlie cortical processing:

1. **Sparse coding**: Representing information with few active neurons (efficient)
2. **Decorrelation**: Reducing statistical dependencies between neurons
3. **Local learning rules**: All information needed for synaptic modification is locally available
4. **Unsupervised learning**: No external teacher required; learns from input statistics

## References

- Barlow, H. B. (1961). Possible principles underlying the transformations of sensory messages.
- Barlow, H. B. (1989). Unsupervised learning. *Neural Computation*, 1, 295-311.
- Hebb, D. O. (1949). *The Organization of Behavior*. Wiley.
- Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities.
