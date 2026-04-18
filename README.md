# evopt - Enterprise-grade Evolutionary Algorithm Optimizer

`evopt` is a robust, modular, and extensible framework for solving complex optimization problems using Evolutionary Algorithms (EAs). It features a unified, tensor-first API built on PyTorch, designed to seamlessly scale from local CPU development to massive GPU-accelerated production workloads.

## Key Features

- **Unified Tensor-First Architecture**: Powered by PyTorch, `evopt` treats populations as tensors, enabling massive parallelization across both CPU and GPU.
- **Hardware Abstraction**: Automatically detects and utilizes available hardware (CUDA/CPU) through a specialized `ComputeEngine` with support for Automatic Mixed Precision (AMP).
- **Multi-Objective Optimization (MOO)**: Native support for multi-objective problems using the NSGA-II algorithm.
- **Hybrid Selection Mechanism**: Intelligent selection that automatically switches between Tournament Selection (for SO) and NSGA-II Mating Selection (for MOO).
- **JIT-Compiled Operators**: Genetic operators like SBX Crossover and Gaussian Mutation are JIT-compiled using `torch.jit` for maximum execution speed.
- **Production-Ready**: Built with modern Python (>=3.10), leveraging `Pydantic` for validated configuration and strict type hinting.

## The Algorithm

`evopt` implements a sophisticated evolutionary loop designed for efficiency and convergence:

1.  **Initialization**: Generates an initial population of $N$ individuals within defined search boundaries using a tiered seeding strategy for reproducibility.
2.  **Evaluation**: Vectorized evaluation of objective functions and constraint violations. Supports `VectorizedCPUWrapper` to parallelize non-vectorized Python functions across CPU cores.
3.  **Mating Selection**:
    - **Single-Objective**: Uses Tournament Selection to pick parents based on fitness.
    - **Multi-Objective**: Uses NSGA-II selection based on Non-Dominated Rank and Crowding Distance.
4.  **Variation**:
    - **Crossover**: Vectorized Simulated Binary Crossover (SBX) generates offspring.
    - **Mutation**: Vectorized Gaussian Mutation introduces diversity.
5.  **Survivor Selection**:
    - **Single-Objective**: Implements Elitism, ensuring the best individuals from the combined parent and offspring pool are preserved.
    - **Multi-Objective**: Uses NSGA-II truncation (Non-Dominated Sort + Crowding Distance) to maintain a diverse Pareto front.

## Project Structure

```text
evopt-project/
├── src/
│   └── evopt/
│       ├── core/            # Unified Engine, Config, and Compute Engine
│       ├── operators/       # JIT-compiled kernels (Crossover, Mutation)
│       ├── selection/       # Hybrid Selectors (Tournament, NSGA-II)
│       ├── evaluation/      # Vectorized evaluators and CPU wrappers
│       ├── backends/        # Legacy proxy modules (CPU/GPU)
│       └── cli.py           # Unified CLI entry point
├── examples/                # Example scripts and notebooks
└── tests/                   # Comprehensive test suite
```

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd evopt-project
   ```

2. Install the core package:
   ```bash
   pip install -e .
   ```

3. (Optional) Install GPU support:
   ```bash
   pip install -e ".[gpu]"
   ```

## Usage

### Simple Optimization

```python
import torch
from evopt import EvolutionEngine, OptimizerConfig

# 1. Define your objective function (Tensor-in, Tensor-out)
def sphere_function(population: torch.Tensor):
    # f(x) = sum(x^2), minimize
    objectives = torch.sum(population**2, dim=1, keepdim=True)
    violations = torch.zeros((population.shape[0], 0), device=population.device)
    return objectives, violations

# 2. Configure the optimizer
config = OptimizerConfig(
    population_size=100,
    dimensions=10,
    generations=50,
    device="auto" # Automatically uses CUDA if available
)

# 3. Initialize and run
engine = EvolutionEngine(config, sphere_function)
population, objectives, violations = engine.run()

best_idx = torch.argmin(objectives[:, 0])
print(f"Best Solution: {population[best_idx]}")
print(f"Best Fitness: {objectives[best_idx, 0]}")
```

### Multi-Objective Optimization

Set `mode="moo"` in `OptimizerConfig` to enable NSGA-II for multi-objective problems.

```python
config = OptimizerConfig(
    population_size=100,
    dimensions=2,
    generations=100,
    mode="moo"
)
```

## Testing

Run the test suite using `pytest`:
```bash
pytest
```

## License

This project is licensed under the terms of the LICENSE file included in the repository.

---

*Note: Legacy support for `evopt.backends.cpu` and `evopt.backends.gpu` is maintained via proxy modules, but users are encouraged to migrate to the unified `EvolutionEngine`.*
