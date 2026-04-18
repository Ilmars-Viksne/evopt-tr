import warnings
import torch
from evopt.core.engine import EvolutionEngine as UnifiedEngine
from evopt.core.config import OptimizerConfig

class GPUDriver:
    """
    Legacy GPU GPUDriver Proxy.
    """
    def __init__(
        self,
        evaluator,
        mutation_op,
        crossover_op,
        mode: str = 'so',
        constraint_strategy: str = 'penalty',
        penalty_factor: float = 1e9,
        population_size: int = 100,
        generations: int = 100,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        warnings.warn(
            "evopt.backends.gpu.driver.GPUDriver is deprecated. "
            "Please use evopt.EvolutionEngine instead.",
            DeprecationWarning,
            stacklevel=2
        )

        # We need to extract dimensions from the evaluator if possible, or wait for run()
        self.evaluator = evaluator
        self.population_size = population_size
        self.generations = generations
        self.device = device
        self.mode = mode
        self.constraint_strategy = constraint_strategy
        self.penalty_factor = penalty_factor

        # Note: In legacy GPUDriver, mutation_rate etc were in the operators.
        # Here we'll try to extract them or use defaults.
        self.mutation_rate = getattr(mutation_op, 'mutation_rate', 0.2)
        self.mutation_sigma = getattr(mutation_op, 'sigma', 0.1)
        self.crossover_rate = getattr(crossover_op, 'crossover_rate', 0.8)

        self.unified_engine = None

    def run(self, initial_population: torch.Tensor):
        N, D = initial_population.shape

        config = OptimizerConfig(
            population_size=N, # Override with actual initial pop size
            dimensions=D,
            generations=self.generations,
            crossover_rate=self.crossover_rate,
            mutation_rate=self.mutation_rate,
            mutation_sigma=self.mutation_sigma,
            device=self.device,
            mode=self.mode,
            constraint_strategy=self.constraint_strategy,
            penalty_factor=self.penalty_factor
        )

        # Legacy evaluator returns (objectives, violations)
        self.unified_engine = UnifiedEngine(config, self.evaluator.evaluate)
        # Override population with initial_population
        self.unified_engine.population = initial_population.to(self.unified_engine.compute.device)

        pop, obj, viol = self.unified_engine.run()

        if self.mode == 'moo':
            # Legacy expected (pop, obj, viol) for Pareto front
            return pop, obj, viol
        else:
            # Legacy expected (best_genes, best_obj, best_viol)
            # Find best
            best_idx = torch.argmin(obj[:, 0])
            return pop[best_idx], obj[best_idx], viol[best_idx]
