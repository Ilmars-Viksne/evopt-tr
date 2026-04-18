import warnings
import torch
import numpy as np
from evopt.core.engine import EvolutionEngine as UnifiedEngine
from evopt.core.config import OptimizerConfig
from evopt.evaluation.base import VectorizedCPUWrapper
from evopt.backends.cpu.core.entities import Individual, EvolutionResult

class EvolutionEngine:
    """
    Legacy CPU EvolutionEngine Proxy.
    """
    def __init__(
        self,
        initialization_strategy,
        fitness_strategy,
        selection_strategy,
        crossover_strategy,
        mutation_strategy,
        population_size: int = 100,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.2,
        generations: int = 100
    ):
        warnings.warn(
            "evopt.backends.cpu.core.engine.EvolutionEngine is deprecated. "
            "Please use evopt.EvolutionEngine instead.",
            DeprecationWarning,
            stacklevel=2
        )

        self.fitness_strategy = fitness_strategy
        # Try to get dimensions from initialization_strategy, or infer from first individual
        if hasattr(initialization_strategy, 'dimensions'):
            self.dimensions = initialization_strategy.dimensions
        else:
            first_pop = initialization_strategy.initialize(1)
            self.dimensions = len(first_pop[0].genes)

        self.config = OptimizerConfig(
            population_size=population_size,
            dimensions=self.dimensions,
            generations=generations,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            device="cpu",
            search_min=getattr(initialization_strategy, 'search_min', -1e9),
            search_max=getattr(initialization_strategy, 'search_max', 1e9)
        )

        self.evaluator = VectorizedCPUWrapper(self._legacy_fitness_wrapper)
        self.engine = UnifiedEngine(self.config, self.evaluator)

    def _legacy_fitness_wrapper(self, genes: np.ndarray) -> float:
        # The legacy CPU engine expects genes as a list and returns fitness to MAXIMIZE.
        # The new engine MINIMIZES.
        return -self.fitness_strategy.evaluate(genes.tolist())

    def run(self) -> EvolutionResult:
        population, objectives, _ = self.engine.run()

        # Find best (new engine minimizes legacy_fitness_wrapper,
        # which means it minimizes -legacy_fitness, i.e., maximizes legacy_fitness)
        best_idx = torch.argmin(objectives[:, 0])
        best_genes = population[best_idx].cpu().numpy().tolist()
        best_fitness = -objectives[best_idx, 0].item()

        best_ind = Individual(genes=best_genes)
        best_ind.fitness = best_fitness

        return EvolutionResult(
            best_individual=best_ind,
            best_fitness=best_fitness,
            generations_completed=self.config.generations
        )
