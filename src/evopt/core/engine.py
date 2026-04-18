import torch
import logging
import time
import random
import numpy as np
from typing import Optional, Tuple, Callable

from evopt.core.config import OptimizerConfig
from evopt.core.compute import ComputeEngine
from evopt.operators.base import VectorizedOperators
from evopt.selection.base import HybridSelector, NSGA2SurvivorSelector
from evopt.evaluation.base import TensorEvaluator

logger = logging.getLogger(__name__)

class EvolutionEngine:
    """
    The Unified Enterprise-Grade Evolutionary Algorithm Engine.
    """
    def __init__(self, config: OptimizerConfig, evaluator: Callable):
        self.config = config
        self.compute = ComputeEngine(device=config.device, use_amp=config.use_amp)
        self.evaluator = TensorEvaluator(evaluator)
        self.operators = VectorizedOperators(config)
        self.selector = HybridSelector(mode=config.mode)

        if config.mode == "moo":
            self.survivor_selector = NSGA2SurvivorSelector()

        # Initialize Seeding
        self._set_seed(config.seed)

        # Initialize Population
        self.population = self._initialize_population()

        logger.info(f"EvolutionEngine initialized with population size {config.population_size} and {config.dimensions} dimensions.")

    def _set_seed(self, seed: Optional[int]):
        """Tiered Seeding Mechanism."""
        if seed is not None:
            self.seed = seed
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            self.generator = torch.Generator(device=self.compute.device).manual_seed(seed)
            logger.info(f"Global and local seeds set to {seed}.")
        else:
            self.generator = torch.Generator(device=self.compute.device)
            self.seed = None

    def _initialize_population(self) -> torch.Tensor:
        """Initializes the population on the target device."""
        # Random initialization between search_min and search_max
        span = self.config.search_max - self.config.search_min
        pop = torch.rand(
            (self.config.population_size, self.config.dimensions),
            device=self.compute.device,
            generator=self.generator
        ) * span + self.config.search_min
        return pop

    def _prepare_fitness(self, objectives: torch.Tensor, violations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Processes objectives and violations based on constraint_strategy.
        """
        if self.config.constraint_strategy == "penalty" and violations.shape[1] > 0:
            total_violation = torch.sum(violations, dim=1, keepdim=True)
            adjusted_objectives = objectives + total_violation * self.config.penalty_factor
            return adjusted_objectives, torch.zeros((objectives.shape[0], 0), device=self.compute.device)

        elif self.config.constraint_strategy == "objective" and violations.shape[1] > 0:
            total_violation = torch.sum(violations, dim=1, keepdim=True)
            adjusted_objectives = torch.cat([objectives, total_violation], dim=1)
            return adjusted_objectives, torch.zeros((objectives.shape[0], 0), device=self.compute.device)

        return objectives, violations

    def run(self):
        """
        Executes the main evolutionary loop.
        """
        logger.info(f"Starting evolution for {self.config.generations} generations.")

        population = self.population

        with torch.inference_mode():
            with self.compute.get_autocast_context():
                # Initial evaluation
                objectives, violations = self.evaluator.evaluate(population)
                curr_obj, curr_viol = self._prepare_fitness(objectives, violations)

                for gen in range(self.config.generations):
                    start_time = time.time()

                    # 1. Selection
                    parents = self.selector.select(population, curr_obj, curr_viol, self.generator)

                    # 2. Crossover & Mutation
                    offspring = self.operators.crossover(parents, self.generator)
                    offspring = self.operators.mutate(offspring, self.generator)

                    # 3. Evaluation
                    off_objectives, off_violations = self.evaluator.evaluate(offspring)
                    off_curr_obj, off_curr_viol = self._prepare_fitness(off_objectives, off_violations)

                    # 4. Survivor Selection
                    if self.config.mode == "moo":
                        combined_pop = torch.cat([population, offspring], dim=0)
                        combined_obj = torch.cat([curr_obj, off_curr_obj], dim=0)
                        combined_viol = torch.cat([curr_viol, off_curr_viol], dim=0)

                        population, curr_obj, curr_viol = self.survivor_selector.select(combined_pop, combined_obj, combined_viol)
                    else:
                        # Elitism for SO: Keep best overall
                        combined_pop = torch.cat([population, offspring], dim=0)
                        combined_obj = torch.cat([curr_obj, off_curr_obj], dim=0)

                        # Find top population_size individuals
                        _, top_indices = torch.topk(combined_obj[:, 0], self.config.population_size, largest=False)
                        population = combined_pop[top_indices]
                        curr_obj = combined_obj[top_indices]
                        curr_viol = torch.zeros((self.config.population_size, 0), device=self.compute.device)

                    if (gen + 1) % 10 == 0 or gen == 0:
                        best_fitness = curr_obj[:, 0].min().item()
                        logger.info(f"Gen {gen+1}/{self.config.generations} | Best Fitness: {best_fitness:.6f} | Time: {time.time()-start_time:.4f}s")

                self.compute.cleanup()

        self.population = population
        return population, curr_obj, curr_viol
