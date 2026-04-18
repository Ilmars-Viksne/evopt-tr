import torch
import numpy as np
from typing import Callable, Tuple
from multiprocessing import Pool, cpu_count

class VectorizedCPUWrapper:
    """
    Wraps a CPU-bound, individual-based fitness function into a vectorized API.
    Uses multiprocessing to bypass the GIL.
    """
    def __init__(self, fitness_func: Callable[[np.ndarray], float], num_workers: int = -1):
        self.fitness_func = fitness_func
        self.num_workers = num_workers if num_workers > 0 else cpu_count()

    def __call__(self, population_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Move to CPU and convert to numpy
        pop_np = population_tensor.detach().cpu().numpy()

        # Use multiprocessing Pool to evaluate individuals in parallel
        with Pool(processes=self.num_workers) as pool:
            results = pool.map(self.fitness_func, [pop_np[i] for i in range(pop_np.shape[0])])

        # Convert results back to tensor
        objectives = torch.tensor(results, device=population_tensor.device).unsqueeze(1)
        violations = torch.zeros((population_tensor.shape[0], 0), device=population_tensor.device)

        return objectives, violations

class TensorEvaluator:
    """
    Handles evaluation of populations, supporting both native tensor functions
    and wrapped CPU functions.
    """
    def __init__(self, evaluation_func: Callable):
        self.evaluation_func = evaluation_func

    def evaluate(self, population: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Executes the evaluation function.
        Expects a function that takes (N, D) tensor and returns (objectives, violations).
        """
        return self.evaluation_func(population)
