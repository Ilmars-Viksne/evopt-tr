import torch
from typing import Tuple

@torch.jit.script
def gaussian_mutation_kernel(
    population: torch.Tensor,
    mutation_rate: float,
    sigma: float,
    search_min: float,
    search_max: float,
    random_mask: torch.Tensor,
    noise: torch.Tensor
) -> torch.Tensor:
    """
    JIT-compiled kernel for Gaussian mutation.
    """
    mask = random_mask < mutation_rate
    mutated = population + mask * noise
    return torch.clamp(mutated, search_min, search_max)

@torch.jit.script
def sbx_crossover_kernel(
    parent1: torch.Tensor,
    parent2: torch.Tensor,
    crossover_rate: float,
    eta: float,
    search_min: float,
    search_max: float,
    random_u: torch.Tensor,
    do_crossover: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    JIT-compiled kernel for Simulated Binary Crossover (SBX).
    """
    # beta calculation
    beta = torch.where(
        random_u <= 0.5,
        (2.0 * random_u) ** (1.0 / (eta + 1.0)),
        (1.0 / (2.0 * (1.0 - random_u))) ** (1.0 / (eta + 1.0))
    )

    child1 = 0.5 * ((1.0 + beta) * parent1 + (1.0 - beta) * parent2)
    child2 = 0.5 * ((1.0 - beta) * parent1 + (1.0 + beta) * parent2)

    # Apply crossover mask
    # do_crossover is (N/2, 1)
    res_child1 = torch.where(do_crossover, child1, parent1)
    res_child2 = torch.where(do_crossover, child2, parent2)

    return (
        torch.clamp(res_child1, search_min, search_max),
        torch.clamp(res_child2, search_min, search_max)
    )
