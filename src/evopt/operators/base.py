import torch
from evopt.operators.kernels import gaussian_mutation_kernel, sbx_crossover_kernel

class VectorizedOperators:
    """
    High-level interface for vectorized genetic operators.
    """
    def __init__(self, config):
        self.config = config

    def mutate(self, population: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        random_mask = torch.rand(population.shape, device=population.device, generator=generator)
        noise = torch.randn(population.shape, device=population.device, generator=generator) * self.config.mutation_sigma

        return gaussian_mutation_kernel(
            population,
            self.config.mutation_rate,
            self.config.mutation_sigma,
            self.config.search_min,
            self.config.search_max,
            random_mask,
            noise
        )

    def crossover(self, population: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        N, D = population.shape
        if N < 2:
            return population

        is_odd = (N % 2 != 0)
        if is_odd:
            work_pop = population[:-1]
            last_ind = population[-1:]
        else:
            work_pop = population

        N_work = work_pop.shape[0]
        parent1 = work_pop[0::2]
        parent2 = work_pop[1::2]

        random_u = torch.rand((N_work // 2, D), device=population.device, generator=generator)
        do_crossover = torch.rand((N_work // 2, 1), device=population.device, generator=generator) < self.config.crossover_rate

        child1, child2 = sbx_crossover_kernel(
            parent1,
            parent2,
            self.config.crossover_rate,
            self.config.crossover_eta,
            self.config.search_min,
            self.config.search_max,
            random_u,
            do_crossover
        )

        new_work_pop = torch.empty_like(work_pop)
        new_work_pop[0::2] = child1
        new_work_pop[1::2] = child2

        if is_odd:
            return torch.cat([new_work_pop, last_ind], dim=0)
        else:
            return new_work_pop
