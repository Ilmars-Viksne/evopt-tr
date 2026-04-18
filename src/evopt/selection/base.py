import torch
from typing import Tuple, List, Optional
from evopt.backends.gpu.selection import fast_non_dominated_sort, compute_crowding_distance

class HybridSelector:
    """
    Intelligent selector that switches between Tournament (SO) and NSGA-II (MOO).
    """
    def __init__(self, mode: str = "so", tournament_size: int = 2):
        self.mode = mode
        self.tournament_size = tournament_size

    def select(
        self,
        population: torch.Tensor,
        objectives: torch.Tensor,
        violations: torch.Tensor,
        generator: torch.Generator
    ) -> torch.Tensor:
        if self.mode == "so":
            return self._tournament_selection(population, objectives, violations, generator)
        else:
            return self._nsga2_selection(population, objectives, violations, generator)

    def _tournament_selection(
        self,
        population: torch.Tensor,
        objectives: torch.Tensor,
        violations: torch.Tensor,
        generator: torch.Generator
    ) -> torch.Tensor:
        N = population.shape[0]
        # For SO, we assume objectives[:, 0] is the fitness to minimize.
        # If violations are present, they should be pre-combined or handled here.
        # However, the Engine handles the 'penalty' strategy before calling select.

        indices = torch.randint(0, N, (N, self.tournament_size), device=population.device, generator=generator)
        fitness = objectives[:, 0]
        participant_fitness = fitness[indices] # (N, tournament_size)

        winner_in_tournament = torch.argmin(participant_fitness, dim=1)
        winner_indices = indices[torch.arange(N), winner_in_tournament]

        return population[winner_indices]

    def _nsga2_selection(
        self,
        population: torch.Tensor,
        objectives: torch.Tensor,
        violations: torch.Tensor,
        generator: torch.Generator
    ) -> torch.Tensor:
        # NSGA-II Mating selection using Rank and Crowding Distance
        N = population.shape[0]
        fronts = fast_non_dominated_sort(objectives, violations)

        ranks = torch.zeros(N, device=population.device, dtype=torch.long)
        crowding_distances = torch.zeros(N, device=population.device)

        for i, front in enumerate(fronts):
            ranks[front] = i
            crowding_distances[front] = compute_crowding_distance(objectives[front])

        indices = torch.randint(0, N, (N, self.tournament_size), device=population.device, generator=generator)

        winners = []
        for i in range(N):
            idx1 = indices[i, 0]
            idx2 = indices[i, 1]

            if ranks[idx1] < ranks[idx2]:
                winners.append(idx1)
            elif ranks[idx2] < ranks[idx1]:
                winners.append(idx2)
            else:
                if crowding_distances[idx1] > crowding_distances[idx2]:
                    winners.append(idx1)
                else:
                    winners.append(idx2)

        return population[torch.tensor(winners, device=population.device)]

class NSGA2SurvivorSelector:
    """NSGA-II Survivor Selection: Truncate P + Q to N."""
    def select(self, population: torch.Tensor, objectives: torch.Tensor, violations: torch.Tensor) -> torch.Tensor:
        N = population.shape[0] // 2
        fronts = fast_non_dominated_sort(objectives, violations)

        selected_indices = []
        for front in fronts:
            if len(selected_indices) + len(front) <= N:
                selected_indices.extend(front.tolist())
            else:
                remaining = N - len(selected_indices)
                distances = compute_crowding_distance(objectives[front])
                sort_idx = torch.argsort(distances, descending=True)
                selected_indices.extend(front[sort_idx[:remaining]].tolist())
                break

        return population[selected_indices], objectives[selected_indices], violations[selected_indices]
