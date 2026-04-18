from pydantic import BaseModel, Field, field_validator
from typing import Optional, Literal
import torch

class OptimizerConfig(BaseModel):
    """
    Configuration for the Unified Evolution Engine.
    """
    population_size: int = Field(100, gt=1, description="Size of the population")
    dimensions: int = Field(..., gt=0, description="Number of decision variables")
    generations: int = Field(100, gt=0, description="Number of generations to evolve")

    crossover_rate: float = Field(0.8, ge=0.0, le=1.0, description="Probability of crossover")
    mutation_rate: float = Field(0.2, ge=0.0, le=1.0, description="Probability of mutation")

    device: str = Field("auto", description="Device to use: 'cpu', 'cuda', or 'auto'")
    use_amp: bool = Field(True, description="Whether to use Automatic Mixed Precision (AMP)")

    seed: Optional[int] = Field(None, description="Random seed for reproducibility")

    mode: Literal["so", "moo"] = Field("so", description="Optimization mode: Single-Objective (so) or Multi-Objective (moo)")
    constraint_strategy: Literal["penalty", "strict", "objective"] = Field("penalty", description="Strategy for handling constraints")
    penalty_factor: float = Field(1e9, description="Penalty factor for constraint violations in 'penalty' mode")

    # Genetic operator specific settings
    mutation_sigma: float = Field(0.1, description="Standard deviation for Gaussian mutation")
    crossover_eta: float = Field(20.0, description="Eta parameter for SBX crossover")

    search_min: float = Field(-1e9, description="Minimum bound for genes")
    search_max: float = Field(1e9, description="Maximum bound for genes")

    @field_validator("device")
    @classmethod
    def validate_device(cls, v: str) -> str:
        if v == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if v not in ["cpu", "cuda"] and not v.startswith("cuda:"):
            raise ValueError("Device must be 'cpu', 'cuda', or 'auto'")
        return v
