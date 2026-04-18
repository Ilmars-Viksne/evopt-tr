import torch
import logging
from evopt import EvolutionEngine, OptimizerConfig
from evopt.backends.gpu.examples.rocket import RocketVectorizedEvaluator

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# --- Problem Constants ---
g = 9.81
k_d = 0.04
k_m = 0.001
F_max = 200.0
dt = 2.0
m_0 = 10.0
fuel_mass = 8.0
N_STEPS = 13
PENALTY_FACTOR = 10000.0

def main():
    # 1. Setup Configuration
    config = OptimizerConfig(
        population_size=1000,
        dimensions=N_STEPS,
        generations=300,
        crossover_rate=0.85,
        mutation_rate=0.4,
        mutation_sigma=20.0,
        search_min=0.0,
        search_max=F_max,
        penalty_factor=PENALTY_FACTOR,
        device="auto" # Automatically chooses CUDA if available
    )

    # 2. Setup Device-Agnostic Evaluator
    # Note: RocketVectorizedEvaluator is already vectorized and handles torch devices
    device = torch.device(config.device)
    evaluator = RocketVectorizedEvaluator(
        n_steps=N_STEPS,
        dt=dt,
        m_0=m_0,
        fuel_mass=fuel_mass,
        g=g,
        k_d=k_d,
        k_m=k_m,
        device=device
    )

    # 3. Initialize and Run Engine
    logger.info(f"Starting Unified Rocket Optimization on {config.device}...")
    engine = EvolutionEngine(config, evaluator.evaluate)

    population, objectives, violations = engine.run()

    # 4. Process Results
    best_idx = torch.argmin(objectives[:, 0])
    best_genes = population[best_idx]
    best_obj = objectives[best_idx]
    best_viol = violations[best_idx]

    print("\n" + "="*50)
    print("🚀 UNIFIED ROCKET OPTIMIZATION RESULTS")
    print("="*50)
    print("Optimal Thrust Profile (N) per time step:")
    for i, thrust in enumerate(best_genes):
        print(f"  t={i*2:02d}s : {thrust.item():>6.2f} N")

    print("-" * 50)
    print("Final Flight Metrics:")
    print(f"  Fuel Consumed      : {best_obj[0].item():>8.2f} kg  (Available: 8.0)")
    # Best viol is all zeros because of penalty strategy if solved,
    # but we can re-evaluate or use RocketVectorizedEvaluator logic
    print(f"  Total Violation    : {torch.sum(best_viol).item():>8.2f}")
    print("="*50)

if __name__ == "__main__":
    main()
