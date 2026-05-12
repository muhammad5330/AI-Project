"""
fleet_selector.py
AeroNet Lite - Module 2: Fleet Selection

Chooses the optimal mix of Light and Heavy drones under a fixed budget.

Drone specifications (from project spec)
-----------------------------------------
Type        Cost ($)  Payload  Range
Light       1 000     2 kg     12 cells   small parcels / nearby deliveries
Heavy       1 800     5 kg     20 cells   medical packages / long-range runs

Fitness function (from project spec)
--------------------------------------
  score = (0.75 x coverage_pct) - (0.25 x budget_used_pct)

Two solvers are provided:
  1. Brute-force  – tries all (light, heavy) combinations ≤ budget
  2. Genetic Algorithm (GA) – chromosome = [light_count, heavy_count]
     with mutation, crossover, and tournament selection
"""

import random

from grid_model import (
    build_default_grid, GRID_ROWS, GRID_COLS,
    ZONE_RESIDENTIAL, ZONE_COMMERCIAL,
)

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────
BUDGET      = 10_000
LIGHT_COST  = 1_000
HEAVY_COST  = 1_800
LIGHT_RANGE = 12    # cells
HEAVY_RANGE = 20    # cells
MAX_DRONES  = 10    # upper search bound per type


# ─────────────────────────────────────────────────────────────
# Fitness / scoring
# ─────────────────────────────────────────────────────────────

def estimate_coverage(light: int, heavy: int, total_demand_cells: int) -> float:
    """
    Estimates what fraction of demand cells (0-100 %) the fleet can cover.

    Logic:
      - Each Light drone can serve up to  (LIGHT_RANGE / avg_route_len) deliveries.
      - Each Heavy drone can serve up to  (HEAVY_RANGE / avg_route_len) deliveries.
      - Average route length approximated as 6 cells across the 10x10 grid.
    Capped at 100 %.
    """
    avg_route = 6
    capacity  = light * (LIGHT_RANGE // avg_route) + heavy * (HEAVY_RANGE // avg_route)
    demand    = max(total_demand_cells, 1)
    return min(capacity / demand * 100, 100.0)


def fitness(light: int, heavy: int, total_demand_cells: int) -> float:
    """
    Returns a scalar score in roughly [−25, 75].
    Higher is better; negative scores mean over-budget or zero coverage.
    """
    cost = light * LIGHT_COST + heavy * HEAVY_COST
    if cost > BUDGET:
        return -1e9   # hard constraint violation
    cov_pct    = estimate_coverage(light, heavy, total_demand_cells)
    budget_pct = cost / BUDGET * 100
    return round(0.75 * cov_pct - 0.25 * budget_pct, 4)


# ─────────────────────────────────────────────────────────────
# Solver 1 – Brute force
# ─────────────────────────────────────────────────────────────

def select_fleet_brute(total_demand_cells: int = 20):
    """
    Tries every integer combination (light, heavy) with
    0 ≤ light, heavy ≤ MAX_DRONES and total cost ≤ BUDGET.

    Returns the combination with the highest fitness score.
    """
    best_score = -float("inf")
    best       = None

    for light in range(MAX_DRONES + 1):
        for heavy in range(MAX_DRONES + 1):
            cost = light * LIGHT_COST + heavy * HEAVY_COST
            if cost > BUDGET:
                continue
            sc = fitness(light, heavy, total_demand_cells)
            if sc > best_score:
                best_score = sc
                best = {
                    "light_drones": light,
                    "heavy_drones": heavy,
                    "cost":         cost,
                    "coverage_pct": round(estimate_coverage(light, heavy, total_demand_cells), 2),
                    "score":        sc,
                    "method":       "Brute-Force",
                }
    return best


# ─────────────────────────────────────────────────────────────
# Solver 2 – Genetic Algorithm
# ─────────────────────────────────────────────────────────────

def _random_chromosome():
    return [random.randint(0, MAX_DRONES), random.randint(0, MAX_DRONES)]


def _crossover(p1, p2):
    """Single-point crossover (point between the two genes)."""
    return [p1[0], p2[1]]


def _mutate(chrom, mutation_rate=0.3):
    """Mutate each gene independently by ±1."""
    child = chrom[:]
    for i in range(len(child)):
        if random.random() < mutation_rate:
            delta = random.choice([-1, 0, 1])
            child[i] = max(0, min(MAX_DRONES, child[i] + delta))
    return child


def _tournament_select(population, scores, k=3):
    """Select the best individual from k random candidates."""
    candidates = random.sample(range(len(population)), k=min(k, len(population)))
    best_idx   = max(candidates, key=lambda i: scores[i])
    return population[best_idx][:]


def select_fleet_ga(
    total_demand_cells: int = 20,
    pop_size: int = 30,
    generations: int = 50,
    mutation_rate: float = 0.3,
    seed: int = 42,
) -> dict:
    """
    Genetic Algorithm fleet selector.

    Chromosome encoding: [light_count, heavy_count]
    Operators         : tournament selection, single-point crossover, ±1 mutation
    Termination       : fixed number of generations
    """
    random.seed(seed)

    # Initialise population
    population = [_random_chromosome() for _ in range(pop_size)]

    for gen in range(generations):
        scores = [fitness(c[0], c[1], total_demand_cells) for c in population]

        new_pop = []
        # Elitism: keep the best individual unchanged
        elite_idx = max(range(pop_size), key=lambda i: scores[i])
        new_pop.append(population[elite_idx][:])

        while len(new_pop) < pop_size:
            p1 = _tournament_select(population, scores)
            p2 = _tournament_select(population, scores)
            child = _crossover(p1, p2)
            child = _mutate(child, mutation_rate)
            new_pop.append(child)

        population = new_pop

    # Final evaluation
    scores = [fitness(c[0], c[1], total_demand_cells) for c in population]
    best_idx   = max(range(pop_size), key=lambda i: scores[i])
    best_chrom = population[best_idx]
    light, heavy = best_chrom
    cost = light * LIGHT_COST + heavy * HEAVY_COST

    return {
        "light_drones": light,
        "heavy_drones": heavy,
        "cost":         cost,
        "coverage_pct": round(estimate_coverage(light, heavy, total_demand_cells), 2),
        "score":        round(scores[best_idx], 4),
        "method":       f"Genetic Algorithm ({generations} gen, pop={pop_size})",
    }


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def count_demand_cells(grid) -> int:
    """Counts cells that have delivery demand (Residential + Commercial)."""
    return sum(
        1 for r in range(GRID_ROWS) for c in range(GRID_COLS)
        if grid[r][c].zone in (ZONE_RESIDENTIAL, ZONE_COMMERCIAL)
    )


def select_best_fleet(grid=None, method: str = "ga") -> dict:
    """
    Selects the best fleet for the given grid.

    Parameters
    ----------
    grid   : 10x10 Cell grid. If None, uses build_default_grid().
    method : "brute" | "ga" (default "ga")

    Returns a dict with keys:
      light_drones, heavy_drones, cost, coverage_pct, score, method
    """
    if grid is None:
        grid = build_default_grid()

    demand_cells = count_demand_cells(grid)

    if method == "brute":
        return select_fleet_brute(demand_cells)
    return select_fleet_ga(total_demand_cells=demand_cells)


def build_drone_list(fleet: dict):
    """
    Converts a fleet dict into a list of (drone_id, drone_type) tuples
    for use by the delivery simulator.
    """
    drones = []
    idx = 1
    for _ in range(fleet["light_drones"]):
        drones.append((f"D{idx}", "Light"))
        idx += 1
    for _ in range(fleet["heavy_drones"]):
        drones.append((f"D{idx}", "Heavy"))
        idx += 1
    return drones


def print_fleet_report(fleet: dict):
    sep = "=" * 50
    print(f"\n{sep}")
    print("  FLEET SELECTION RESULT")
    print(sep)
    print(f"  Method      : {fleet['method']}")
    print(f"  Light drones: {fleet['light_drones']}  "
          f"(${LIGHT_COST:,} each, {LIGHT_RANGE} cell range)")
    print(f"  Heavy drones: {fleet['heavy_drones']}  "
          f"(${HEAVY_COST:,} each, {HEAVY_RANGE} cell range)")
    print(f"  Total cost  : ${fleet['cost']:,} / ${BUDGET:,} budget")
    print(f"  Coverage est: {fleet['coverage_pct']:.1f}%")
    print(f"  Fitness score: {fleet['score']}")
    print(sep + "\n")


# ─────────────────────────────────────────────────────────────
# Stand-alone runner
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    grid = build_default_grid()

    print("Running Brute-Force fleet selector ...")
    brute = select_fleet_brute(count_demand_cells(grid))
    print_fleet_report(brute)

    print("Running Genetic Algorithm fleet selector ...")
    ga = select_fleet_ga(count_demand_cells(grid))
    print_fleet_report(ga)
