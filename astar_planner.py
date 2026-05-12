"""
astar_planner.py
AeroNet Lite - Module 3: Delivery Path Planning with A*

Finds the shortest safe route through the 10x10 grid for each delivery.
A full delivery route is:  hub -> pickup -> drop-off -> hub
Each segment is solved independently with A*.

A* design (from project spec):
  State   : (row, col) grid coordinate
  Actions : Move up / down / left / right (4-directional)
  Cost    : 1.0 per normal move; 0.8 for Commercial corridor moves
  Blocked : Cells where no_fly = True are skipped
  Heuristic: Manhattan distance (admissible for 4-direction grid)
"""

import heapq
from typing import List, Optional, Tuple

from grid_model import GRID_ROWS, GRID_COLS, ZONE_COMMERCIAL


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _neighbors(row: int, col: int) -> List[Tuple[int, int]]:
    """Returns valid 4-directional neighbours within the grid bounds."""
    candidates = [
        (row - 1, col), (row + 1, col),
        (row, col - 1), (row, col + 1),
    ]
    return [(r, c) for r, c in candidates
            if 0 <= r < GRID_ROWS and 0 <= c < GRID_COLS]


def _step_cost(grid, r: int, c: int) -> float:
    """Movement cost into cell (r, c): 0.8 for Commercial, 1.0 otherwise."""
    return 0.8 if grid[r][c].zone == ZONE_COMMERCIAL else 1.0


def _heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """Manhattan distance — admissible heuristic for this grid."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _reconstruct(parent: dict, node: Tuple[int, int]) -> List[Tuple[int, int]]:
    path = []
    while node in parent:
        path.append(node)
        node = parent[node]
    path.append(node)
    path.reverse()
    return path


# ─────────────────────────────────────────────────────────────
# Core A* search
# ─────────────────────────────────────────────────────────────

def astar(
    start: Tuple[int, int],
    goal:  Tuple[int, int],
    grid:  list,
) -> Tuple[Optional[List[Tuple[int, int]]], float, str]:
    """
    A* search from start to goal on the given grid.

    Parameters
    ----------
    start : (row, col) origin cell
    goal  : (row, col) destination cell
    grid  : 10x10 list-of-lists of Cell objects

    Returns
    -------
    (path, cost, message)
      path    – list of (row, col) tuples from start to goal, or None
      cost    – total movement cost (float); 0.0 if no path
      message – "OK" on success, or a human-readable failure reason
    """
    if start == goal:
        return [start], 0.0, "OK"

    open_heap = []          # (f_cost, g_cost, node)
    heapq.heappush(open_heap, (0.0, 0.0, start))

    g_cost: dict = {start: 0.0}
    parent: dict = {}
    closed       = set()

    while open_heap:
        _, g, current = heapq.heappop(open_heap)

        if current in closed:
            continue
        closed.add(current)

        if current == goal:
            path = _reconstruct(parent, current)
            return path, round(g_cost[goal], 2), "OK"

        for nb in _neighbors(*current):
            nr, nc = nb
            if grid[nr][nc].no_fly or nb in closed:
                continue
            new_g = g + _step_cost(grid, nr, nc)
            if new_g < g_cost.get(nb, float("inf")):
                g_cost[nb] = new_g
                parent[nb] = current
                f = new_g + _heuristic(nb, goal)
                heapq.heappush(open_heap, (f, new_g, nb))

    return None, 0.0, f"No safe path from {start} to {goal} (all routes blocked)"


# ─────────────────────────────────────────────────────────────
# Delivery route planner
# ─────────────────────────────────────────────────────────────

def plan_delivery_route(
    hub:     Tuple[int, int],
    pickup:  Tuple[int, int],
    dropoff: Tuple[int, int],
    grid:    list,
) -> Tuple[Optional[List[Tuple[int, int]]], float, str]:
    """
    Plans the full delivery route: hub → pickup → drop-off → hub.

    Each segment uses A*. If any segment has no safe path the function
    returns immediately with None and a failure message.

    Returns
    -------
    (full_path, total_cost, message)
    """
    total_path: List[Tuple[int, int]] = []
    total_cost = 0.0

    segments = [
        (hub,    pickup,  "hub→pickup"),
        (pickup, dropoff, "pickup→dropoff"),
        (dropoff, hub,    "dropoff→hub"),
    ]

    for seg_start, seg_end, label in segments:
        path, cost, msg = astar(seg_start, seg_end, grid)
        if path is None:
            return None, 0.0, f"Segment [{label}] blocked: {msg}"
        # Avoid duplicating the junction node between segments
        if total_path:
            total_path.extend(path[1:])
        else:
            total_path.extend(path)
        total_cost += cost

    return total_path, round(total_cost, 2), "OK"


# ─────────────────────────────────────────────────────────────
# Disruption helper
# ─────────────────────────────────────────────────────────────

def path_contains_no_fly(
    path: List[Tuple[int, int]],
    grid: list,
) -> Optional[Tuple[int, int]]:
    """
    Scans a route for any cell that is currently marked no_fly.

    Returns the first offending (row, col) or None if the path is clear.
    """
    for r, c in path:
        if grid[r][c].no_fly:
            return (r, c)
    return None


# ─────────────────────────────────────────────────────────────
# Stand-alone runner
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from grid_model import build_default_grid, hub_locations

    grid = build_default_grid()
    hubs = hub_locations(grid)
    hub  = hubs[0]          # (1,1)

    pickup  = (4, 5)        # commercial cell
    dropoff = (0, 2)        # residential cell

    print("\n===== A* PATH PLANNER =====")

    # Single segment
    path, cost, msg = astar(hub, dropoff, grid)
    print(f"\nA* from {hub} to {dropoff}:")
    if path:
        print(f"  Path: {path}")
        print(f"  Cost: {cost}")
    else:
        print(f"  FAILED: {msg}")

    # Full delivery route
    full_path, total_cost, msg = plan_delivery_route(hub, pickup, dropoff, grid)
    print(f"\nFull delivery route (hub={hub}, pickup={pickup}, dropoff={dropoff}):")
    if full_path:
        print(f"  Total steps: {len(full_path)}")
        print(f"  Total cost : {total_cost}")
        print(f"  Route      : {full_path}")
    else:
        print(f"  FAILED: {msg}")

    # Test path_contains_no_fly
    blocked = path_contains_no_fly(full_path, grid)
    print(f"\nNo-fly conflict: {blocked}")
