"""
layout_validator.py
AeroNet Lite - Module 1: Layout Validation Using CSP

Checks whether the 10x10 grid satisfies four operating constraints.
Each constraint is implemented as a dedicated function that collects
all violations into a list (no early-exit) and suggests fixes.

Constraints
-----------
R1  Industrial cells cannot be directly adjacent to Schools or Hospitals.
R2  Every Residential cell must be within 3 Manhattan cells of a Hub.
R3  Every Drone Hub must have a Charging Pad within 2 cells.
R4  At least one Hospital must have a Medical Pickup point within 1 cell.
"""

from grid_model import (
    sample_grid, build_default_grid,
    GRID_ROWS, GRID_COLS,
    ZONE_RESIDENTIAL, ZONE_INDUSTRIAL, ZONE_HOSPITAL, ZONE_SCHOOL,
)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def get_neighbors(row, col, size_r=GRID_ROWS, size_c=GRID_COLS):
    """Returns valid 4-directional neighbours of (row, col)."""
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    return [
        (row + dr, col + dc)
        for dr, dc in directions
        if 0 <= row + dr < size_r and 0 <= col + dc < size_c
    ]


def manhattan(a, b):
    """Manhattan distance between two (row, col) tuples."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ─────────────────────────────────────────────────────────────
# R1 – Industrial / School / Hospital adjacency
# ─────────────────────────────────────────────────────────────

def check_industrial_safety(grid):
    """
    R1: For each Industrial cell, no direct neighbour may be a
    School or Hospital.
    """
    errors = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            if grid[row][col].zone == ZONE_INDUSTRIAL:
                for nr, nc in get_neighbors(row, col):
                    nbr_zone = grid[nr][nc].zone
                    if nbr_zone in (ZONE_SCHOOL, ZONE_HOSPITAL):
                        errors.append(
                            f"  R1 FAIL: Industrial ({row},{col}) is adjacent to "
                            f"{nbr_zone} at ({nr},{nc}).\n"
                            f"         Fix: add an Open buffer cell between them, "
                            f"or relocate the industrial zone."
                        )
    return errors


# ─────────────────────────────────────────────────────────────
# R2 – Residential / Hub coverage
# ─────────────────────────────────────────────────────────────

def check_residential_coverage(grid):
    """
    R2: Every Residential cell must have at least one Hub within
    3 Manhattan cells.
    """
    hubs = [
        (r, c)
        for r in range(GRID_ROWS)
        for c in range(GRID_COLS)
        if grid[r][c].is_hub
    ]

    errors = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            if grid[row][col].zone == ZONE_RESIDENTIAL:
                if not any(manhattan((row, col), h) <= 3 for h in hubs):
                    nearest = min(hubs, key=lambda h: manhattan((row, col), h)) \
                              if hubs else None
                    suggestion = ""
                    if nearest:
                        # Propose a hub one cell closer along the nearest axis
                        dr = nearest[0] - row
                        dc = nearest[1] - col
                        fx = row + (1 if dr > 0 else -1 if dr < 0 else 0)
                        fy = col + (1 if dc > 0 else -1 if dc < 0 else 0)
                        suggestion = (
                            f"         Fix: add a hub near ({fx},{fy}), or "
                            f"convert ({row},{col}) to Open Field."
                        )
                    errors.append(
                        f"  R2 FAIL: Residential ({row},{col}) is more than 3 "
                        f"cells from every hub.\n{suggestion}"
                    )
    return errors


# ─────────────────────────────────────────────────────────────
# R3 – Hub / Charging Pad proximity
# ─────────────────────────────────────────────────────────────

def check_hub_charging(grid):
    """
    R3: Every Hub must have a Charging Pad within 2 Manhattan cells.
    """
    pads = [
        (r, c)
        for r in range(GRID_ROWS)
        for c in range(GRID_COLS)
        if grid[r][c].is_charging
    ]

    errors = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            if grid[row][col].is_hub:
                if not any(manhattan((row, col), p) <= 2 for p in pads):
                    errors.append(
                        f"  R3 FAIL: Hub at ({row},{col}) has no Charging Pad "
                        f"within 2 cells.\n"
                        f"         Fix: place a charging pad at one of "
                        f"{get_neighbors(row, col)[:2]}."
                    )
    return errors


# ─────────────────────────────────────────────────────────────
# R4 – Hospital / Medical Pickup
# ─────────────────────────────────────────────────────────────

def check_medical_access(grid):
    """
    R4: At least one Hospital must have a Medical Pickup point
    within 1 Manhattan cell.
    """
    hospitals = [
        (r, c)
        for r in range(GRID_ROWS)
        for c in range(GRID_COLS)
        if grid[r][c].zone == ZONE_HOSPITAL
    ]
    pickups = [
        (r, c)
        for r in range(GRID_ROWS)
        for c in range(GRID_COLS)
        if grid[r][c].is_medical_pickup
    ]

    satisfied = any(
        manhattan(h, p) <= 1
        for h in hospitals
        for p in pickups
    )

    if not satisfied:
        fix = (
            f"Fix: add a medical pickup at {get_neighbors(*hospitals[0])[0]}"
            if hospitals else "Fix: add at least one Hospital and a nearby pickup."
        )
        return [
            f"  R4 FAIL: No Hospital has a Medical Pickup within 1 cell.\n"
            f"         {fix}"
        ]
    return []


# ─────────────────────────────────────────────────────────────
# Main validator
# ─────────────────────────────────────────────────────────────

def run_validation(grid, label: str = ""):
    """
    Runs all four CSP checks and prints a professional report.

    Returns
    -------
    bool  – True if the layout is fully valid, False otherwise.
    """
    title = f"LAYOUT VALIDATION REPORT{' - ' + label if label else ''}"
    sep   = "=" * 55
    print(f"\n{sep}\n  {title}\n{sep}")

    r1 = check_industrial_safety(grid)
    r2 = check_residential_coverage(grid)
    r3 = check_hub_charging(grid)
    r4 = check_medical_access(grid)

    all_errors = r1 + r2 + r3 + r4

    rules = {
        "R1 – Industrial safety    ": r1,
        "R2 – Residential coverage ": r2,
        "R3 – Hub charging         ": r3,
        "R4 – Medical access       ": r4,
    }

    for name, errs in rules.items():
        status = "PASS" if not errs else f"FAIL ({len(errs)} violation(s))"
        print(f"  {name}: {status}")

    if all_errors:
        print(f"\n  Layout validity = False\n  Violations found ({len(all_errors)}):\n")
        for err in all_errors:
            print(err)
    else:
        print("\n  Layout validity = True  (all constraints satisfied)")

    print(sep + "\n")
    return len(all_errors) == 0


# ─────────────────────────────────────────────────────────────
# Stand-alone runner
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Demo 1: Sample grid (intentional R2 violation)")
    run_validation(sample_grid(), label="Sample Grid")

    print("Demo 2: Default simulation grid (all rules satisfied)")
    run_validation(build_default_grid(), label="Default Grid")
