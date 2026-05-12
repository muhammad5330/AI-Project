"""
grid_model.py
AeroNet Lite - Shared Grid Model (Module 0)

Defines the 10x10 city grid used by every module.
Each cell is a Cell dataclass with zone, density, facility flags,
no-fly status, and ML-predicted demand.

Zone constants are exposed so other modules never use raw strings.
"""

from dataclasses import dataclass, field

# ─────────────────────────────────────────────────────────────
# Grid dimensions
# ─────────────────────────────────────────────────────────────
GRID_ROWS = 10
GRID_COLS = 10

# ─────────────────────────────────────────────────────────────
# Zone constants
# ─────────────────────────────────────────────────────────────
ZONE_RESIDENTIAL = "Residential"
ZONE_COMMERCIAL  = "Commercial"
ZONE_INDUSTRIAL  = "Industrial"
ZONE_HOSPITAL    = "Hospital"
ZONE_SCHOOL      = "School"
ZONE_OPEN        = "Open"

ALL_ZONES = [
    ZONE_RESIDENTIAL, ZONE_COMMERCIAL, ZONE_INDUSTRIAL,
    ZONE_HOSPITAL, ZONE_SCHOOL, ZONE_OPEN,
]


# ─────────────────────────────────────────────────────────────
# Cell dataclass
# ─────────────────────────────────────────────────────────────
@dataclass
class Cell:
    row: int
    col: int
    zone: str  = ZONE_OPEN
    density: int = 0          # population-density proxy (people / sq-km)
    is_hub: bool = False
    is_charging: bool = False
    is_medical_pickup: bool = False
    no_fly: bool = False
    demand: float = 0.0       # filled in by ML pipeline


# ─────────────────────────────────────────────────────────────
# Grid utilities
# ─────────────────────────────────────────────────────────────

def manhattan(a, b):
    """Manhattan distance between two (row, col) tuples."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def get_cell(grid, row, col):
    return grid[row][col]


def create_empty_grid():
    """Returns a 10x10 grid of Open, zero-density cells."""
    return [[Cell(row=r, col=c) for c in range(GRID_COLS)]
            for r in range(GRID_ROWS)]


# ─────────────────────────────────────────────────────────────
# sample_grid  (used by layout_validator demo – has ONE R2 failure)
# ─────────────────────────────────────────────────────────────

def sample_grid():
    """
    A deliberately imperfect grid used to demonstrate the CSP validator.
    Contains ONE R2 violation: residential cell (7, 5) is >3 cells from
    every hub.  All other rules (R1, R3, R4) pass.
    """
    grid = create_empty_grid()

    # ── Zone assignments ────────────────────────────────────────
    for r, c in [(0,0),(0,1),(0,2),(1,0),(1,2),(2,0),(2,1),(2,2)]:
        grid[r][c].zone    = ZONE_RESIDENTIAL
        grid[r][c].density = 4000

    # Isolated residential cell – intentional R2 violation
    grid[7][5].zone    = ZONE_RESIDENTIAL
    grid[7][5].density = 3000

    grid[4][7].zone = ZONE_SCHOOL
    grid[5][5].zone = ZONE_HOSPITAL
    grid[8][8].zone = ZONE_INDUSTRIAL

    for r, c in [(3,3),(3,4),(4,3),(4,4)]:
        grid[r][c].zone    = ZONE_COMMERCIAL
        grid[r][c].density = 2000

    # ── Hub & facilities ────────────────────────────────────────
    grid[1][1].is_hub       = True    # single hub
    grid[2][3].is_charging  = True    # within 2 of hub(1,1) → dist=3  (R3 FAIL too!)
    # Fix: put charging at (1,3) → dist=2
    grid[2][3].is_charging  = False
    grid[1][3].is_charging  = True    # dist from (1,1) = 2  ✓

    grid[5][6].is_medical_pickup = True   # dist from hospital(5,5) = 1  ✓

    # ── Initial no-fly ──────────────────────────────────────────
    grid[6][6].no_fly = True
    grid[6][7].no_fly = True

    return grid


# ─────────────────────────────────────────────────────────────
# build_default_grid  (fully valid grid used by the simulation)
# ─────────────────────────────────────────────────────────────

def build_default_grid():
    """
    A 10x10 city grid that satisfies all four CSP constraints.

    Layout sketch (0-indexed row, col):
      Rows 0-2, cols 0-3  → Residential (top-left cluster)
      Rows 7-9, cols 7-9  → Residential (bottom-right cluster)
      Rows 3-5, cols 4-7  → Commercial corridor
      Rows 0,   cols 7-8  → School
      Row  2,   col  7    → Hospital
      Row  8,   cols 0-1 / Row 9, cols 0-1 → Industrial
      Hub ★ at (1,1) and (8,8)
      Charging ⚡ at (1,3) and (8,6)  [each within 2 of its hub]
      Medical pickup + at (2,8)      [within 1 of hospital at (2,7)]
      No-fly ✕ at (6,6) and (6,7)

    CSP Rules verified:
      R1 – Industrial cells not adjacent to School/Hospital  ✓
      R2 – Every Residential ≤ 3 Manhattan cells from a hub ✓
      R3 – Every Hub ≤ 2 cells from a Charging pad          ✓
      R4 – ≥1 Hospital has Medical Pickup within 1 cell     ✓
    """
    grid = create_empty_grid()

    # ── Residential (top-left) ──────────────────────────────────
    top_left_res = [
        (0,0),(0,1),(0,2),(0,3),
        (1,0),      (1,2),(1,3),
        (2,0),(2,1),(2,2),
    ]
    for r, c in top_left_res:
        grid[r][c].zone    = ZONE_RESIDENTIAL
        grid[r][c].density = 4500

    # ── Residential (bottom-right) ──────────────────────────────
    bot_right_res = [
        (7,7),(7,8),(7,9),
        (8,7),      (8,9),
        (9,7),(9,8),(9,9),
    ]
    for r, c in bot_right_res:
        grid[r][c].zone    = ZONE_RESIDENTIAL
        grid[r][c].density = 3800

    # ── Commercial corridor ─────────────────────────────────────
    commercial = [
        (3,4),(3,5),(3,6),(3,7),
        (4,4),(4,5),(4,6),(4,7),
        (5,4),(5,5),(5,6),(5,7),
    ]
    for r, c in commercial:
        grid[r][c].zone    = ZONE_COMMERCIAL
        grid[r][c].density = 2000

    # ── Schools (top-right) ─────────────────────────────────────
    for r, c in [(0,7),(0,8)]:
        grid[r][c].zone    = ZONE_SCHOOL
        grid[r][c].density = 800

    # ── Hospital ────────────────────────────────────────────────
    grid[2][7].zone    = ZONE_HOSPITAL
    grid[2][7].density = 1500

    # ── Industrial (bottom-left) ────────────────────────────────
    # R1: NOT adjacent to any School or Hospital
    for r, c in [(8,0),(8,1),(9,0),(9,1)]:
        grid[r][c].zone    = ZONE_INDUSTRIAL
        grid[r][c].density = 500

    # ── Hubs ────────────────────────────────────────────────────
    grid[1][1].is_hub = True          # covers top-left residential
    grid[1][1].zone   = ZONE_RESIDENTIAL

    grid[8][8].is_hub = True          # covers bottom-right residential
    grid[8][8].zone   = ZONE_RESIDENTIAL

    # ── Charging pads (R3: each hub ≤ 2 cells from a pad) ───────
    grid[1][3].is_charging = True     # dist from hub(1,1) = 2 ✓
    grid[8][6].is_charging = True     # dist from hub(8,8) = 2 ✓

    # ── Medical pickup (R4) ─────────────────────────────────────
    grid[2][8].is_medical_pickup = True  # dist from hospital(2,7) = 1 ✓

    # ── Initial no-fly cells ────────────────────────────────────
    grid[6][6].no_fly = True
    grid[6][7].no_fly = True

    return grid


# ─────────────────────────────────────────────────────────────
# Simulation helpers
# ─────────────────────────────────────────────────────────────

def hub_locations(grid):
    """Returns list of (row, col) tuples for every hub cell."""
    return [(r, c)
            for r in range(GRID_ROWS)
            for c in range(GRID_COLS)
            if grid[r][c].is_hub]


def activate_no_fly(grid, row, col):
    """Marks a cell as no-fly (called by disruption handler)."""
    grid[row][col].no_fly = True


# ─────────────────────────────────────────────────────────────
# Console visualisation
# ─────────────────────────────────────────────────────────────

_ZONE_CHAR = {
    ZONE_RESIDENTIAL: "R",
    ZONE_COMMERCIAL:  "C",
    ZONE_INDUSTRIAL:  "I",
    ZONE_HOSPITAL:    "H",
    ZONE_SCHOOL:      "S",
    ZONE_OPEN:        ".",
}


def print_grid_summary(grid):
    """Prints a compact ASCII map of the 10x10 grid."""
    print("\n  10x10 Grid  (R=Residential C=Commercial I=Industrial")
    print("               H=Hospital   S=School    .=Open")
    print("               *=Hub  ^=Charging  +=MedPickup  X=No-Fly)\n")
    header = "    " + " ".join(str(c) for c in range(GRID_COLS))
    print(header)
    print("    " + "-" * (GRID_COLS * 2 - 1))
    for r in range(GRID_ROWS):
        row_str = f"{r} | "
        for c in range(GRID_COLS):
            cell = grid[r][c]
            if cell.no_fly:
                ch = "X"
            elif cell.is_hub:
                ch = "*"
            elif cell.is_charging:
                ch = "^"
            elif cell.is_medical_pickup:
                ch = "+"
            else:
                ch = _ZONE_CHAR.get(cell.zone, "?")
            row_str += ch + " "
        print(row_str)
    print()


# ─────────────────────────────────────────────────────────────
# Stand-alone test
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Sample Grid (validator demo – has intentional R2 violation) ===")
    print_grid_summary(sample_grid())

    print("=== Default Grid (simulation – all CSP rules satisfied) ===")
    print_grid_summary(build_default_grid())

    grid = build_default_grid()
    hubs = hub_locations(grid)
    print(f"Hub locations: {hubs}")
    print(f"Manhattan distance between hubs: {manhattan(hubs[0], hubs[1])}")
