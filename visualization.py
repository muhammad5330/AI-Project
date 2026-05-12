"""
visualization.py
AeroNet Lite - Dashboard / Visualisation

Four views required by the project spec:
  1. Zone Map       – coloured 10x10 grid showing zone types and facilities
  2. Route Map      – drone paths overlaid on the grid with no-fly markings
  3. Demand Heatmap – ML-predicted demand intensity per cell
  4. Anomaly View   – flight-log table with anomaly labels

Uses matplotlib only (no external UI framework required).
Call show_all() for a combined 2×2 dashboard, or individual functions
for standalone figures.
"""

import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe on all platforms)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from grid_model import (
    GRID_ROWS, GRID_COLS,
    ZONE_RESIDENTIAL, ZONE_COMMERCIAL, ZONE_INDUSTRIAL,
    ZONE_HOSPITAL, ZONE_SCHOOL, ZONE_OPEN,
)

# ─────────────────────────────────────────────────────────────
# Colour palette
# ─────────────────────────────────────────────────────────────

ZONE_COLORS: Dict[str, str] = {
    ZONE_RESIDENTIAL: "#AED6F1",   # light blue
    ZONE_COMMERCIAL:  "#F9E79F",   # light yellow
    ZONE_INDUSTRIAL:  "#AEB6BF",   # grey
    ZONE_HOSPITAL:    "#FADBD8",   # light red
    ZONE_SCHOOL:      "#D5F5E3",   # light green
    ZONE_OPEN:        "#FDFEFE",   # near-white
}
NO_FLY_COLOR  = "#C0392B"          # strong red
HUB_COLOR     = "#1A5276"          # dark navy
CHARGE_COLOR  = "#27AE60"          # green
MEDICAL_COLOR = "#E74C3C"          # red
DRONE_COLORS  = [
    "#E74C3C","#3498DB","#2ECC71","#9B59B6","#F39C12",
    "#1ABC9C","#E67E22","#34495E","#D35400","#16A085",
]

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _draw_grid_base(ax, grid, title: str = ""):
    """Draws the base coloured grid on the given Axes."""
    ax.set_xlim(0, GRID_COLS)
    ax.set_ylim(0, GRID_ROWS)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xticks(range(GRID_COLS + 1))
    ax.set_yticks(range(GRID_ROWS + 1))
    ax.tick_params(labelsize=7)
    ax.set_xlabel("Column", fontsize=8)
    ax.set_ylabel("Row",    fontsize=8)
    ax.invert_yaxis()    # row 0 at the top

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cell  = grid[r][c]
            color = NO_FLY_COLOR if cell.no_fly else ZONE_COLORS.get(cell.zone, "#FDFEFE")
            rect  = mpatches.FancyBboxPatch(
                (c, r), 1, 1,
                boxstyle="square,pad=0",
                facecolor=color, edgecolor="#BDC3C7", linewidth=0.5,
            )
            ax.add_patch(rect)

            # Overlay symbols
            sym = ""
            if cell.is_hub:
                sym = "★"
            elif cell.is_charging:
                sym = "⚡"
            elif cell.is_medical_pickup:
                sym = "+"
            if sym:
                ax.text(c + 0.5, r + 0.5, sym,
                        ha="center", va="center", fontsize=9,
                        color=HUB_COLOR if cell.is_hub else CHARGE_COLOR)

    # Grid lines
    for x in range(GRID_COLS + 1):
        ax.axvline(x, color="#BDC3C7", linewidth=0.5)
    for y in range(GRID_ROWS + 1):
        ax.axhline(y, color="#BDC3C7", linewidth=0.5)


# ─────────────────────────────────────────────────────────────
# View 1 – Zone Map
# ─────────────────────────────────────────────────────────────

def plot_zone_map(grid, ax=None, save: bool = False):
    """
    Coloured 10x10 grid showing zone types, hubs, charging pads,
    medical pickups, and no-fly cells.
    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(6, 6))

    _draw_grid_base(ax, grid, title="Zone Map")

    legend_patches = [
        mpatches.Patch(facecolor=ZONE_COLORS[z], edgecolor="grey",
                       label=z, linewidth=0.5)
        for z in [ZONE_RESIDENTIAL, ZONE_COMMERCIAL, ZONE_INDUSTRIAL,
                  ZONE_HOSPITAL, ZONE_SCHOOL, ZONE_OPEN]
    ]
    legend_patches.append(
        mpatches.Patch(facecolor=NO_FLY_COLOR, edgecolor="grey",
                       label="No-Fly", linewidth=0.5)
    )
    ax.legend(handles=legend_patches, loc="upper right",
              fontsize=6, framealpha=0.85, ncol=2)

    if standalone:
        plt.tight_layout()
        if save:
            path = os.path.join(FIG_DIR, "zone_map.png")
            plt.savefig(path, dpi=150)
            print(f"  Saved zone map → {path}")
        plt.show()
    return ax


# ─────────────────────────────────────────────────────────────
# View 2 – Route Map
# ─────────────────────────────────────────────────────────────

def plot_route_map(
    grid,
    drones: list,
    deliveries: list,
    ax=None,
    save: bool = False,
):
    """
    Overlays drone paths and no-fly cells on the zone grid.
    Each drone's route is drawn in a distinct colour.
    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(6, 6))

    _draw_grid_base(ax, grid, title="Route Map – Drone Paths")

    for idx, drone in enumerate(drones):
        color = DRONE_COLORS[idx % len(DRONE_COLORS)]
        route = drone.route
        if not route:
            continue
        xs = [c + 0.5 for _, c in route]
        ys = [r + 0.5 for r, _ in route]
        ax.plot(xs, ys, "-o", color=color, linewidth=1.5,
                markersize=3, label=f"{drone.drone_id}({drone.drone_type})",
                zorder=3)
        # Mark current position
        px, py = drone.position[1] + 0.5, drone.position[0] + 0.5
        ax.plot(px, py, "D", color=color, markersize=7, zorder=4)

    # Mark delivery pickups and drop-offs
    for d in deliveries:
        pr, pc = d.pickup
        dr, dc = d.dropoff
        ax.text(pc + 0.5, pr + 0.5, "P", ha="center", va="center",
                fontsize=6, color="navy", fontweight="bold", zorder=5)
        ax.text(dc + 0.5, dr + 0.5, "D", ha="center", va="center",
                fontsize=6, color="darkred", fontweight="bold", zorder=5)

    if drones:
        ax.legend(fontsize=6, loc="lower right", framealpha=0.85)

    if standalone:
        plt.tight_layout()
        if save:
            path = os.path.join(FIG_DIR, "route_map.png")
            plt.savefig(path, dpi=150)
            print(f"  Saved route map → {path}")
        plt.show()
    return ax


# ─────────────────────────────────────────────────────────────
# View 3 – Demand Heatmap
# ─────────────────────────────────────────────────────────────

def plot_demand_heatmap(grid, ax=None, save: bool = False):
    """
    matplotlib heatmap of ML-predicted demand per grid cell.
    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(6, 5.5))

    demand = np.array([[grid[r][c].demand for c in range(GRID_COLS)]
                       for r in range(GRID_ROWS)])

    im = ax.imshow(demand, cmap="YlOrRd", origin="upper",
                   vmin=0, vmax=max(demand.max(), 1),
                   extent=[0, GRID_COLS, GRID_ROWS, 0])

    # Cell value annotations
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            val = demand[r, c]
            ax.text(c + 0.5, r + 0.5, f"{val:.1f}",
                    ha="center", va="center",
                    fontsize=5.5, color="black" if val < 6 else "white")

    ax.set_xticks(range(GRID_COLS + 1))
    ax.set_yticks(range(GRID_ROWS + 1))
    ax.tick_params(labelsize=7)
    ax.set_xlabel("Column", fontsize=8)
    ax.set_ylabel("Row",    fontsize=8)
    ax.set_title("Demand Heatmap (ML Forecast)", fontsize=11,
                 fontweight="bold", pad=8)

    if standalone:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Demand score")
        plt.tight_layout()
        if save:
            path = os.path.join(FIG_DIR, "demand_heatmap.png")
            plt.savefig(path, dpi=150)
            print(f"  Saved demand heatmap → {path}")
        plt.show()
    else:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Demand score")
    return ax


# ─────────────────────────────────────────────────────────────
# View 4 – Anomaly View
# ─────────────────────────────────────────────────────────────

def plot_anomaly_view(
    event_log_entries: List[str],
    anomaly_records: Optional[List[dict]] = None,
    ax=None,
    save: bool = False,
):
    """
    Renders the event log as a scrollable text table plus a bar chart
    of anomaly class counts if telemetry records are provided.
    """
    standalone = ax is None
    if standalone:
        if anomaly_records:
            fig, (ax_bar, ax_log) = plt.subplots(
                1, 2, figsize=(11, 5),
                gridspec_kw={"width_ratios": [1, 2]},
            )
        else:
            fig, ax_log = plt.subplots(figsize=(8, 5))
            ax_bar = None
    else:
        ax_log = ax
        ax_bar = None

    # ── Event log text panel ───────────────────────────────────
    ax_log.axis("off")
    ax_log.set_title("Simulation Event Log", fontsize=11,
                     fontweight="bold", pad=8)
    # Show last 25 entries to keep it readable
    lines   = event_log_entries[-25:] if len(event_log_entries) > 25 else event_log_entries
    content = "\n".join(lines)
    ax_log.text(
        0.01, 0.99, content,
        transform=ax_log.transAxes,
        va="top", ha="left",
        fontsize=6.5, family="monospace",
        bbox=dict(boxstyle="round", facecolor="#F2F3F4", alpha=0.8),
        wrap=True,
    )

    # ── Anomaly bar chart ─────────────────────────────────────
    if ax_bar is not None and anomaly_records:
        from collections import Counter
        counts  = Counter(r.get("label_name", "Unknown") for r in anomaly_records)
        labels  = list(counts.keys())
        values  = list(counts.values())
        colors  = ["#2ECC71", "#E74C3C", "#E67E22", "#9B59B6"][:len(labels)]
        ax_bar.barh(labels, values, color=colors, edgecolor="white")
        ax_bar.set_title("Anomaly Class Distribution", fontsize=10,
                         fontweight="bold")
        ax_bar.set_xlabel("Count", fontsize=8)
        ax_bar.tick_params(labelsize=8)

    if standalone:
        plt.tight_layout()
        if save:
            path = os.path.join(FIG_DIR, "anomaly_view.png")
            plt.savefig(path, dpi=150)
            print(f"  Saved anomaly view → {path}")
        plt.show()
    return ax_log


# ─────────────────────────────────────────────────────────────
# Combined 2×2 dashboard
# ─────────────────────────────────────────────────────────────

def show_all(
    grid,
    drones:      list,
    deliveries:  list,
    event_log:   list,
    save:        bool = True,
    filename:    str  = "dashboard.png",
):
    """
    Renders all four views in a 2×2 matplotlib figure.

    Parameters
    ----------
    grid       : 10x10 Cell grid
    drones     : list of Drone objects (delivery_simulator)
    deliveries : list of Delivery objects
    event_log  : list of event log string entries
    save       : if True, saves the figure to data/figures/
    """
    fig = plt.figure(figsize=(14, 12))
    fig.suptitle("AeroNet Lite – Simulation Dashboard",
                 fontsize=14, fontweight="bold", y=0.98)

    ax1 = fig.add_subplot(2, 2, 1)
    ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 3)
    ax4 = fig.add_subplot(2, 2, 4)

    plot_zone_map(grid,               ax=ax1)
    plot_route_map(grid, drones, deliveries, ax=ax2)
    plot_demand_heatmap(grid,          ax=ax3)
    plot_anomaly_view(event_log,       ax=ax4)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save:
        path = os.path.join(FIG_DIR, filename)
        plt.savefig(path, dpi=150)
        print(f"\n  Dashboard saved → {path}")

    plt.show()
    return fig


# ─────────────────────────────────────────────────────────────
# Stand-alone test
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from grid_model import build_default_grid

    grid = build_default_grid()
    # Add some dummy demand so the heatmap is non-trivial
    import random
    rng = random.Random(42)
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            grid[r][c].demand = round(rng.uniform(0, 10), 1)

    sample_log = [
        "Step  1: Layout validation passed. (Module 1 – CSP)",
        "Step  3: Fleet selected: 3 light drones, 2 heavy drones.",
        "Step  5:   Delivery 1 assigned to D1 (pickup=(4,4), dropoff=(0,2))",
        "Step 11: No-fly cell ACTIVATED at (4,7).",
        "Step 12:   Drone D2 rerouted (blocked at (4,7)): new_len=8, cost=7.2",
        "Step 18: CRITICAL: Battery anomaly detected for D3 at (5,5) (battery=20.0%)",
        "Step 20: SIMULATION COMPLETE",
        "Step 20: 6 completed, 1 delayed, 1 failed, 0 still pending",
    ]

    print("Rendering standalone zone map ...")
    plot_zone_map(grid, save=True)

    print("Rendering demand heatmap ...")
    plot_demand_heatmap(grid, save=True)

    print("Rendering event log view ...")
    plot_anomaly_view(sample_log, save=True)

    print("Done. Check data/figures/ for saved images.")
