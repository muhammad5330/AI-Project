"""
main.py
AeroNet Lite - Main Entry Point

Integrates all five modules and runs the full 20-step simulation:

  Module 1 – Layout Validation (CSP)
  Module 2 – Fleet Selection   (Genetic Algorithm / Brute-Force)
  Module 3 – Delivery Path Planning (A*)
  Module 4 – Real-Time Disruption Handling (Optimisation + A* rerouting)
  Module 5 – Demand Forecasting & Anomaly Detection (ML Pipeline)

Usage
-----
  python main.py              # full run with GA fleet selector
  python main.py --brute      # use brute-force fleet selector
  python main.py --no-viz     # skip matplotlib dashboard
  python main.py --no-ml      # skip ML pipeline (faster demo)
"""

import sys
import io
import argparse

# Force UTF-8 output on Windows so Unicode characters print correctly
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# ─────────────────────────────────────────────────────────────
# Module imports
# ─────────────────────────────────────────────────────────────
from grid_model import (
    build_default_grid, sample_grid,
    print_grid_summary,
)
from layout_validator import run_validation
from fleet_selector import (
    select_best_fleet, build_drone_list, print_fleet_report,
    count_demand_cells,
)
from delivery_simulator import (
    generate_deliveries, build_fleet_from_selection, run_simulation,
)


# ─────────────────────────────────────────────────────────────
# CLI arguments
# ─────────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(description="AeroNet Lite Simulation")
    parser.add_argument("--brute",  action="store_true",
                        help="Use brute-force fleet selector instead of GA")
    parser.add_argument("--no-viz", action="store_true",
                        help="Skip matplotlib visualisation")
    parser.add_argument("--no-ml",  action="store_true",
                        help="Skip ML pipeline (faster demo)")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    args = _parse_args()

    sep  = "=" * 60
    sep2 = "-" * 60

    print(f"\n{sep}")
    print("  AERONET LITE – Autonomous Drone Delivery Simulation")
    print(f"  BS Data Science AI Semester Project")
    print(f"{sep}\n")

    # ──────────────────────────────────────────────────────────
    # MODULE 1 – Layout Validation (CSP)
    # ──────────────────────────────────────────────────────────
    print(f"{sep2}")
    print("  MODULE 1: Layout Validation Using CSP")
    print(f"{sep2}")

    # Demo: run validator on the sample grid (has intentional R2 violation)
    print("\n[Step 1a] Validating SAMPLE grid (demo – contains one violation)...")
    sample = sample_grid()
    run_validation(sample, label="Sample Grid (demo)")

    # Build the VALID grid for the actual simulation
    print("[Step 1b] Building DEFAULT simulation grid (all CSP rules satisfied)...")
    grid = build_default_grid()
    valid = run_validation(grid, label="Default Grid (simulation)")

    if not valid:
        print("  WARNING: Default grid has CSP violations – simulation may behave unexpectedly.")

    # ──────────────────────────────────────────────────────────
    # MODULE 2 – Fleet Selection
    # ──────────────────────────────────────────────────────────
    print(f"{sep2}")
    print("  MODULE 2: Fleet Selection")
    print(f"{sep2}")

    method = "brute" if args.brute else "ga"
    print(f"\n[Step 2] Selecting fleet using {'Brute-Force' if args.brute else 'Genetic Algorithm'}...")
    fleet = select_best_fleet(grid, method=method)
    print_fleet_report(fleet)

    # Build Drone objects from fleet selector output
    drones = build_fleet_from_selection(fleet, grid)
    print(f"  Drones created: {[d.drone_id + '(' + d.drone_type + ')' for d in drones]}")

    # ──────────────────────────────────────────────────────────
    # MODULE 5a – Demand Forecasting (before deliveries so demand
    #             can influence assignment priorities)
    # ──────────────────────────────────────────────────────────
    ml_results = {}
    if not args.no_ml:
        print(f"\n{sep2}")
        print("  MODULE 5A: Demand Forecasting (pre-simulation)")
        print(f"{sep2}\n")
        try:
            from ml_pipeline import run_ml_pipeline
            ml_results = run_ml_pipeline(grid=grid, verbose=True)
            grid       = ml_results["grid"]   # grid now has ML demand values
        except Exception as e:
            print(f"  [WARN] ML pipeline error: {e}")
            print("  Continuing without ML demand forecast.")
    else:
        print("\n  [SKIP] ML pipeline skipped (--no-ml flag).")

    # ──────────────────────────────────────────────────────────
    # MODULE 3 & 4 – Simulation (A* planning + disruption handler)
    # ──────────────────────────────────────────────────────────
    print(f"\n{sep2}")
    print("  MODULES 3 & 4: 20-Step Simulation (A* + Disruption Handling)")
    print(f"{sep2}")

    deliveries = generate_deliveries(grid, count=8)
    print(f"\n  Generated {len(deliveries)} deliveries.")

    event_log = run_simulation(drones, deliveries, grid, total_steps=20)

    # ──────────────────────────────────────────────────────────
    # MODULE 5b – Anomaly Detection (post-simulation)
    # ──────────────────────────────────────────────────────────
    if not args.no_ml:
        print(f"\n{sep2}")
        print("  MODULE 5B: Anomaly Detection (post-simulation)")
        print(f"{sep2}\n")
        try:
            from ml_pipeline import classify_drone_telemetry

            # Reuse the classifier already trained in Module 5A — no redundant retraining
            best_clf     = ml_results["best_classifier"]
            clf_features = ml_results["classifier_features"]

            # Classify each drone using telemetry features that reflect
            # the worst event recorded during the simulation (had_anomaly flag)
            print("  Live drone telemetry classification:")
            for drone in drones:
                if drone.had_anomaly:
                    # Reconstruct the anomalous reading at the fault moment
                    drop_rate  = 28.0   # sudden high battery drain (>15 threshold)
                    alt_change = 2.0
                    route_dev  = 0.5
                    speed_chg  = 1.0
                else:
                    drop_rate  = 3.5    # nominal drain per step
                    alt_change = 2.0
                    route_dev  = 5.0 if drone.status == "Rerouting" else 0.5
                    speed_chg  = 1.0
                speed = 12.0 if drone.status == "Idle" else 10.0

                record = {
                    "battery_drop":    drop_rate,
                    "speed":           speed,
                    "altitude_change": alt_change,
                    "route_deviation": route_dev,
                    "speed_change":    speed_chg,
                }
                label = classify_drone_telemetry(best_clf, clf_features, record)
                print(f"    {drone.drone_id} ({drone.status:<12}) -> {label}")
        except Exception as e:
            print(f"  [WARN] Anomaly detection error: {e}")
    else:
        print("\n  [SKIP] Anomaly detection skipped (--no-ml flag).")

    # ──────────────────────────────────────────────────────────
    # Visualisation
    # ──────────────────────────────────────────────────────────
    if not args.no_viz:
        print(f"\n{sep2}")
        print("  VISUALISATION: Generating Dashboard")
        print(f"{sep2}\n")
        try:
            from visualization import show_all
            show_all(
                grid=grid,
                drones=drones,
                deliveries=deliveries,
                event_log=event_log.all_entries(),
                save=True,
                filename="dashboard.png",
            )
        except Exception as e:
            print(f"  [WARN] Visualisation error: {e}")
    else:
        print("\n  [SKIP] Visualisation skipped (--no-viz flag).")

    # ──────────────────────────────────────────────────────────
    # Done
    # ──────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  AeroNet Lite – Simulation Complete")
    print(f"{sep}\n")


if __name__ == "__main__":
    main()
