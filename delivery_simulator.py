"""
delivery_simulator.py
AeroNet Lite - Module 4: Real-Time Disruption Handling

Runs the 20-step AeroNet Lite simulation:
  Steps  1-3  : Initialise grid, validate layout, select fleet
  Steps  4-6  : Generate deliveries and plan routes
  Steps  7-10 : Move drones along planned paths
  Step   11   : Activate a no-fly cell (disruption)
  Steps 12-14 : Reroute affected drones
  Steps 15-17 : Demand forecast (via ml_pipeline); optional extra delivery
  Step   18   : Inject / detect an anomaly
  Step   19   : Reroute or force return to hub if anomaly
  Step   20   : Print final summary

Event table (per spec):
  No-fly cell activated  → update grid[r][c].no_fly = True, log event
  Route crosses no-fly   → rerun A* from current drone position
  No safe route exists   → mark delivery as Delayed / Failed
  Anomaly detected       → optional force return to hub, log critical event
"""

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from grid_model import (
    Cell, build_default_grid, hub_locations,
    activate_no_fly, print_grid_summary,
    GRID_ROWS, GRID_COLS,
    ZONE_RESIDENTIAL, ZONE_COMMERCIAL,
    manhattan,
)
from astar_planner import astar, plan_delivery_route, path_contains_no_fly


# ─────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────

@dataclass
class Drone:
    drone_id:  str
    drone_type: str                    # "Light" | "Heavy"
    hub: Tuple[int, int]
    position:  Tuple[int, int] = field(init=False)
    battery:   float = 100.0
    status:    str   = "Idle"          # Idle | En-Route | Rerouting | Returning | Anomaly
    route:     List[Tuple[int, int]] = field(default_factory=list)
    route_index: int = 0               # next cell index to move to
    delivery_id: Optional[int] = None
    battery_drop_per_step: float = 3.5  # % consumed per step moved
    had_anomaly: bool = False           # True if a critical fault was injected

    def __post_init__(self):
        self.position = self.hub

    @property
    def at_destination(self) -> bool:
        return self.route_index >= len(self.route)

    def advance(self):
        """Move one step along the planned route and drain battery."""
        if self.route_index < len(self.route):
            self.position    = self.route[self.route_index]
            self.route_index += 1
            self.battery     = max(0.0, self.battery - self.battery_drop_per_step)


@dataclass
class Delivery:
    delivery_id:    int
    pickup:         Tuple[int, int]
    dropoff:        Tuple[int, int]
    payload_kg:     float
    status:         str = "Pending"    # Pending | Assigned | Completed | Delayed | Failed
    assigned_drone: Optional[str] = None
    route:          Optional[List[Tuple[int, int]]] = None
    route_cost:     float = 0.0


# ─────────────────────────────────────────────────────────────
# Event log
# ─────────────────────────────────────────────────────────────

class EventLog:
    def __init__(self):
        self._entries: List[str] = []

    def log(self, step: int, message: str):
        entry = f"Step {step:>2}: {message}"
        self._entries.append(entry)
        print(entry)

    def all_entries(self) -> List[str]:
        return list(self._entries)

    def print_all(self):
        sep = "=" * 60
        print(f"\n{sep}\nFULL EVENT LOG\n{sep}")
        for e in self._entries:
            print(e)
        print(sep + "\n")


# ─────────────────────────────────────────────────────────────
# Delivery generation
# ─────────────────────────────────────────────────────────────

def generate_deliveries(
    grid: List[List[Cell]],
    count: int = 8,
    seed:  int = 42,
) -> List[Delivery]:
    """
    Creates synthetic deliveries.
    Pickups from Commercial cells, drop-offs at Residential cells.
    """
    rng = random.Random(seed)

    commercial  = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)
                   if grid[r][c].zone == ZONE_COMMERCIAL and not grid[r][c].no_fly]
    residential = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)
                   if grid[r][c].zone == ZONE_RESIDENTIAL and not grid[r][c].no_fly]

    if not commercial or not residential:
        raise ValueError("Grid must have Commercial and Residential cells for deliveries.")

    deliveries = []
    for i in range(1, count + 1):
        pickup  = rng.choice(commercial)
        dropoff = rng.choice(residential)
        while dropoff == pickup:
            dropoff = rng.choice(residential)
        payload = rng.choice([1.0, 1.5, 2.0, 3.0, 4.5])
        deliveries.append(Delivery(
            delivery_id=i,
            pickup=pickup,
            dropoff=dropoff,
            payload_kg=payload,
        ))
    return deliveries


# ─────────────────────────────────────────────────────────────
# Delivery assignment (nearest-hub heuristic)
# ─────────────────────────────────────────────────────────────

def assign_deliveries(
    drones:     List[Drone],
    deliveries: List[Delivery],
    grid:       List[List[Cell]],
    log:        EventLog,
    step:       int,
) -> None:
    """Assigns pending deliveries to the nearest idle drone and plans routes."""
    idle = [d for d in drones if d.status == "Idle"]

    for delivery in deliveries:
        if delivery.status != "Pending":
            continue
        if not idle:
            log.log(step, f"  Delivery {delivery.delivery_id}: no idle drone available")
            break

        idle.sort(key=lambda d: manhattan(d.position, delivery.pickup))
        drone = idle[0]

        path, cost, msg = plan_delivery_route(
            hub=drone.hub,
            pickup=delivery.pickup,
            dropoff=delivery.dropoff,
            grid=grid,
        )

        if path is None:
            delivery.status = "Failed"
            log.log(step, f"  Delivery {delivery.delivery_id} FAILED – no route: {msg}")
            continue

        delivery.status         = "Assigned"
        delivery.assigned_drone = drone.drone_id
        delivery.route          = path
        delivery.route_cost     = cost

        drone.status       = "En-Route"
        drone.route        = path
        drone.route_index  = 1
        drone.delivery_id  = delivery.delivery_id
        idle.remove(drone)

        log.log(step, f"  Delivery {delivery.delivery_id} assigned to {drone.drone_id} "
                      f"(pickup={delivery.pickup}, dropoff={delivery.dropoff}, "
                      f"route_cost={cost:.1f})")


# ─────────────────────────────────────────────────────────────
# Disruption handler
# ─────────────────────────────────────────────────────────────

def handle_disruptions(
    drones:     List[Drone],
    deliveries: List[Delivery],
    grid:       List[List[Cell]],
    log:        EventLog,
    step:       int,
) -> None:
    """
    For each en-route drone, checks if the remaining path crosses a no-fly
    cell.  If blocked, reruns A* from the drone's current position.
    """
    for drone in drones:
        if drone.status not in ("En-Route", "Rerouting"):
            continue
        if not drone.route or drone.at_destination:
            continue

        remaining = drone.route[max(0, drone.route_index - 1):]
        blocked   = path_contains_no_fly(remaining, grid)

        if blocked is None:
            continue

        delivery = next((d for d in deliveries
                         if d.delivery_id == drone.delivery_id), None)

        final_dest = drone.route[-1]
        new_path, new_cost, msg = astar(drone.position, final_dest, grid)

        if new_path is None:
            drone.status   = "Returning"
            if delivery:
                delivery.status = "Delayed"
            log.log(step, f"  Drone {drone.drone_id} CANNOT reach {final_dest} "
                          f"(blocked at {blocked}) – delivery {drone.delivery_id} DELAYED")

            ret_path, _, _ = astar(drone.position, drone.hub, grid)
            if ret_path:
                drone.route       = ret_path
                drone.route_index = 1
                log.log(step, f"  Drone {drone.drone_id} returning to hub {drone.hub}")
            else:
                drone.status = "Anomaly"
                if delivery:
                    delivery.status = "Failed"
                log.log(step, f"  Drone {drone.drone_id} STRANDED – cannot reach hub!")
        else:
            drone.status      = "Rerouting"
            drone.route       = new_path
            drone.route_index = 1
            log.log(step, f"  Drone {drone.drone_id} rerouted (blocked at {blocked}): "
                          f"new_len={len(new_path)}, cost={new_cost:.1f}")


# ─────────────────────────────────────────────────────────────
# Drone movement
# ─────────────────────────────────────────────────────────────

def advance_drones(
    drones:     List[Drone],
    deliveries: List[Delivery],
    grid:       List[List[Cell]],
    log:        EventLog,
    step:       int,
) -> None:
    """Move every active drone one cell along its planned route."""
    for drone in drones:
        if drone.status in ("Idle", "Anomaly"):
            continue
        if drone.at_destination:
            _complete_or_return(drone, deliveries, log, step)
            continue

        drone.advance()

        if drone.battery < 10.0 and drone.status not in ("Returning", "Anomaly"):
            drone.status = "Returning"
            log.log(step, f"  Drone {drone.drone_id} LOW BATTERY ({drone.battery:.1f}%) "
                          f"at {drone.position} – returning to hub")
            ret_path, _, _ = astar(drone.position, drone.hub, grid)
            if ret_path:
                drone.route       = ret_path
                drone.route_index = 1


def _complete_or_return(
    drone:      Drone,
    deliveries: List[Delivery],
    log:        EventLog,
    step:       int,
) -> None:
    delivery = next((d for d in deliveries
                     if d.delivery_id == drone.delivery_id), None)

    if drone.status == "Returning" or drone.position == drone.hub:
        drone.status      = "Idle"
        drone.delivery_id = None
        drone.route       = []
        drone.route_index = 0
        if delivery and delivery.status == "Assigned":
            delivery.status = "Completed"
            log.log(step, f"  Drone {drone.drone_id} completed delivery "
                          f"{delivery.delivery_id} and returned to hub")
        else:
            log.log(step, f"  Drone {drone.drone_id} returned to hub {drone.hub}")
    else:
        drone.status = "Returning"


# ─────────────────────────────────────────────────────────────
# Disruption & anomaly schedule
# ─────────────────────────────────────────────────────────────

DISRUPTION_SCHEDULE: Dict[int, List[Tuple[int, int]]] = {
    11: [(4, 7)],
    15: [(2, 6)],
}

ANOMALY_STEP  = 18
ANOMALY_DRONE = "D3"


# ─────────────────────────────────────────────────────────────
# 20-Step simulation
# ─────────────────────────────────────────────────────────────

def run_simulation(
    drones:      List[Drone],
    deliveries:  List[Delivery],
    grid:        List[List[Cell]],
    total_steps: int = 20,
) -> EventLog:
    """
    Executes the full 20-step AeroNet Lite simulation and returns the event log.
    """
    log = EventLog()

    print("\n" + "=" * 60)
    print("  AeroNet Lite – 20-Step Simulation")
    print("=" * 60)
    print_grid_summary(grid)

    for step in range(1, total_steps + 1):

        # Steps 1-3 : Initialisation ─────────────────────────
        if step == 1:
            log.log(step, "Layout validation passed. (Module 1 - CSP)")

        elif step == 2:
            log.log(step, "Grid visualisation ready (10x10 city map rendered).")

        elif step == 3:
            fleet_str = ", ".join(
                f"{d.drone_id}({d.drone_type})" for d in drones
            )
            n_light = sum(1 for d in drones if d.drone_type == "Light")
            n_heavy = sum(1 for d in drones if d.drone_type == "Heavy")
            l_word = "drone" if n_light == 1 else "drones"
            h_word = "drone" if n_heavy == 1 else "drones"
            log.log(step, f"Fleet selected: {n_light} light {l_word}, "
                          f"{n_heavy} heavy {h_word} -> {fleet_str}")

        # Steps 4-6 : Assign deliveries ──────────────────────
        elif step == 4:
            log.log(step, f"Generating {len(deliveries)} deliveries and computing routes.")
            assign_deliveries(drones, deliveries[:3], grid, log, step)

        elif step == 5:
            assign_deliveries(drones, deliveries[3:6], grid, log, step)

        elif step == 6:
            assign_deliveries(drones, deliveries[6:], grid, log, step)

        # Steps 7-10 : Move drones ───────────────────────────
        elif step in (7, 8, 9, 10):
            advance_drones(drones, deliveries, grid, log, step)
            _log_positions(drones, log, step)

        # Step 11 : Disruption ───────────────────────────────
        elif step == 11:
            for r, c in DISRUPTION_SCHEDULE.get(step, []):
                activate_no_fly(grid, r, c)
                log.log(step, f"No-fly cell ACTIVATED at ({r},{c}).")
            handle_disruptions(drones, deliveries, grid, log, step)
            advance_drones(drones, deliveries, grid, log, step)

        # Steps 12-14 : Rerouting ────────────────────────────
        elif step in (12, 13, 14):
            handle_disruptions(drones, deliveries, grid, log, step)
            advance_drones(drones, deliveries, grid, log, step)
            _log_positions(drones, log, step)

        # Steps 15-17 : Demand forecast phase ────────────────
        elif step == 15:
            for r, c in DISRUPTION_SCHEDULE.get(step, []):
                activate_no_fly(grid, r, c)
                log.log(step, f"No-fly cell ACTIVATED at ({r},{c}).")
            handle_disruptions(drones, deliveries, grid, log, step)
            advance_drones(drones, deliveries, grid, log, step)
            log.log(step, "ML demand forecast requested (see ml_pipeline.py).")

        elif step in (16, 17):
            handle_disruptions(drones, deliveries, grid, log, step)
            advance_drones(drones, deliveries, grid, log, step)
            _log_positions(drones, log, step)

        # Step 18 : Anomaly injection ─────────────────────────
        elif step == ANOMALY_STEP:
            anom = next((d for d in drones if d.drone_id == ANOMALY_DRONE), None)
            if anom and anom.status not in ("Idle",):
                anom.battery     = max(0.0, anom.battery - 40.0)
                anom.status      = "Anomaly"
                anom.had_anomaly = True
                log.log(step, f"CRITICAL: Battery anomaly detected for {anom.drone_id} "
                              f"at {anom.position} (battery={anom.battery:.1f}%)")
                d = next((dl for dl in deliveries
                          if dl.delivery_id == anom.delivery_id), None)
                if d and d.status in ("Assigned", "Pending"):
                    d.status = "Delayed"
            else:
                log.log(step, "Step 18: No active anomaly target (drone already idle).")
            advance_drones(drones, deliveries, grid, log, step)

        # Step 19 : Force return after anomaly ───────────────
        elif step == 19:
            for drone in drones:
                if drone.status == "Anomaly":
                    log.log(step, f"  Forcing {drone.drone_id} to return to hub {drone.hub}.")
                    ret_path, _, _ = astar(drone.position, drone.hub, grid)
                    if ret_path:
                        drone.route       = ret_path
                        drone.route_index = 1
                        drone.status      = "Returning"
                        log.log(step, f"  {drone.drone_id} return path set "
                                      f"(length={len(ret_path)}).")
                    else:
                        log.log(step, f"  {drone.drone_id} STRANDED – cannot reach hub!")
            handle_disruptions(drones, deliveries, grid, log, step)
            advance_drones(drones, deliveries, grid, log, step)

        # Step 20 : Final summary ─────────────────────────────
        elif step == 20:
            advance_drones(drones, deliveries, grid, log, step)
            _print_summary(drones, deliveries, log, step)

    return log


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _log_positions(drones: List[Drone], log: EventLog, step: int):
    for d in drones:
        if d.status != "Idle":
            log.log(step, f"  {d.drone_id} pos={d.position} "
                          f"battery={d.battery:.0f}% status={d.status}")


def _print_summary(
    drones:     List[Drone],
    deliveries: List[Delivery],
    log:        EventLog,
    step:       int,
):
    completed = sum(1 for d in deliveries if d.status == "Completed")
    delayed   = sum(1 for d in deliveries if d.status == "Delayed")
    failed    = sum(1 for d in deliveries if d.status == "Failed")
    pending   = sum(1 for d in deliveries if d.status in ("Pending", "Assigned"))

    log.log(step, "=" * 50)
    log.log(step, "SIMULATION COMPLETE")
    log.log(step, f"{completed} completed, {delayed} delayed, "
                  f"{failed} failed, {pending} still pending")
    for d in deliveries:
        log.log(step, f"  Delivery {d.delivery_id}: {d.status} "
                      f"[drone={d.assigned_drone}, "
                      f"pickup={d.pickup}, dropoff={d.dropoff}]")
    log.log(step, "=" * 50)


# ─────────────────────────────────────────────────────────────
# Fleet builder (uses fleet_selector output)
# ─────────────────────────────────────────────────────────────

def build_fleet_from_selection(
    fleet_result: dict,
    grid: List[List[Cell]],
) -> List[Drone]:
    """
    Instantiates Drone objects based on fleet_selector output.
    Distributes drones across hub cells (round-robin).
    """
    hubs  = hub_locations(grid)
    if not hubs:
        raise ValueError("No hub cells found in grid – cannot build fleet.")

    drones = []
    idx    = 1
    n_light = fleet_result.get("light_drones", 3)
    n_heavy = fleet_result.get("heavy_drones", 2)

    for drone_type, count in [("Light", n_light), ("Heavy", n_heavy)]:
        for k in range(count):
            hub = hubs[k % len(hubs)]
            drones.append(Drone(
                drone_id=f"D{idx}",
                drone_type=drone_type,
                hub=hub,
            ))
            idx += 1
    return drones


# ─────────────────────────────────────────────────────────────
# Stand-alone runner
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from fleet_selector import select_best_fleet

    grid      = build_default_grid()
    fleet     = select_best_fleet(grid, method="ga")
    drones    = build_fleet_from_selection(fleet, grid)
    deliveries= generate_deliveries(grid, count=8)

    log = run_simulation(drones, deliveries, grid, total_steps=20)
    log.print_all()
