# AeroNet Lite — Complete Project Reference

> BS Data Science — AI Semester Project  
> Autonomous Drone Delivery Simulation with CSP, Fleet Planning, A* Routing, Real-Time Replanning, Demand Forecasting, and Anomaly Detection

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Module 0 — Shared Grid Model](#3-module-0--shared-grid-model)
4. [Module 1 — Layout Validation (CSP)](#4-module-1--layout-validation-csp)
5. [Module 2 — Fleet Selection (GA / Brute-Force)](#5-module-2--fleet-selection-ga--brute-force)
6. [Module 3 — Delivery Path Planning (A*)](#6-module-3--delivery-path-planning-a)
7. [Module 4 — Real-Time Disruption Handling](#7-module-4--real-time-disruption-handling)
8. [Module 5 — ML Pipeline (Demand Forecasting + Anomaly Detection)](#8-module-5--ml-pipeline)
9. [Visualization Module](#9-visualization-module)
10. [20-Step Simulation Scenario](#10-20-step-simulation-scenario)
11. [Datasets — What to Download and Where](#11-datasets--what-to-download-and-where)
12. [File Structure](#12-file-structure)
13. [How to Run](#13-how-to-run)
14. [Rubric Alignment](#14-rubric-alignment)
15. [Key Concepts for Viva](#15-key-concepts-for-viva)

---

## 1. Project Overview

**AeroNet Lite** is a drone delivery simulator that models a city as a **10×10 grid**. The system:

- Validates the city layout against operating rules (CSP)
- Selects an optimal drone fleet within a budget (GA / Brute-Force)
- Plans shortest safe delivery routes (A*)
- Reacts to real-time no-fly disruptions by replanning (A* rerouting)
- Predicts delivery demand using ML regression
- Detects drone flight anomalies using ML classification

### Simplifications vs. original scope

| Original scope | AeroNet Lite simplification |
|---|---|
| Full city-scale fleet | 10×10 grid simulation |
| ACO, GA, CSP, A*, clustering | CSP, heuristic/GA, A*, regression, classification |
| Complex vehicle routing problem | Nearest-drone assignment + A* path planning |
| Full real-time UI with overlays | matplotlib / Streamlit dashboard |
| Large integrated simulator | 20-step console + visual simulation |

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────┐
│                    main.py                          │
│   (orchestrates all modules in sequence)            │
└────────────┬───────────────────────────────────────┘
             │
   ┌─────────▼──────────┐    ┌──────────────────────┐
   │   grid_model.py    │◄───│  All other modules   │
   │  (shared 10×10     │    │  read/write this     │
   │   Cell dataclass)  │    └──────────────────────┘
   └─────────┬──────────┘
             │
   ┌─────────┴──────────────────────────────────────┐
   │                                                 │
   ▼             ▼             ▼            ▼        ▼
layout_validator  fleet_selector  astar_planner  delivery_simulator  ml_pipeline
  (Module 1)       (Module 2)     (Module 3)      (Module 4)         (Module 5)
   CSP checks      GA/brute        A* search      disruption         regression +
                   optimisation    path planning   handling           classification
```

**Data flow (shared grid model):**

| Component | Reads from grid | Writes to grid |
|---|---|---|
| Layout Validator | zone, is_hub, is_charging, is_medical_pickup | Validation results only |
| Fleet Selector | is_hub locations, demand counts | Selected drone list |
| Path Planner | no_fly flags, zone (cost), is_hub | Routes |
| Disruption Handler | current routes, no_fly flags | Updated no_fly flags |
| ML Pipeline | density, zone (as features) | demand (predicted value per cell) |
| Visualization | Everything | Nothing |

---

## 3. Module 0 — Shared Grid Model

**File:** `grid_model.py`

### Cell dataclass

```python
@dataclass
class Cell:
    row: int
    col: int
    zone: str          # ZONE_* constant
    density: int       # population proxy (people/sq-km)
    is_hub: bool       # drone launch/return point
    is_charging: bool  # battery charging pad
    is_medical_pickup: bool
    no_fly: bool       # routing blocked when True
    demand: float      # ML-predicted delivery demand (0-10 scale)
```

### Zone types

| Constant | String | Meaning |
|---|---|---|
| ZONE_RESIDENTIAL | "Residential" | Housing areas — delivery destinations |
| ZONE_COMMERCIAL | "Commercial" | Shops — pickup origins; movement cost 0.8 |
| ZONE_INDUSTRIAL | "Industrial" | Factories — restricted adjacency |
| ZONE_HOSPITAL | "Hospital" | Medical facilities — need nearby pickup |
| ZONE_SCHOOL | "School" | Schools — restricted adjacency to Industrial |
| ZONE_OPEN | "Open" | Undeveloped land — default |

### Key functions

| Function | Purpose |
|---|---|
| `create_empty_grid()` | 10×10 all-Open grid |
| `sample_grid()` | Demo grid with intentional R2 violation |
| `build_default_grid()` | Valid simulation grid (all CSP rules pass) |
| `hub_locations(grid)` | Returns list of (row,col) hub positions |
| `activate_no_fly(grid, r, c)` | Called by disruption handler |
| `print_grid_summary(grid)` | ASCII map to console |
| `manhattan(a, b)` | `abs(r1-r2) + abs(c1-c2)` |

### Default grid layout

```
     0    1    2    3    4    5    6    7    8    9
0  [ R ,  R ,  R ,  R ,  .  ,  .  ,  .  ,  S ,  S ,  .  ]
1  [ R ,  * ,  R ,  ^ ,  .  ,  .  ,  .  ,  .  ,  .  ,  .  ]  (*=hub, ^=charging)
2  [ R ,  R ,  R ,  .  ,  .  ,  .  ,  .  ,  H ,  + ,  .  ]  (H=hospital, +=medical pickup)
3  [ .  ,  .  ,  .  ,  .  ,  C ,  C ,  C ,  C ,  .  ,  .  ]
4  [ .  ,  .  ,  .  ,  .  ,  C ,  C ,  C ,  C ,  .  ,  .  ]
5  [ .  ,  .  ,  .  ,  .  ,  C ,  C ,  C ,  C ,  .  ,  .  ]
6  [ .  ,  .  ,  .  ,  .  ,  .  ,  .  ,  X ,  X ,  .  ,  .  ]  (X=no-fly)
7  [ .  ,  .  ,  .  ,  .  ,  .  ,  .  ,  .  ,  R ,  R ,  R ]
8  [ I  ,  I  ,  .  ,  .  ,  .  ,  .  ,  ^ ,  R ,  * ,  R ]  (hub at 8,8)
9  [ I  ,  I  ,  .  ,  .  ,  .  ,  .  ,  .  ,  R ,  R ,  R ]
```

---

## 4. Module 1 — Layout Validation (CSP)

**File:** `layout_validator.py`  
**AI Technique:** Constraint Satisfaction Problem

### What is CSP?

A CSP consists of:
- **Variables** — the grid cells
- **Domains** — possible zone/flag assignments for each cell
- **Constraints** — rules that must hold between cells

The validator is a **constraint checker** (not a solver): it examines an already-assigned grid and reports which constraints are violated.

### The four constraints

| ID | Constraint | Implementation |
|---|---|---|
| R1 | Industrial cells cannot be directly adjacent to Schools or Hospitals | For each Industrial cell, check its 4 neighbours |
| R2 | Every Residential cell must be within 3 Manhattan cells of a Hub | For every Residential cell, find `min(manhattan(cell, hub))` for all hubs |
| R3 | Every Hub must have a Charging Pad within 2 cells | For every hub, find `min(manhattan(hub, pad))` for all pads |
| R4 | At least one Hospital must have a Medical Pickup within 1 cell | Check all (hospital, pickup) pairs |

### Key functions

```python
get_neighbors(row, col)        # 4 valid adjacent cells
manhattan(a, b)                # |r1-r2| + |c1-c2|
check_industrial_safety(grid)  # R1 violations
check_residential_coverage(grid) # R2 violations
check_hub_charging(grid)       # R3 violations
check_medical_access(grid)     # R4 violations
run_validation(grid, label)    # Runs all 4, prints report, returns bool
```

### Example output

```
=======================================================
  LAYOUT VALIDATION REPORT - Default Grid
=======================================================
  R1 - Industrial safety    : PASS
  R2 - Residential coverage : PASS
  R3 - Hub charging         : PASS
  R4 - Medical access       : PASS

  Layout validity = True  (all constraints satisfied)
=======================================================
```

---

## 5. Module 2 — Fleet Selection (GA / Brute-Force)

**File:** `fleet_selector.py`  
**AI Technique:** Heuristic Search / Genetic Algorithm

### Drone types

| Type | Cost ($) | Payload | Range | Use case |
|---|---|---|---|---|
| Light | 1,000 | 2 kg | 12 cells | Small parcels, nearby deliveries |
| Heavy | 1,800 | 5 kg | 20 cells | Medical packages, long-range |

**Budget:** $10,000

### Fitness function (from spec)

```
score = (0.75 × coverage_percentage) - (0.25 × budget_used_percentage)
```

- `coverage_percentage`: estimated % of demand cells served by the fleet (capped at 100%)
- `budget_used_percentage`: total cost / $10,000 × 100

A high score rewards demand coverage while penalizing unnecessary spending.

### Solver 1 — Brute Force

Tries every integer combination `(light, heavy)` with `0 ≤ light, heavy ≤ 10` where `total_cost ≤ BUDGET`. Keeps the combination with the highest fitness score. O(N²) complexity — tractable for small search space.

### Solver 2 — Genetic Algorithm

**Chromosome encoding:** `[light_count, heavy_count]` (two integers)

**Operators:**
| Operator | Implementation |
|---|---|
| Selection | Tournament selection (k=3 random candidates, best wins) |
| Crossover | Single-point: `child = [parent1[0], parent2[1]]` |
| Mutation | Each gene independently mutated by ±1 with rate 0.3 |
| Elitism | Best individual carries over unchanged to next generation |

**Termination:** Fixed generations (default 50, population 30).

### Key functions

```python
fitness(light, heavy, demand_cells)  # returns scalar score
select_fleet_brute(demand_cells)     # brute-force solver
select_fleet_ga(demand_cells)        # GA solver
select_best_fleet(grid, method)      # public API
build_fleet_from_selection(fleet, grid) # in delivery_simulator.py
```

---

## 6. Module 3 — Delivery Path Planning (A*)

**File:** `astar_planner.py`  
**AI Technique:** A* Search

### A* design choices

| Item | Choice | Reason |
|---|---|---|
| State | `(row, col)` grid coordinate | Simple and easy to visualize |
| Actions | Move up/down/left/right | Matches grid adjacency |
| Path cost | 1.0 per normal move, 0.8 for Commercial corridor | Models faster commercial-zone flights |
| Blocked nodes | Cells where `no_fly = True` | Safety rule |
| Heuristic | Manhattan distance | Admissible for 4-direction grid movement |

### Why Manhattan distance is admissible

An admissible heuristic **never overestimates** the true cost. Since each step costs at least 0.8 and the minimum number of steps from `a` to `b` is `manhattan(a, b)`, the heuristic `manhattan(a, b)` is always ≤ actual cost. A* with an admissible heuristic is **guaranteed to find the optimal path**.

### Full delivery route

A complete delivery route visits four waypoints:

```
Hub → Pickup → Drop-off → Hub
```

Each segment is solved separately with A*, then concatenated (duplicate junction nodes removed).

### Key functions

```python
astar(start, goal, grid)
    → (path, cost, message)
    # path  = list of (row, col), or None if blocked
    # cost  = total movement cost
    # message = "OK" or failure reason

plan_delivery_route(hub, pickup, dropoff, grid)
    → (full_path, total_cost, message)

path_contains_no_fly(path, grid)
    → (row, col) of first blocked cell, or None
```

---

## 7. Module 4 — Real-Time Disruption Handling

**File:** `delivery_simulator.py`  
**AI Technique:** Optimization / A* Rerouting

### Drone state machine

```
Idle → En-Route → Rerouting → Returning → Idle
                      ↓
                   Anomaly
```

| Status | Meaning |
|---|---|
| Idle | At hub, waiting for assignment |
| En-Route | Following planned route |
| Rerouting | Path blocked, new A* route computed |
| Returning | Returning to hub (low battery or delivery done) |
| Anomaly | Critical fault detected |

### Disruption event table

| Event | System action | Log example |
|---|---|---|
| No-fly cell activated | `activate_no_fly(grid, r, c)` | `Step 11: No-fly cell ACTIVATED at (4,7)` |
| Route crosses no-fly | Rerun `astar(current_pos, final_dest, grid)` | `Drone D2 rerouted: new_len=8, cost=7.2` |
| No safe route | Mark delivery Delayed, try returning to hub | `Drone D3 CANNOT reach (8,8) - DELAYED` |
| Anomaly detected | Drop battery, set status=Anomaly | `CRITICAL: Battery anomaly for D3` |

### Key data classes

**Drone:**
```python
drone_id, drone_type, hub, position, battery, status,
route, route_index, delivery_id, battery_drop_per_step
```

**Delivery:**
```python
delivery_id, pickup, dropoff, payload_kg, status,
assigned_drone, route, route_cost
```

### Assignment strategy

Nearest-idle-drone heuristic: sort idle drones by `manhattan(drone.position, delivery.pickup)`, assign the closest one.

---

## 8. Module 5 — ML Pipeline

**File:** `ml_pipeline.py`  
**AI Techniques:** Linear Regression, Random Forest Regressor, Decision Tree, KNN

### Part A — Demand Forecasting

**Goal:** Predict hourly delivery demand so the fleet selector can plan for high-demand zones.

**Dataset:** Bike Sharing Demand (Kaggle) — used as a proxy because it has hourly demand data correlated with weather and time, matching drone delivery patterns.

**Features used:**
```
hour, day, month, season, holiday, workingday,
weather, temp, atemp, humidity, windspeed
```

**Target:** `count` (number of rentals/deliveries per hour)

**Models trained:**
| Model | Metric | Why |
|---|---|---|
| Linear Regression | MAE, RMSE | Baseline — simple and explainable |
| Random Forest Regressor | MAE, RMSE | Better accuracy; provides feature importances |

**Grid integration:** The trained RF regressor predicts demand for each of the 100 grid cells (using zone type and density as feature proxies). Values are normalised 0–10 and stored in `cell.demand`.

**Fallback:** If no dataset CSV is found, a synthetic dataset is generated automatically using known demand patterns (rush-hours, weekdays, temperature effects).

### Part B — Anomaly Detection

**Goal:** Classify drone telemetry events as Normal or one of three anomaly types.

**Synthetic labelling rules (explained for viva):**

| Class | Rule | Key feature |
|---|---|---|
| Normal (0) | Battery drops gradually; route deviation low | battery_drop ≤ 8, route_deviation ≤ 1.5 |
| Battery Anomaly (1) | Sudden high battery drain | battery_drop > 15 %/step |
| Route Anomaly (2) | Drone far from planned path | route_deviation > 3 cells |
| Sensor Spike (3) | Altitude or speed suddenly jumps | altitude_change > 20 m OR speed_change > 10 m/s |

**Features:**
```
battery_drop, speed, altitude_change, route_deviation, speed_change
```

**Models trained:**
| Model | Role |
|---|---|
| Decision Tree (primary) | Simple, explainable at viva; shows decision rules |
| Random Forest | Best accuracy; used for production classification |
| KNN (k=5) | Comparison baseline |

**Metrics reported:** Accuracy, Classification Report (precision/recall/F1 per class), Confusion Matrix.

### Key functions

```python
load_demand_data()               # loads real or generates synthetic demand
train_demand_models(df)          # trains LR and RF, prints MAE/RMSE
forecast_grid_demand(model, features, grid)  # updates cell.demand
generate_flight_log(n, ratio)    # synthetic telemetry dataset
train_anomaly_classifiers(df)    # trains DT, RF, KNN; prints results
classify_drone_telemetry(model, features, record)  # live classification
run_ml_pipeline(grid)            # runs everything, returns result dict
```

---

## 9. Visualization Module

**File:** `visualization.py`  
**Library:** matplotlib (Agg backend — works on all platforms)

### Four views

| View | Function | What it shows |
|---|---|---|
| Zone Map | `plot_zone_map(grid)` | Colour-coded zones + hub/charging/medical symbols |
| Route Map | `plot_route_map(grid, drones, deliveries)` | Drone paths overlaid on zone grid; P=pickup, D=dropoff |
| Demand Heatmap | `plot_demand_heatmap(grid)` | ML-predicted demand per cell (YlOrRd colormap) |
| Anomaly View | `plot_anomaly_view(event_log)` | Simulation event log as text panel |

### Combined dashboard

```python
show_all(grid, drones, deliveries, event_log, save=True)
```

Renders all four views in a 2×2 matplotlib figure. Saved to `data/figures/dashboard.png`.

---

## 10. 20-Step Simulation Scenario

**File:** `delivery_simulator.py`, `main.py`

| Step range | What happens |
|---|---|
| 1–3 | Init grid, validate layout (CSP), select fleet |
| 4–6 | Generate 8 deliveries and compute A* routes |
| 7–10 | Move drones along planned paths, log positions |
| 11 | Activate no-fly cell at (4,7) — triggers rerouting |
| 12–14 | Reroute affected drones; continue movement |
| 15–17 | Second no-fly at (2,6); ML demand forecast logged |
| 18 | Battery anomaly injected for drone D3 |
| 19 | D3 forced to return to hub |
| 20 | Final summary: completed / delayed / failed deliveries |

### Minimum required event log entries (from spec)

```
Step  1: Layout validation passed. (Module 1 - CSP)
Step  3: Fleet selected: 3 light drones, 2 heavy drones.
Step  5:   Delivery 4 assigned to Drone D2.
Step 11: No-fly cell ACTIVATED at (4,7).
Step 12:   Drone D2 rerouted successfully.
Step 18: CRITICAL: Battery anomaly detected for D3.
Step 20: SIMULATION COMPLETE. 8 completed, 1 delayed, 1 failed.
```

---

## 11. Datasets — What to Download and Where

### Dataset 1 (PRIMARY — Demand Forecasting)

**Bike Sharing Demand**  
**URL:** https://www.kaggle.com/c/bike-sharing-demand  
**Files to download:** `train.csv`  
**Place at:** `data/raw/train.csv`  
**Why:** Clean, beginner-friendly time-series demand dataset with weather features — ideal proxy for drone delivery demand.

**How used:**
- `hour`, `temp`, `weather`, `workingday` → features
- `count` → target (deliveries predicted per hour)
- Trained Linear Regression + Random Forest Regressor

---

### Dataset 2 (ALTERNATIVE — Demand Forecasting)

**Amazon Delivery Dataset**  
**URL:** https://www.kaggle.com/datasets/sujalsuthar/amazon-delivery-dataset  
**File:** varies  
**Place at:** `data/raw/amazon_delivery.csv`  
**Why:** Contains real delivery order data — more realistic for drone delivery use case.

---

### Dataset 3 (OPTIONAL — Grid Density)

**US City Population Densities**  
**URL:** https://www.kaggle.com/datasets/mmcgurr/us-city-population-densities  
**Why:** Map density values (Low/Medium/High) to grid cells instead of using hardcoded values. Not required — the code uses hardcoded density values by default.

---

### Dataset 4 (OPTIONAL — Anomaly Detection with Real Telemetry)

**ALFA UAV Fault and Anomaly Detection**  
**URL:** https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963  
**Why:** Real UAV flight telemetry with labelled faults — use instead of synthetic anomaly data for stronger evaluation.

---

### Dataset 5 (ALTERNATIVE — Anomaly Detection)

**Supplemental Drone Telemetry Data and Operations Log**  
**URL:** https://www.kaggle.com/datasets/samsudeenashad/supplemental-drone-telemetry-data-and-operations-log  
**Why:** Drone flight logs for anomaly or operational event analysis.

---

### Practical recommendation (from spec)

- **Use Bike Sharing Demand for regression** — it is clean and beginner-friendly.
- **Use synthetic anomaly data** unless real UAV telemetry is easy to load. The synthetic data is auto-generated if no CSV is found.
- **Population density** — only needed to assign Low/Medium/High grid labels; not for complex mapping.
- **Clearly mention all assumptions** in the final report.

> **Note:** The ML pipeline automatically falls back to synthetic data if no real dataset CSV is found. You can run the full simulation without downloading anything.

---

## 12. File Structure

```
AI Project/
├── grid_model.py          # Module 0 — shared 10x10 Cell grid
├── layout_validator.py    # Module 1 — CSP constraint checker
├── fleet_selector.py      # Module 2 — GA / brute-force fleet optimiser
├── astar_planner.py       # Module 3 — A* path planning
├── delivery_simulator.py  # Module 4 — 20-step simulation + disruption handling
├── ml_pipeline.py         # Module 5 — demand forecasting + anomaly detection
├── visualization.py       # Dashboard — 4 matplotlib views
├── main.py                # Entry point — integrates all modules
│
├── data/
│   ├── raw/               # Place downloaded CSVs here
│   │   ├── train.csv      ← Bike Sharing Demand (primary)
│   │   └── amazon_delivery.csv ← alternative
│   ├── processed/         # Auto-generated by ml_pipeline.py
│   │   ├── demand_features.csv
│   │   ├── synthetic_demand.csv   (if no real data)
│   │   └── synthetic_telemetry.csv
│   └── figures/           # Auto-generated by visualization.py
│       └── dashboard.png
│
├── notebooks/
│   ├── demand_forecasting.ipynb
│   └── anomaly_classifier.ipynb
│
└── project.md             # This file
```

---

## 13. How to Run

### Install dependencies

```bash
pip install numpy pandas scikit-learn matplotlib
```

### Run full simulation (default)

```bash
python main.py
```

### Command-line options

```bash
python main.py --brute     # brute-force fleet selector instead of GA
python main.py --no-viz    # skip matplotlib dashboard
python main.py --no-ml     # skip ML pipeline (fastest demo)
```

### Run individual modules

```bash
python grid_model.py        # print both grid layouts
python layout_validator.py  # CSP validation demo
python fleet_selector.py    # compare brute vs GA
python astar_planner.py     # A* path demo
python delivery_simulator.py # full simulation (standalone)
python ml_pipeline.py       # ML pipeline (standalone)
python visualization.py     # save sample figures
```

### With Bike Sharing data (for real ML results)

1. Download `train.csv` from Kaggle Bike Sharing Demand competition
2. Place at `data/raw/train.csv`
3. Run `python main.py`

---

## 14. Rubric Alignment

| Rubric area | How AeroNet Lite satisfies it |
|---|---|
| Design document | `project.md` explains each module, algorithm choice, data model, UI plan |
| Technical implementation | Each module works standalone and integrates through shared grid model |
| AI concept coverage | CSP (Module 1), Search/A* (Module 3), Optimization/GA (Module 2), Regression (Module 5A), Classification (Module 5B) |
| Viva and defense | Algorithms are simple enough to explain from first principles |
| Interface and presentation | Zone map, route overlay, demand heatmap, event log all implemented |

### Submission checklist

- [x] Working Python project with clear folder structure
- [x] 10×10 grid visualisation (zone map)
- [x] CSP layout validator with failed rule reporting and fix suggestions
- [x] Fleet selection result under budget (GA + brute-force)
- [x] A* route planner that avoids no-fly cells
- [x] Rerouting demonstration after disruption (steps 11–14)
- [x] Regression model with MAE and RMSE (Linear Regression + Random Forest)
- [x] Classifier with accuracy and confusion matrix (Decision Tree + RF + KNN)
- [x] 20-step simulation event log
- [ ] Short final report (write separately)

---

## 15. Key Concepts for Viva

### CSP (Constraint Satisfaction Problem)

**What it is:** A problem defined by variables, domains, and constraints. The solver assigns values to variables such that all constraints are satisfied.

**In this project:** The grid cells are variables. Their zone types and facility flags are their domain values. The four rules (R1–R4) are constraints. The validator checks whether the current assignment satisfies all constraints and reports violations.

**Why not a solver?** Students manually define the grid, then validate it. Automatically generating a valid grid would require backtracking CSP search — the simpler approach is to define a known layout and verify it.

---

### A* Search

**What it is:** A best-first search algorithm that uses `f(n) = g(n) + h(n)` where `g` is the cost from start to current node and `h` is the heuristic estimate to the goal.

**Why it is optimal:** With an admissible heuristic (never overestimates), A* always finds the shortest path.

**Heuristic used:** Manhattan distance — admissible because diagonal moves are not allowed, so the minimum actual cost from any cell to another is at least the Manhattan distance.

**Commercial corridor discount:** Moving through a Commercial cell costs 0.8 instead of 1.0, simulating faster drone lanes over commercial zones.

---

### Genetic Algorithm

**What it is:** A population-based metaheuristic that evolves solutions using operators inspired by biological evolution.

**Chromosome:** `[light_count, heavy_count]` — two integers encoding a fleet composition.

**Operators:**
- **Selection:** Tournament (choose best of 3 random candidates) — preserves diversity.
- **Crossover:** Single-point (swap second gene) — combines two parents.
- **Mutation:** ±1 on each gene with probability 0.3 — explores new solutions.
- **Elitism:** Keep best solution — prevents losing the best found so far.

**Why GA for fleet selection?** The search space is small (11×11 = 121 combinations) so brute-force also works, but GA demonstrates the AI technique required by the rubric.

---

### Linear Regression

**What it is:** Finds the best-fit linear relationship between features X and target y by minimising Mean Squared Error using the closed-form solution `w = (X^T X)^{-1} X^T y`.

**Features used:** Hour, day, weather, temperature — these linearly correlate with demand.

**Limitations:** Cannot capture non-linear patterns (rush-hour peaks are non-linear in weather × time interactions).

---

### Random Forest

**What it is:** An ensemble of decision trees, each trained on a random bootstrap sample with a random feature subset. Predictions are averaged (regression) or majority-voted (classification).

**Why better than a single tree:** Reduces variance by averaging across many diverse trees. Provides feature importances.

**Feature importances:** How much each feature reduces impurity across all trees — helps identify which factors (e.g., `hour`, `temp`) drive demand most.

---

### Decision Tree (Anomaly Detection)

**What it is:** Splits data recursively on the feature that most reduces entropy (information gain) or Gini impurity.

**Why easy to explain at viva:** You can trace any prediction from root to leaf, reading the conditions at each split.

**Max depth=6:** Limits overfitting; deeper trees memorise training data.

---

### Confusion Matrix

A table showing predicted vs. actual class counts:

```
               Predicted Normal  Predicted Battery  Predicted Route  Predicted Sensor
Actual Normal         TN              FP-B              FP-R             FP-S
Actual Battery        FN-B            TP-B              ...              ...
Actual Route          FN-R            ...               TP-R             ...
Actual Sensor         FN-S            ...               ...              TP-S
```

Diagonal = correct predictions (True Positives). Off-diagonal = errors (false alarms or missed detections).

---

### Manhattan Distance

`|r1 - r2| + |c1 - c2|`

The minimum number of 4-directional grid moves between two cells. Used as:
1. The A* heuristic (admissible)
2. The CSP coverage radius checker (R2, R3, R4)
3. The nearest-drone assignment metric

---

*End of project.md — AeroNet Lite*
