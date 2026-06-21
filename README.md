# Smart-City-Traffic-and-Navigation-System
A smart traffic navigation system implemented implemented using essential concepts of Artificial Intelligence such as ANN, CSP, Knowledge base etc. Handles incidents, Emergency, Zones, maps, Restrictions, vehicle types and navigation etc.
# 🏙️ Smart City Traffic & Emergency Response AI System

**Course:** AL-2002 — Artificial Intelligence Lab | Final Project  
**Language:** Pure Python (no external ML libraries — all AI from scratch)

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [System Architecture](#system-architecture)
3. [Module Breakdown](#module-breakdown)
   - [Module 1 — Input & Preprocessing](#module-1--input--preprocessing)
   - [Module 2 — Request Router](#module-2--request-router)
   - [Module 3 — ANN Priority Module](#module-3--ann-priority-module)
   - [Module 4 — Logic / Knowledge Base Module](#module-4--logic--knowledge-base-module)
   - [Module 5 — CSP Scheduler](#module-5--csp-scheduler)
   - [Module 6 — Search & Navigation](#module-6--search--navigation)
   - [Module 7 — Final Response Layer](#module-7--final-response-layer)
4. [Pipeline Routing Map](#pipeline-routing-map)
5. [City Graph](#city-graph)
6. [Demo Scenarios](#demo-scenarios)
7. [How to Run](#how-to-run)
8. [Key AI Concepts Used](#key-ai-concepts-used)

---

## Project Overview

This system simulates an AI-powered smart city traffic control and emergency response platform. It accepts structured vehicle requests (ambulance, fire truck, police car, civilian), runs them through a chain of AI modules, and produces a complete decision — including priority classification, policy validation, traffic signal assignments, and an optimal route.

**Core design principle:** All AI algorithms (neural networks, CSP solver, graph search) are implemented from scratch in pure Python — no NumPy, no scikit-learn, no external ML libraries.

---

## System Architecture

```
Raw Request (dict)
        │
        ▼
┌─────────────────────┐
│  Module 1           │  Validate + Normalize fields
│  Input Preprocessor │  Estimate distance, build ANN feature vector
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Module 2           │  Decide which modules to activate
│  Request Router     │  Returns pipeline descriptor (needs_ann, needs_kb, etc.)
└────────┬────────────┘
         │
    ┌────┴──────────────────────────────┐
    │  Based on request_category:       │
    ▼                                   │
┌──────┐  ┌──────┐  ┌──────┐  ┌──────┐│
│ ANN  │→ │  KB  │→ │ CSP  │→ │Search││  (only activated modules run)
│Mod 3 │  │Mod 4 │  │Mod 5 │  │Mod 6 ││
└──────┘  └──────┘  └──────┘  └──────┘│
         │
         ▼
┌─────────────────────┐
│  Module 7           │  Aggregate all outputs
│  Final Response     │  Build human-readable decision
└─────────────────────┘
```

---

## Module Breakdown

---

### Module 1 — Input & Preprocessing

**File:** `input_preprocessing_router.py`  
**Class:** `InputPreprocessor`

Validates and normalizes every field of the raw request dictionary.

#### Required Fields

| Field | Type | Description |
|-------|------|-------------|
| `request_id` | str | Unique request identifier |
| `vehicle_id` | str | Vehicle identifier (e.g. AMB-01) |
| `vehicle_type` | str | One of the valid vehicle types below |
| `request_category` | str | One of the 5 pipeline categories |
| `current_location` | str | Starting city node |
| `destination` | str | Target city node |

#### Optional Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `incident_severity` | str | `'none'` | `none / low / medium / high` |
| `time_sensitivity` | bool | `False` | Is this time-critical? |
| `traffic_density` | str | `'low'` | `low / medium / high` |
| `priority_claim` | bool | `False` | Does vehicle claim priority? |
| `control_zone` | str | current_location | Signal zone being controlled |
| `requested_action` | str | `'SignalOverride'` | `SignalOverride / EmergencyRoute / LaneControl` |
| `description_note` | str | `''` | Free-text note |

#### Vehicle Types

| Emergency | Civilian |
|-----------|----------|
| ambulance | car |
| fire_truck | bus |
| police_car | motorcycle |
| rescue_unit | truck |
| hazmat_unit | van |
| | taxi |

#### ANN Feature Vector (auto-built)

After validation, the preprocessor builds a 6-element normalized feature vector for the ANN module:

```
[vehicle_type_encoded, severity_encoded, time_sensitivity, traffic_density, distance_normalized, priority_claim]
```

All values are in range `[0.0, 1.0]`.

---

### Module 2 — Request Router

**File:** `input_preprocessing_router.py`  
**Class:** `RequestRouter`

Maps the `request_category` to a specific pipeline of AI modules.

#### Pipeline Map

| Request Category | Modules Activated | Algorithm |
|-----------------|-------------------|-----------|
| `Route_Request` | Search only | BFS |
| `Policy_Check` | KB only | — |
| `Control_Allocation_Request` | KB → CSP | UCS |
| `Emergency_Response_Request` | ANN → KB → CSP → Search | A* |
| `Integrated_City_Service_Request` | ANN → KB → CSP → Search | A* |

---

### Module 3 — ANN Priority Module

**File:** `ann_priority_module.py`  
**Class:** `ANNPriorityModule`

Implements **two neural networks from scratch** to classify request priority.

#### Network 1 — Binary Classifier (Urgent / Not Urgent)

```
Architecture:  6 inputs → 8 hidden neurons (ReLU) → 1 output (Sigmoid)
Training:      Binary cross-entropy loss, gradient descent
Output:        0 = Not Urgent,  1 = Urgent
```

#### Network 2 — Multiclass MLP (Priority Level)

```
Architecture:  6 inputs → 10 hidden neurons (ReLU) → 4 outputs (Softmax)
Training:      Cross-entropy loss, gradient descent + backpropagation
Output:        0=Low,  1=Normal,  2=High,  3=Critical
```

#### Input Features (same for both networks)

| Index | Feature | Encoding |
|-------|---------|----------|
| 0 | vehicle_type | civilian=0.0, emergency=1.0 |
| 1 | severity | none=0.0, low=0.33, medium=0.67, high=1.0 |
| 2 | time_sensitivity | False=0.0, True=1.0 |
| 3 | traffic_density | low=0.0, medium=0.5, high=1.0 |
| 4 | distance | raw_km / 20.0 (capped at 1.0) |
| 5 | priority_claim | False=0.0, True=1.0 |

#### Activation Functions

| Function | Used In | Formula |
|----------|---------|---------|
| ReLU | Hidden layers | `max(0, x)` |
| Sigmoid | Binary output | `1 / (1 + e^-x)` |
| Softmax | Multiclass output | `e^xi / Σe^xj` |

---

### Module 4 — Logic / Knowledge Base Module

**File:** `logic_kb_module.py`  
**Class:** `KnowledgeBaseModule`

Implements a **rule-based forward-chaining inference engine** to validate requests against traffic policy.

#### Three-Layer Architecture

```
KnowledgeBase   →  Static world facts (vehicle types, locations, signal zones)
FactStore       →  Dynamic working memory (derived facts during reasoning)
InferenceEngine →  Applies rules in a forward-chaining loop until stable
```

#### Predicates

```
Vehicle(v)                    EmergencyVehicle(v)         CivilianVehicle(v)
Location(l)                   SignalZone(z)               Hospital(h)
Request(req)                  RequestType(req, category)
CurrentLocation(v, loc)       Destination(v, dest)
IncidentSeverity(v, level)    TimeSensitive(v)
Priority(v, level)            Authorized(v, action)
AllowedAction(v, action)      EmergencyCorridor(v)
Approved(v, req)              Rejected(v, req)
```

#### Inference Rules (R01–R19)

| Rule | Condition | Conclusion |
|------|-----------|------------|
| R01 | EmergencyVehicle(v) ∧ IncidentSeverity(v, High) | → Priority(v, Critical) |
| R02 | EmergencyVehicle(v) ∧ TimeSensitive(v) | → Priority(v, High) |
| R03 | CivilianVehicle(v) | → Priority(v, Normal) |
| R04 | EmergencyVehicle(v) ∧ SignalZone(z) | → Authorized(v, SignalOverride) |
| R05 | CivilianVehicle(v) ∧ SignalZone(z) | → ¬Authorized(v, SignalOverride) |
| R06 | EmergencyVehicle(v) ∧ Destination(v, Hospital) | → EmergencyCorridor(v) |
| R07 | EmergencyCorridor(v) | → Authorized(v, EmergencyRoute) |
| R08 | Authorized(v, action) | → AllowedAction(v, action) |
| R09 | ¬AllowedAction(v, action) | → Rejected(v, req) |
| R10 | Priority(v, Critical) ∧ ¬Authorized(v, action) | → ¬AllowedAction(v, action) |
| R11 | Priority(v, Critical) ∧ Authorized(v, EmergencyRoute) | → AllowedAction(v, SignalOverride) |
| R12 | AllowedAction(v, action) | → Approved(v, req) |
| R13 | RequestType = Route_Request | → Approved(v, req) |
| R14 | Policy_Check ∧ Authorized(v, action) | → Approved(v, req) |
| R15 | Policy_Check ∧ ¬Authorized(v, action) | → Rejected(v, req) |
| R16 | Control_Allocation ∧ AllowedAction(v, action) | → Approved(v, req) |
| R17 | Control_Allocation ∧ ¬AllowedAction(v, action) | → Rejected(v, req) |
| R18 | Emergency_Response ∧ Priority(v, any) ∧ Authorized(v, EmergencyRoute) | → Approved(v, req) |
| R19 | Integrated ∧ Critical ∧ Authorized(EmergencyRoute) ∧ AllowedAction(action) | → Approved(v, req) |

#### Forward Chaining Loop

```
Repeat:
  Run all rules R01–R19
  Count new facts added
Until: no new facts added (stable) OR 20 iterations reached (safety cap)
```

---

### Module 5 — CSP Scheduler

**File:** `csp_scheduler_module.py`  
**Class:** `CSPSchedulerModule`

Implements a **Constraint Satisfaction Problem** solver to assign signal phases to all 5 city intersections.

#### CSP Variables (Signal Intersections)

| ID | Location |
|----|----------|
| S1 | Central_Junction |
| S2 | North_Station |
| S3 | East_Market |
| S4 | River_Bridge |
| S5 | City_Hospital |

#### Signal Phases (Domain Values)

| Phase | Meaning |
|-------|---------|
| PhaseA | North-South Green (main corridor flow) |
| PhaseB | East-West Green (cross traffic) |
| PhaseC | All-Red / Hold (emergency stop) |

#### Constraint Types

| Type | Condition | Rule |
|------|-----------|------|
| Conflict | S1↔S2, S1↔S3 | Adjacent intersections cannot BOTH be PhaseA |
| Coordination | S2↔S4 | North_Station and River_Bridge must have the SAME phase |
| Precedence | S1→S3→S5 | Emergency corridor: S1 goes green before S3, S3 before S5 |
| Emergency Priority | S4→S5 | When S4 is PhaseA, S5 must be PhaseC (hospital holds) |

#### Domain Reduction by Mode

| Mode | S1 | S3 | S5 |
|------|----|----|----|
| Normal | PhaseA/B/C | PhaseA/B/C | PhaseA/B/C |
| Emergency High | PhaseA/B | PhaseA/B | PhaseC (forced) |
| Emergency Critical | PhaseA (forced) | PhaseA (forced) | PhaseC (forced) |

#### Solver: Backtracking + 3 Heuristics

| Technique | Description |
|-----------|-------------|
| **MRV** (Minimum Remaining Values) | Pick the variable with the fewest legal values first |
| **LCV** (Least Constraining Value) | Try the value that eliminates fewest options for neighbours first |
| **Forward Checking (FC)** | After each assignment, prune inconsistent values from unassigned neighbours |

---

### Module 6 — Search & Navigation

**File:** `search_navigation_module.py`  
**Class:** `SearchNavigationModule`

Implements **three graph search algorithms from scratch** over the 13-node city road network.

#### City Graph Nodes (13 total)

```
Central_Junction    North_Station       East_Market
River_Bridge        City_Hospital       South_Residential
West_Terminal       Industrial_Zone     Airport_Road
Stadium             Police_HQ           Traffic_Control_Center
Fire_Station
```

#### Algorithm Comparison

| Algorithm | Graph | Optimizes | Used For |
|-----------|-------|-----------|----------|
| **BFS** | Unweighted | Minimum hops | Route_Request (civilian) |
| **UCS** | Weighted | Minimum cost | Control_Allocation_Request |
| **A\*** | Weighted + Heuristic | Minimum cost (guided) | Emergency routes |

#### A* Heuristic

Pre-computed estimated distances from each node to `City_Hospital`. This heuristic is **admissible** (never overestimates), so A* is guaranteed to find the optimal path.

#### Algorithm Selection Logic

```
if Emergency_Response or Integrated  → A*  (weighted graph)
elif Route_Request                   → BFS (unweighted graph)
elif Control_Allocation              → UCS (weighted graph)
else                                 → UCS (fallback)
```

---

### Module 7 — Final Response Layer

**File:** `smart_city_traffic_system.py`  
**Class:** `FinalResponseLayer`

Collects outputs from all activated modules and builds one clean, structured response.

**Rules:**
- Only includes sections for modules that actually ran
- Determines overall status: `Approved / Rejected / Partial / Error`
- Builds a plain-English decision summary paragraph
- Used by `SmartCityTrafficSystem` (the top-level orchestrator)

---

## Pipeline Routing Map

```
Route_Request
  └─► Search (BFS, unweighted graph)

Policy_Check
  └─► KB (forward chaining → Approved/Rejected)

Control_Allocation_Request
  └─► KB → CSP (signal phases, UCS route)

Emergency_Response_Request
  └─► ANN → KB → CSP → Search (A*)

Integrated_City_Service_Request
  └─► ANN → KB → CSP → Search (A*) → Final Response
```

---

## City Graph

### Weighted Graph (edge costs)

```
Traffic_Control_Center ─2─ Police_HQ ─2─ River_Bridge ─4─ North_Station
        │                                                       │
        2                                                       3
        │                                                       │
   Airport_Road ─2─ Stadium ─3─ East_Market ─3─ Central_Junction
        │               │               │               │
        5               4               3               4
        │               │               │               │
  South_Residential ────┴───────────────┘         West_Terminal
        │                                               │
        3                                          2         4
        │                                          │         │
   North_Station                              Fire_Station  Industrial_Zone

East_Market ─3─ City_Hospital
```

---

## Demo Scenarios

| # | Label | Category | Vehicle | Key Modules |
|---|-------|----------|---------|-------------|
| DEMO-001 | Ambulance → City_Hospital (Critical) | Integrated | AMB-01 | ANN+KB+CSP+Search |
| DEMO-002 | Civilian car route | Route_Request | CAR-55 | Search (BFS) |
| DEMO-003 | Civilian signal override (Rejected) | Policy_Check | CAR-99 | KB only |
| DEMO-004 | Fire truck emergency | Emergency_Response | FIRE-03 | ANN+KB+CSP+A* |
| DEMO-005 | Police control allocation | Control_Allocation | POL-07 | KB+CSP+UCS |

---

## How to Run

### Prerequisites

```bash
Python 3.7+
No external libraries required — all pure Python
```

### Run the Full System (Interactive Menu)

```bash
python smart_city_traffic_system.py
```

Menu options:
```
[1]  Demo 1 — Ambulance Emergency (Integrated)
[2]  Demo 2 — Civilian Route Request
[3]  Demo 3 — Civilian Policy Check
[4]  Demo 4 — Fire Truck Emergency Response
[5]  Demo 5 — Police Control Allocation
[6]  Run ALL demo scenarios
[7]  Enter a custom request manually
[0]  Exit
```

### Run Individual Modules

```bash
python ann_priority_module.py        # ANN demo
python logic_kb_module.py            # KB reasoning demo
python csp_scheduler_module.py       # CSP signal allocation demo
python search_navigation_module.py   # Search algorithms demo
python input_preprocessing_router.py # Input validation + routing demo
```

---

## Key AI Concepts Used

| Concept | Where Used | Module |
|---------|-----------|--------|
| Multilayer Perceptron (MLP) | Priority classification | ANN (Module 3) |
| Backpropagation | ANN training | ANN (Module 3) |
| Forward Chaining | Policy inference | KB (Module 4) |
| Predicate Logic | Rule representation | KB (Module 4) |
| Constraint Satisfaction Problem (CSP) | Signal phase assignment | CSP (Module 5) |
| Backtracking Search | CSP solver | CSP (Module 5) |
| MRV Heuristic | Variable ordering in CSP | CSP (Module 5) |
| LCV Heuristic | Value ordering in CSP | CSP (Module 5) |
| Forward Checking | Constraint propagation in CSP | CSP (Module 5) |
| BFS | Shortest path (hops) | Search (Module 6) |
| UCS | Optimal path (weighted) | Search (Module 6) |
| A* Search | Optimal path (heuristic-guided) | Search (Module 6) |
| Min-Heap Priority Queue | UCS & A* frontier | Search (Module 6) |

---

*AL-2002 — Artificial Intelligence Lab — Final Project*
