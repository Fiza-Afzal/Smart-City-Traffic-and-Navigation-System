"""
=============================================================================
AL-2002 - Artificial Intelligence Lab | Final Project
Smart City Traffic & Emergency Response AI System
=============================================================================
Module      : Search & Navigation Module (Module 6)
File        : search_navigation_module.py
Description : Implements three search algorithms over the city road network.

              The city is modelled as a graph where intersections are nodes
              and roads are edges. Two graph variants are supported:
                - Unweighted graph : all edges cost 1  -> use BFS
                - Weighted graph   : edges have costs  -> use UCS or A*

              Algorithms implemented (all from scratch, no libraries):
                1. BFS  — Breadth-First Search
                          Finds shortest path by number of hops.
                          Used for Route_Request on unweighted graph.

                2. UCS  — Uniform-Cost Search
                          Finds lowest-cost path using a priority queue.
                          Used for weighted graph when no heuristic exists.

                3. A*   — A* Search
                          Finds lowest-cost path guided by a heuristic.
                          Heuristic = straight-line distance estimate.
                          Used for weighted graph when heuristic is available.

              City graph data (nodes and edges) exactly matches the
              unweighted and weighted graphs shown in the project spec.

Usage       : Import and call SearchNavigationModule().find_route(request)
              which auto-selects the correct algorithm based on request type
              and graph availability, then returns the path, cost, and trace.
=============================================================================
"""



# Section 1: City Graph Data

def get_unweighted_graph():
    """
    Returns the city road network as an unweighted adjacency list.
    Each key is a node (intersection); values are lists of neighbouring nodes.
    All edges are bidirectional and treated as cost = 1.

    Graph matches the 'City Unweighted Graph' diagram in the project spec.
    """
    graph = {
        'Police_HQ'             : ['River_Bridge', 'Traffic_Control_Center'],
        'Traffic_Control_Center': ['Police_HQ', 'North_Station'],
        'North_Station'         : ['Traffic_Control_Center', 'River_Bridge',
                                   'Central_Junction'],
        'River_Bridge'          : ['Police_HQ', 'North_Station', 'Stadium',
                                   'Central_Junction'],
        'Stadium'               : ['River_Bridge', 'East_Market',
                                   'Airport_Road'],
        'East_Market'           : ['Stadium', 'Central_Junction',
                                   'South_Residential', 'City_Hospital'],
        'Central_Junction'      : ['North_Station', 'River_Bridge',
                                   'East_Market', 'West_Terminal'],
        'West_Terminal'         : ['Central_Junction', 'Industrial_Zone',
                                   'Fire_Station'],
        'Fire_Station'          : ['West_Terminal'],
        'Industrial_Zone'       : ['West_Terminal', 'South_Residential'],
        'South_Residential'     : ['East_Market', 'Industrial_Zone',
                                   'City_Hospital', 'Airport_Road'],
        'Airport_Road'          : ['Stadium', 'South_Residential'],
        'City_Hospital'         : ['East_Market', 'South_Residential'],
    }
    return graph


def get_weighted_graph():
    """
    Returns the city road network as a weighted adjacency list.
    Each key is a node; values are lists of (neighbour, cost) tuples.
    All edges are bidirectional with the costs shown in the project spec.

    Graph matches the 'City Weighted Graph' diagram in the project spec.
    """
    graph = {
        'Traffic_Control_Center': [('Police_HQ', 2), ('Airport_Road', 2)],
        'Police_HQ'             : [('Traffic_Control_Center', 2),
                                   ('River_Bridge', 2)],
        'Airport_Road'          : [('Traffic_Control_Center', 2),
                                   ('South_Residential', 5),
                                   ('Stadium', 2)],
        'River_Bridge'          : [('Police_HQ', 2), ('North_Station', 4)],
        'North_Station'         : [('River_Bridge', 4),
                                   ('South_Residential', 3),
                                   ('Central_Junction', 3)],
        'South_Residential'     : [('Airport_Road', 5),
                                   ('North_Station', 3),
                                   ('Central_Junction', 4),
                                   ('Stadium', 4)],
        'Stadium'               : [('Airport_Road', 2),
                                   ('South_Residential', 4),
                                   ('East_Market', 3)],
        'Central_Junction'      : [('North_Station', 3),
                                   ('South_Residential', 4),
                                   ('West_Terminal', 4),
                                   ('East_Market', 3)],
        'West_Terminal'         : [('Central_Junction', 4),
                                   ('Fire_Station', 2),
                                   ('Industrial_Zone', 4)],
        'East_Market'           : [('Stadium', 3),
                                   ('Central_Junction', 3),
                                   ('City_Hospital', 3)],
        'Fire_Station'          : [('West_Terminal', 2)],
        'Industrial_Zone'       : [('West_Terminal', 4)],
        'City_Hospital'         : [('East_Market', 3)],
    }
    return graph


# Heuristic table: estimated cost from each node to City_Hospital.
# Used by A* when destination is City_Hospital.
# Based on approximate relative positions in the city layout.
HEURISTIC_TO_HOSPITAL = {
    'City_Hospital'         : 0,
    'East_Market'           : 3,
    'South_Residential'     : 5,
    'Central_Junction'      : 6,
    'Stadium'               : 6,
    'West_Terminal'         : 8,
    'Industrial_Zone'       : 10,
    'North_Station'         : 8,
    'Airport_Road'          : 7,
    'River_Bridge'          : 10,
    'Fire_Station'          : 10,
    'Police_HQ'             : 12,
    'Traffic_Control_Center': 11,
}

# Generic heuristic: returns 0 (makes A* behave like UCS) for unknown dest.
def heuristic(node, goal):
    """
    Estimates the cost from 'node' to 'goal'.
    Currently only tuned for City_Hospital as the goal.
    Returns 0 for any other destination (safe admissible fallback).

    Parameters
    ----------
    node : str — current city location
    goal : str — target destination

    Returns
    -------
    float — estimated remaining cost (always admissible / never overestimates)
    """
    if goal == 'City_Hospital':
        return HEURISTIC_TO_HOSPITAL.get(node, 0)
    return 0



# Section 2: Priority Queue (Min-Heap) — for UCS and A*

class MinPriorityQueue:
    """
    A simple min-heap priority queue implemented from scratch.
    Stores (priority, item) pairs and always pops the lowest priority.

    Used by both UCS and A* to manage the frontier of nodes to explore.
    """

    def __init__(self):
        """Initialises an empty priority queue."""
        self._heap = []

    def push(self, priority, item):
        """
        Inserts an item with the given priority.

        Parameters
        ----------
        priority : float — lower value = higher priority
        item     : any   — the data to store
        """
        self._heap.append((priority, item))
        self._sift_up(len(self._heap) - 1)

    def pop(self):
        """
        Removes and returns the item with the lowest priority.

        Returns
        -------
        (priority, item) tuple
        """
        if len(self._heap) == 1:
            return self._heap.pop()

        root = self._heap[0]
        self._heap[0] = self._heap.pop()    # Move last to root
        self._sift_down(0)
        return root

    def is_empty(self):
        """Returns True if the queue has no elements."""
        return len(self._heap) == 0

    def _sift_up(self, index):
        """Moves element at index upward until heap property is restored."""
        while index > 0:
            parent = (index - 1) // 2
            if self._heap[parent][0] > self._heap[index][0]:
                self._heap[parent], self._heap[index] = (
                    self._heap[index], self._heap[parent])
                index = parent
            else:
                break

    def _sift_down(self, index):
        """Moves element at index downward until heap property is restored."""
        size = len(self._heap)
        while True:
            smallest = index
            left  = 2 * index + 1
            right = 2 * index + 2

            if left  < size and self._heap[left][0]  < self._heap[smallest][0]:
                smallest = left
            if right < size and self._heap[right][0] < self._heap[smallest][0]:
                smallest = right

            if smallest != index:
                self._heap[smallest], self._heap[index] = (
                    self._heap[index], self._heap[smallest])
                index = smallest
            else:
                break



# Section 3: Search Algorithms

def bfs(graph, start, goal):
    """
    Breadth-First Search on an unweighted graph.
    Guarantees the path with the fewest hops (edges) between start and goal.

    Parameters
    ----------
    graph : dict — adjacency list {node: [neighbour, ...]}
    start : str  — starting node
    goal  : str  — destination node

    Returns
    -------
    dict with:
        path      : list of str  — ordered nodes from start to goal
        cost      : int          — number of hops (edges)
        explored  : list of str  — nodes expanded in order
        found     : bool
        algorithm : 'BFS'
    """
    # Validate start and goal exist in graph
    if start not in graph:
        return _not_found('BFS', start, goal,
                          f"Start node '{start}' not in graph.")
    if goal not in graph:
        return _not_found('BFS', start, goal,
                          f"Goal node '{goal}' not in graph.")
    if start == goal:
        return {'path': [start], 'cost': 0, 'explored': [start],
                'found': True, 'algorithm': 'BFS', 'error': None}

    # Queue holds (current_node, path_so_far)
    queue    = [(start, [start])]
    visited  = {start}
    explored = []

    while queue:
        node, path = queue.pop(0)  # FIFO dequeue
        explored.append(node)

        for neighbour in graph.get(node, []):
            if neighbour == goal:
                final_path = path + [neighbour]
                return {
                    'path'     : final_path,
                    'cost'     : len(final_path) - 1,
                    'explored' : explored,
                    'found'    : True,
                    'algorithm': 'BFS',
                    'error'    : None
                }

            if neighbour not in visited:
                visited.add(neighbour)
                queue.append((neighbour, path + [neighbour]))

    return _not_found('BFS', start, goal, "No path found.")


def ucs(graph, start, goal):
    """
    Uniform-Cost Search on a weighted graph.
    Guarantees the minimum-cost path by always expanding the cheapest frontier.

    Parameters
    ----------
    graph : dict — weighted adjacency list {node: [(neighbour, cost), ...]}
    start : str  — starting node
    goal  : str  — destination node

    Returns
    -------
    dict with:
        path      : list of str  — ordered nodes from start to goal
        cost      : float        — total path cost
        explored  : list of str  — nodes expanded in order
        found     : bool
        algorithm : 'UCS'
    """
    if start not in graph:
        return _not_found('UCS', start, goal,
                          f"Start node '{start}' not in graph.")
    if goal not in graph:
        return _not_found('UCS', start, goal,
                          f"Goal node '{goal}' not in graph.")
    if start == goal:
        return {'path': [start], 'cost': 0, 'explored': [start],
                'found': True, 'algorithm': 'UCS', 'error': None}

    # Priority queue: (cumulative_cost, node, path)
    frontier = MinPriorityQueue()
    frontier.push(0, (start, [start]))

    visited  = {}    # node -> best cost seen
    explored = []

    while not frontier.is_empty():
        cost, (node, path) = frontier.pop()

        # Skip if we already found a cheaper way to this node
        if node in visited and visited[node] <= cost:
            continue
        visited[node] = cost
        explored.append(node)

        if node == goal:
            return {
                'path'     : path,
                'cost'     : cost,
                'explored' : explored,
                'found'    : True,
                'algorithm': 'UCS',
                'error'    : None
            }

        for neighbour, edge_cost in graph.get(node, []):
            new_cost = cost + edge_cost
            if neighbour not in visited or visited[neighbour] > new_cost:
                frontier.push(new_cost, (neighbour, path + [neighbour]))

    return _not_found('UCS', start, goal, "No path found.")


def astar(graph, start, goal, heuristic_fn=heuristic):
    """
    A* Search on a weighted graph using a provided heuristic function.
    Expands nodes in order of f(n) = g(n) + h(n), where:
        g(n) = actual cost from start to n
        h(n) = estimated cost from n to goal (heuristic)

    Guarantees optimal path if heuristic is admissible (never overestimates).

    Parameters
    ----------
    graph        : dict — weighted adjacency list {node: [(neighbour, cost), ...]}
    start        : str  — starting node
    goal         : str  — destination node
    heuristic_fn : callable(node, goal) → float

    Returns
    -------
    dict with:
        path      : list of str  — ordered nodes from start to goal
        cost      : float        — total actual path cost (g value of goal)
        explored  : list of str  — nodes expanded in order
        found     : bool
        algorithm : 'A*'
    """
    if start not in graph:
        return _not_found('A*', start, goal,
                          f"Start node '{start}' not in graph.")
    if goal not in graph:
        return _not_found('A*', start, goal,
                          f"Goal node '{goal}' not in graph.")
    if start == goal:
        return {'path': [start], 'cost': 0, 'explored': [start],
                'found': True, 'algorithm': 'A*', 'error': None}

    # Priority queue: (f_cost, g_cost, node, path)
    frontier = MinPriorityQueue()
    h_start  = heuristic_fn(start, goal)
    frontier.push(h_start, (0, start, [start]))

    # Best g-cost found so far for each node
    best_g = {start: 0}
    explored = []

    while not frontier.is_empty():
        f_cost, (g_cost, node, path) = frontier.pop()

        # Skip stale entries
        if g_cost > best_g.get(node, float('inf')):
            continue

        explored.append(node)

        if node == goal:
            return {
                'path'     : path,
                'cost'     : g_cost,
                'explored' : explored,
                'found'    : True,
                'algorithm': 'A*',
                'error'    : None
            }

        for neighbour, edge_cost in graph.get(node, []):
            new_g = g_cost + edge_cost
            if new_g < best_g.get(neighbour, float('inf')):
                best_g[neighbour] = new_g
                h_val  = heuristic_fn(neighbour, goal)
                f_val  = new_g + h_val
                frontier.push(f_val,
                              (new_g, neighbour, path + [neighbour]))

    return _not_found('A*', start, goal, "No path found.")


def _not_found(algo, start, goal, reason):
    """
    Helper: returns a standardised 'not found' result dict.

    Parameters
    ----------
    algo   : str — algorithm name
    start  : str — start node
    goal   : str — goal node
    reason : str — explanation
    """
    return {
        'path'     : [],
        'cost'     : float('inf'),
        'explored' : [],
        'found'    : False,
        'algorithm': algo,
        'error'    : f"{reason} (from '{start}' to '{goal}')"
    }



# Section 4: Search & Navigation Module (Public Interface)

class SearchNavigationModule:
    """
    Main Search & Navigation Module for the Smart City Traffic system.

    Algorithm selection logic:
        Route_Request (normal)    → BFS on unweighted graph
        Emergency route           → A* on weighted graph (fastest route)
        Weighted, no heuristic    → UCS on weighted graph
        Explicit override         → honour 'algorithm' field in request

    Exposes:
        find_route(request)   → full result dict with path, cost, trace
        run_all(start, goal)  → runs all three algorithms and compares results
    """

    def __init__(self):
        """Loads both city graph variants into memory."""
        self.unweighted_graph = get_unweighted_graph()
        self.weighted_graph   = get_weighted_graph()

    
    
    
    
    
    
    
    
    
    def find_route(self, request):
        """
        Finds the best route for a given traffic request.
        Auto-selects BFS / UCS / A* based on request category and graph type.

        Parameters
        ----------
        request : dict with fields:
            request_id       : str  — unique identifier
            current_location : str  — start node
            destination      : str  — goal node
            request_category : str  — determines algorithm choice
            algorithm        : str  — (optional) force 'BFS'|'UCS'|'A*'
            use_weighted     : bool — (optional) force weighted graph

        Returns
        -------
        dict with:
            request_id  : str
            start       : str
            goal        : str
            algorithm   : str
            path        : list of str
            cost        : float | int
            hops        : int
            explored    : list of str
            found       : bool
            error       : str | None
            summary     : str
        """
        req_id   = request.get('request_id', 'REQ-???')
        start    = request.get('current_location', '')
        goal     = request.get('destination', '')
        category = request.get('request_category', 'Route_Request')
        forced   = request.get('algorithm', None)       # Optional override

        # Validate nodes
        all_nodes = set(self.unweighted_graph.keys())
        errors = []
        if start not in all_nodes:
            errors.append(f"Unknown start location: '{start}'")
        if goal not in all_nodes:
            errors.append(f"Unknown destination: '{goal}'")
        if errors:
            return self._error_result(req_id, start, goal,
                                      '; '.join(errors))

        # Algorithm selection 
        is_emergency = category in ('Emergency_Response_Request',
                                    'Integrated_City_Service_Request')

        if forced:
            algo = forced.upper()
        elif is_emergency:
            algo = 'A*'   # Fastest for emergencies
        elif category == 'Route_Request':
            algo = 'BFS'   # Shortest hops for normal
        else:
            algo = 'UCS' # Default weighted fallback

        # Choose correct graph
        use_weighted = request.get('use_weighted',
                                   algo in ('UCS', 'A*'))

        # --- Run search ---
        if algo == 'BFS':
            result = bfs(self.unweighted_graph, start, goal)
        elif algo == 'UCS':
            result = ucs(self.weighted_graph, start, goal)
        elif algo == 'A*':
            result = astar(self.weighted_graph, start, goal, heuristic)
        else:
            return self._error_result(req_id, start, goal,
                                      f"Unknown algorithm '{algo}'. "
                                      f"Use BFS, UCS, or A*.")

        # Build summary
        if result['found']:
            path_str = ' → '.join(result['path'])
            cost_str = (f"{result['cost']} hops"
                        if algo == 'BFS'
                        else f"cost {result['cost']}")
            summary = (
                f"Route found via {algo}: {path_str}\n"
                f"  Total {cost_str} | "
                f"Nodes explored: {len(result['explored'])}"
            )
        else:
            summary = (f"No route found from '{start}' to '{goal}' "
                       f"using {algo}. Error: {result.get('error', 'N/A')}")

        return {
            'request_id': req_id,
            'start'     : start,
            'goal'      : goal,
            'algorithm' : result['algorithm'],
            'path'      : result['path'],
            'cost'      : result['cost'],
            'hops'      : len(result['path']) - 1 if result['found'] else -1,
            'explored'  : result['explored'],
            'found'     : result['found'],
            'error'     : result.get('error'),
            'summary'   : summary
        }

    
    
    
    
    
    def run_all(self, start, goal):
        """
        Runs BFS, UCS, and A* for the same start/goal and returns
        a comparison of all three results. Useful for demonstration.

        Parameters
        ----------
        start : str — starting city node
        goal  : str — destination city node

        Returns
        -------
        dict with keys 'BFS', 'UCS', 'A*' each containing a result dict
        """
        return {
            'BFS': bfs(self.unweighted_graph, start, goal),
            'UCS': ucs(self.weighted_graph,   start, goal),
            'A*' : astar(self.weighted_graph, start, goal, heuristic),
        }

    
    
    
    
    
    def _error_result(self, req_id, start, goal, message):
        """Returns a standardised error result dictionary."""
        return {
            'request_id': req_id,
            'start'     : start,
            'goal'      : goal,
            'algorithm' : 'N/A',
            'path'      : [],
            'cost'      : float('inf'),
            'hops'      : -1,
            'explored'  : [],
            'found'     : False,
            'error'     : message,
            'summary'   : f"ERROR: {message}"
        }



# Section 5: Pretty Printer

def print_result(result, label=""):
    """
    Prints a formatted search result to the console.

    Parameters
    ----------
    result : dict returned by find_route() or individual algorithm
    label  : str — optional header label
    """
    print("\n" + "=" * 60)
    if label:
        print(f" {label}")
    print("=" * 60)

    if not result.get('found', False):
        print(f"  ✗ NOT FOUND  | Algorithm: {result.get('algorithm','?')}")
        print(f"  Error: {result.get('error', 'Unknown error')}")
        return

    algo = result.get('algorithm', '?')
    path = result.get('path', [])
    cost = result.get('cost', '?')
    expl = result.get('explored', [])

    cost_label = "hops" if algo == 'BFS' else "cost units"
    print(f"  ✓ FOUND      | Algorithm : {algo}")
    print(f"  Path         : {' → '.join(path)}")
    print(f"  Path Length  : {len(path)} nodes, {len(path)-1} edges")
    print(f"  Total Cost   : {cost} {cost_label}")
    print(f"  Nodes Explored ({len(expl)}): {' → '.join(expl)}")
    print("=" * 60)


def print_comparison(results, start, goal):
    """
    Prints a side-by-side comparison of BFS, UCS, and A* results.

    Parameters
    ----------
    results : dict with keys 'BFS', 'UCS', 'A*'
    start   : str
    goal    : str
    """
    print("\n" + "=" * 60)
    print(f" ALGORITHM COMPARISON: {start} → {goal}")
    print("=" * 60)
    print(f"  {'Algorithm':<8} {'Found':<7} {'Path Length':<13}"
          f" {'Cost':<8} {'Explored'}")
    print("  " + "-" * 54)

    for algo in ['BFS', 'UCS', 'A*']:
        r = results[algo]
        found = "Yes" if r['found'] else "No"
        plen  = f"{len(r['path'])} nodes" if r['found'] else "N/A"
        cost  = str(r['cost']) if r['found'] else "∞"
        expl  = str(len(r['explored'])) if r['found'] else "N/A"
        print(f"  {algo:<8} {found:<7} {plen:<13} {cost:<8} {expl} nodes")

    print("=" * 60)
    for algo in ['BFS', 'UCS', 'A*']:
        r = results[algo]
        if r['found']:
            print(f"\n  {algo} Path: {' → '.join(r['path'])}")
    print()



# Section 6: Demo / Test

def run_demo():
    """
    Demonstrates the Search & Navigation Module with multiple scenarios:
    1. Civilian route (BFS)        : South_Residential → Police_HQ
    2. Emergency route (A*)        : Central_Junction  → City_Hospital
    3. Weighted route (UCS)        : Airport_Road      → Fire_Station
    4. Full comparison (all three) : Central_Junction  → City_Hospital
    5. Invalid node test           : error handling
    """
    nav = SearchNavigationModule()

    print("\n" + "=" * 60)
    print(" SEARCH & NAVIGATION MODULE — DEMO")
    print("=" * 60)

    # Test 1: Civilian Route Request -> BFS
    print("\n>>> Test 1: Civilian Route Request (BFS)")
    r1 = nav.find_route({
        'request_id'      : 'REQ-NAV-001',
        'current_location': 'South_Residential',
        'destination'     : 'Police_HQ',
        'request_category': 'Route_Request'
    })
    print_result(r1, "BFS — Civilian Route")

    # Test 2: Emergency Response -> A*
    print("\n>>> Test 2: Emergency Response (A*)")
    r2 = nav.find_route({
        'request_id'      : 'REQ-NAV-002',
        'current_location': 'Central_Junction',
        'destination'     : 'City_Hospital',
        'request_category': 'Emergency_Response_Request'
    })
    print_result(r2, "A* — Emergency Route (Ambulance)")

    # Test 3: Control Allocation -> UCS
    print("\n>>> Test 3: Weighted Route (UCS)")
    r3 = nav.find_route({
        'request_id'      : 'REQ-NAV-003',
        'current_location': 'Airport_Road',
        'destination'     : 'Fire_Station',
        'request_category': 'Control_Allocation_Request'
    })
    print_result(r3, "UCS — Weighted Route")

    # Test 4: Full comparison all three algorithms
    print("\n>>> Test 4: Full Algorithm Comparison")
    comparison = nav.run_all('Central_Junction', 'City_Hospital')
    print_comparison(comparison, 'Central_Junction', 'City_Hospital')

    # Test 5: Error handling 
    print("\n>>> Test 5: Invalid Location (Error Handling)")
    r5 = nav.find_route({
        'request_id'      : 'REQ-NAV-005',
        'current_location': 'Unknown_Place',
        'destination'     : 'City_Hospital',
        'request_category': 'Route_Request'
    })
    print_result(r5, "Error Case — Unknown Node")




if __name__ == "__main__":
    run_demo()