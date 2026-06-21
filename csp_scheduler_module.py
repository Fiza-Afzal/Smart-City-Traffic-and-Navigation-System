"""
=============================================================================
AL-2002 - Artificial Intelligence Lab | Final Project
Smart City Traffic & Emergency Response AI System
=============================================================================
Module      : CSP Scheduler / Control Allocation Module (Module 5)
File        : csp_scheduler_module.py
Description : Implements a Constraint Satisfaction Problem (CSP) solver
              for traffic signal control and emergency corridor allocation.

              The city has 5 signal-controlled intersections (variables).
              Each intersection must be assigned a signal phase from its
              domain of allowed phases: PhaseA, PhaseB, PhaseC.

              Signal phases:
                PhaseA — North-South green  (main corridor flow)
                PhaseB — East-West green    (cross traffic)
                PhaseC — All-red / Hold     (emergency stop or cooldown)

              CSP Variables   : S1=Central_Junction, S2=North_Station,
                                S3=East_Market, S4=River_Bridge,
                                S5=City_Hospital
              CSP Domains     : Each variable -> {PhaseA, PhaseB, PhaseC}
                                (reduced per zone type and request)
              CSP Constraints :
                - Conflict constraint    : adjacent intersections cannot
                                          both be PhaseA simultaneously
                                          (would cause collision)
                - Coordination constraint: S2 and S4 should be coordinated
                                          (same phase) for corridor flow
                - Emergency constraint   : if emergency corridor active,
                                          S5 (City_Hospital zone) must
                                          be PhaseC (hold all other traffic)
                - Precedence constraint  : S1 -> S3 -> S5 corridor — if emergency,
                                          each must not conflict with next

              Solver          : Backtracking search with:
                - Forward Checking (FC): after each assignment, prune
                  domains of unassigned neighbours
                - MRV heuristic: always pick the variable with the
                  Minimum Remaining Values in its domain (most constrained)
                - LCV heuristic: order values by Least Constraining Value
                  (the value that eliminates fewest options for neighbours)

              The CSP graph exactly matches the diagram in the project spec:
                S1 (Central_Junction) — in conflict -> S2 (North_Station)
                S1 (Central_Junction) — in conflict -> S3 (East_Market)
                S2 (North_Station)    — coordination -> S4 (River_Bridge)
                S1 (Central_Junction) — precedence   -> S5 (City_Hospital)
                S4 (River_Bridge)     — emergency priority -> S5 (City_Hospital)

Usage       : Import and call CSPSchedulerModule().allocate(request)
              Returns the signal assignment plan, constraint trace, and
              whether the allocation succeeded.
=============================================================================
"""

import copy


# Section 1: Signal Phases and Intersection Definitions

# All possible signal phases
ALL_PHASES = ['PhaseA', 'PhaseB', 'PhaseC']

# Human-readable phase descriptions
PHASE_DESCRIPTIONS = {
    'PhaseA': 'North-South Green  (main corridor flow)',
    'PhaseB': 'East-West Green    (cross traffic)',
    'PhaseC': 'All-Red / Hold     (emergency stop)',
}

# The 5 CSP variables: signal intersection IDs → location names
INTERSECTIONS = {
    'S1': 'Central_Junction',
    'S2': 'North_Station',
    'S3': 'East_Market',
    'S4': 'River_Bridge',
    'S5': 'City_Hospital',
}

# Reverse lookup: location name → signal ID
LOCATION_TO_SIGNAL = {v: k for k, v in INTERSECTIONS.items()}

# CSP constraint graph (matches spec diagram):
# Conflict edges: adjacent intersections that CANNOT both be PhaseA
CONFLICT_EDGES = [
    ('S1', 'S2'),   # Central_Junction — in conflict -> North_Station
    ('S1', 'S3'),   # Central_Junction — in conflict -> East_Market
]

# Coordination edges: these pairs SHOULD be the same phase
COORDINATION_EDGES = [
    ('S2', 'S4'),   # North_Station — coordination -> River_Bridge
]

# Precedence corridor: S1→S3→S5 (emergency ambulance path)
PRECEDENCE_CORRIDOR = ['S1', 'S3', 'S5']

# Emergency priority edge: S4→S5 means S5 must hold when S4 is active
EMERGENCY_PRIORITY_EDGE = ('S4', 'S5')



# Section 2: CSP Problem Definition

class CSPProblem:
    """
    Defines the CSP instance for a given traffic control request.

    Stores:
        variables   : list of signal IDs ['S1'..'S5']
        domains     : dict {signal_id: [allowed phases]}
        constraints : list of constraint dicts
        emergency   : bool — whether emergency corridor mode is active
    """

    def __init__(self, emergency_corridor=False, priority_level='Normal'):
        """
        Builds the CSP problem with domains and constraints.

        Parameters
        ----------
        emergency_corridor : bool — if True, apply emergency constraints
        priority_level     : str  — 'Low'|'Normal'|'High'|'Critical'
        """
        self.variables = list(INTERSECTIONS.keys())       # S1..S5
        self.emergency = emergency_corridor
        self.priority  = priority_level

        # Build initial domains
        self.domains = self._build_domains()

        # Build constraints 
        self.constraints = self._build_constraints()

    
    
    
    
    def _build_domains(self):
        """
        Sets the initial domain for each variable.

        In emergency mode:
          - S5 (City_Hospital) is forced to PhaseC (hold all traffic)
          - S1, S3 on the precedence corridor must allow PhaseA (green)
        In normal mode:
          - All intersections may use any phase
        Critical priority:
          - S1 and S3 are restricted to PhaseA only (clear the corridor)

        Returns
        -------
        dict {signal_id: [phases]}
        """
        domains = {s: list(ALL_PHASES) for s in self.variables}

        if self.emergency:
            # Hospital zone must hold all other traffic
            domains['S5'] = ['PhaseC']

            if self.priority == 'Critical':
                # Force corridor green for maximum speed
                domains['S1'] = ['PhaseA']
                domains['S3'] = ['PhaseA']
            else:
                # High: prefer PhaseA but allow PhaseB as fallback
                domains['S1'] = ['PhaseA', 'PhaseB']
                domains['S3'] = ['PhaseA', 'PhaseB']

        return domains

    
    
    
    
    
    
    
    def _build_constraints(self):
        """
        Builds the list of active constraints for this CSP instance.

        Each constraint is a dict:
          type    : str  — 'conflict' | 'coordination' | 'precedence'
                           | 'emergency_priority'
          vars    : list — variables involved
          check   : callable(assignment, var, val) → bool
          message : str  — description for trace output

        Returns
        -------
        list of constraint dicts
        """
        constraints = []

        #Conflict constraints (adjacent must not both be PhaseA) 
        # In Critical emergency mode, the S1-S3 conflict is RELAXED because
        # the ambulance corridor overrides normal collision-avoidance rules
        # (all cross traffic is already stopped by the corridor clearance).
        for (s_a, s_b) in CONFLICT_EDGES:
            is_corridor_pair = ({s_a, s_b} == {'S1', 'S3'})
            skip_conflict = (self.emergency and
                             self.priority == 'Critical' and
                             is_corridor_pair)

            if skip_conflict:
                # Relaxed: no conflict constraint — corridor takes precedence
                continue

            # Capture variables in closure properly
            def make_conflict_check(va, vb):
                """Closure: returns checker for one conflict pair."""
                def check(assignment, var, val):
                    """
                    Returns True (constraint satisfied) if:
                    - the other variable is not yet assigned, OR
                    - at least one of the pair is NOT PhaseA
                    """
                    other = vb if var == va else va
                    if other not in assignment:
                        return True
                    return not (val == 'PhaseA' and
                                assignment[other] == 'PhaseA')
                return check

            constraints.append({
                'type'   : 'conflict',
                'vars'   : [s_a, s_b],
                'check'  : make_conflict_check(s_a, s_b),
                'message': (f"Conflict: {INTERSECTIONS[s_a]} and "
                            f"{INTERSECTIONS[s_b]} cannot both be PhaseA")
            })

        # Coordination constraints (S2 and S4 should match)
        for (s_a, s_b) in COORDINATION_EDGES:
            def make_coord_check(va, vb):
                """Closure: returns checker for one coordination pair."""
                def check(assignment, var, val):
                    """
                    Returns True if the other variable is unassigned OR
                    both variables have the same phase.
                    """
                    other = vb if var == va else va
                    if other not in assignment:
                        return True
                    return val == assignment[other]
                return check

            constraints.append({
                'type'   : 'coordination',
                'vars'   : [s_a, s_b],
                'check'  : make_coord_check(s_a, s_b),
                'message': (f"Coordination: {INTERSECTIONS[s_a]} and "
                            f"{INTERSECTIONS[s_b]} must have same phase")
            })

        # Precedence corridor constraint (emergency only) 
        # In Critical mode the entire S1→S3 corridor is forced PhaseA
        # simultaneously (ambulance clears all cross traffic first), so
        # the S1 -> S3 precedence constraint is RELAXED for Critical priority.
        # The S3 -> S5 precedence still applies (hospital zone must hold).
        if self.emergency:
            corridor = PRECEDENCE_CORRIDOR   # ['S1','S3','S5']
            for i in range(len(corridor) - 1):
                s_a, s_b = corridor[i], corridor[i + 1]

                # Skip S1 -> S3 precedence in Critical mode (corridor simultaneous)
                if self.priority == 'Critical' and {s_a, s_b} == {'S1', 'S3'}:
                    continue

                def make_prec_check(va, vb):
                    """Closure: returns checker for one precedence pair."""
                    def check(assignment, var, val):
                        """
                        Precedence: if va=PhaseA, vb must not be PhaseA
                        (the next zone clears before this one goes green).
                        Returns True if constraint is satisfied.
                        """
                        other = vb if var == va else va
                        if other not in assignment:
                            return True
                        if var == va and val == 'PhaseA':
                            return assignment[other] != 'PhaseA'
                        if var == vb and assignment.get(va) == 'PhaseA':
                            return val != 'PhaseA'
                        return True
                    return check

                constraints.append({
                    'type'   : 'precedence',
                    'vars'   : [s_a, s_b],
                    'check'  : make_prec_check(s_a, s_b),
                    'message': (f"Precedence: {INTERSECTIONS[s_a]} green "
                                f"before {INTERSECTIONS[s_b]}")
                })

            # Emergency priority: S4→S5 (S5 must hold when S4 active) 
            s4, s5 = EMERGENCY_PRIORITY_EDGE

            def emergency_priority_check(assignment, var, val):
                """
                When S4 is PhaseA (corridor active), S5 must be PhaseC.
                Returns True if constraint is satisfied.
                """
                if var == s4 and val == 'PhaseA':
                    return assignment.get(s5, 'PhaseC') == 'PhaseC'
                if var == s5:
                    return val == 'PhaseC'
                return True

            constraints.append({
                'type'   : 'emergency_priority',
                'vars'   : [s4, s5],
                'check'  : emergency_priority_check,
                'message': (f"Emergency priority: {INTERSECTIONS[s4]} active"
                            f" → {INTERSECTIONS[s5]} must hold (PhaseC)")
            })

        return constraints





# Section 3: CSP Solver — Backtracking with FC, MRV, LCV

class CSPSolver:
    """
    Backtracking CSP solver with three improvements:

    1. Forward Checking (FC) : After assigning a value, remove inconsistent
       values from the domains of unassigned neighbours. If any domain
       becomes empty, backtrack immediately.

    2. MRV Heuristic         : Always choose the unassigned variable with
       the fewest remaining legal values (most constrained first).

    3. LCV Heuristic         : For the chosen variable, try values in order
       of how few options they eliminate from neighbouring domains
       (least constraining value first).
    """

    def __init__(self, problem):
        """
        Parameters
        ----------
        problem : CSPProblem instance
        """
        self.problem = problem
        self.trace   = []           # Log of decisions and backtracking steps
        self.steps   = 0            # Count of assignments attempted

    
    
    
    
    
    def solve(self):
        """
        Runs backtracking search to find a complete, consistent assignment.

        Returns
        -------
        dict or None — complete assignment {signal_id: phase} if found,
                       None if no solution exists
        """
        self.trace = []
        self.steps = 0
        domains    = copy.deepcopy(self.problem.domains)
        return self._backtrack({}, domains)

    
    
    
    
    
    def _backtrack(self, assignment, domains):
        """
        Recursive backtracking search.

        Parameters
        ----------
        assignment : dict {signal_id: phase} — partial assignment so far
        domains    : dict {signal_id: [phases]} — current pruned domains

        Returns
        -------
        dict (complete assignment) or None (failure)
        """
        # Base case: all variables assigned → solution found
        if len(assignment) == len(self.problem.variables):
            self.trace.append("✓ Complete assignment found!")
            return assignment

        # MRV: pick the unassigned variable with smallest remaining domain
        var = self._select_unassigned_variable(assignment, domains)

        # LCV: order values to try least-constraining first
        values = self._order_domain_values(var, assignment, domains)

        self.trace.append(
            f"Assigning {var} ({INTERSECTIONS[var]}) | "
            f"Domain: {domains[var]} | Trying LCV order: {values}"
        )

        for value in values:
            self.steps += 1

            # Check all constraints for this assignment
            if self._is_consistent(var, value, assignment):
                assignment[var] = value
                self.trace.append(
                    f"  ✓ {var}={value} — consistent"
                )

                # Forward checking: prune domains of unassigned neighbours
                pruned, ok = self._forward_check(var, value,
                                                 assignment, domains)

                if ok:
                    result = self._backtrack(assignment, domains)
                    if result is not None:
                        return result

                # Restore pruned domains on failure
                self._restore_domains(domains, pruned)

                del assignment[var]
                self.trace.append(
                    f"  ✗ {var}={value} — backtracking"
                )

        return None     # No value worked

    
    
    
    
    
    
    def _select_unassigned_variable(self, assignment, domains):
        """
        MRV Heuristic: returns the unassigned variable with the fewest
        remaining legal values in its domain.

        Parameters
        ----------
        assignment : dict — current partial assignment
        domains    : dict — current pruned domains

        Returns
        -------
        str — signal ID of chosen variable
        """
        unassigned = [v for v in self.problem.variables
                      if v not in assignment]
        # Sort by domain size ascending; ties broken by variable name
        return min(unassigned, key=lambda v: (len(domains[v]), v))

    
    
    
    
    
    
    
    
    
   
    def _order_domain_values(self, var, assignment, domains):
        """
        LCV Heuristic: orders values for 'var' by how many options they
        eliminate from other unassigned variables' domains.
        Values that eliminate fewer options are tried first.

        Parameters
        ----------
        var        : str  — the variable being assigned
        assignment : dict — current partial assignment
        domains    : dict — current pruned domains

        Returns
        -------
        list of str — values in LCV order
        """
        def count_eliminated(value):
            """
            Counts how many (variable, value) pairs would be pruned
            if we assign var=value.
            """
            eliminated = 0
            for constraint in self.problem.constraints:
                if var not in constraint['vars']:
                    continue
                for other in constraint['vars']:
                    if other == var or other in assignment:
                        continue
                    for other_val in domains[other]:
                        test = dict(assignment)
                        test[var] = value
                        if not constraint['check'](test, other, other_val):
                            eliminated += 1
            return eliminated

        return sorted(domains[var], key=count_eliminated)

    
    
    
    
    
    
    
    def _is_consistent(self, var, value, assignment):
        """
        Checks all constraints involving 'var' with the proposed 'value'.

        Parameters
        ----------
        var        : str  — variable being tested
        value      : str  — proposed phase value
        assignment : dict — current partial assignment

        Returns
        -------
        bool — True if no constraint is violated
        """
        for constraint in self.problem.constraints:
            if var not in constraint['vars']:
                continue
            if not constraint['check'](assignment, var, value):
                self.trace.append(
                    f"    Constraint violated: {constraint['message']}"
                )
                return False
        return True

    
    
    
    
    
    
    
    def _forward_check(self, var, value, assignment, domains):
        """
        Forward Checking: after assigning var=value, prune any values
        from neighbours' domains that would violate a constraint.

        Parameters
        ----------
        var        : str  — just-assigned variable
        value      : str  — assigned value
        assignment : dict — current assignment (includes var=value)
        domains    : dict — current domains (modified in-place)

        Returns
        -------
        pruned : dict {other_var: [removed_values]} — for restoration
        ok     : bool — False if any domain became empty (dead end)
        """
        pruned = {}

        for constraint in self.problem.constraints:
            if var not in constraint['vars']:
                continue

            for other in constraint['vars']:
                if other == var or other in assignment:
                    continue

                to_remove = []
                for other_val in domains[other]:
                    # Test if other=other_val is still consistent
                    if not constraint['check'](assignment, other, other_val):
                        to_remove.append(other_val)

                if to_remove:
                    pruned.setdefault(other, []).extend(to_remove)
                    for val in to_remove:
                        domains[other].remove(val)
                    self.trace.append(
                        f"    FC: pruned {to_remove} from {other} domain"
                        f" → remaining: {domains[other]}"
                    )

                if not domains[other]:
                    self.trace.append(
                        f"    FC: domain of {other} is empty — backtrack"
                    )
                    return pruned, False    # Dead end

        return pruned, True

    
    
    
    
    
    
    def _restore_domains(self, domains, pruned):
        """
        Restores domains that were pruned during a failed forward check.

        Parameters
        ----------
        domains : dict — current domain dict (modified in-place)
        pruned  : dict {var: [values_to_restore]}
        """
        for var, values in pruned.items():
            domains[var].extend(values)




# Section 4: CSP Scheduler Module (Public Interface)

class CSPSchedulerModule:
    """
    Main CSP Scheduler / Control Allocation Module for the Smart City
    Traffic & Emergency Response AI System.

    Accepts a structured control request, builds the CSP problem,
    solves it using backtracking + FC + MRV + LCV, and returns a
    complete signal control plan.

    Public method:
        allocate(request) → result dict with signal plan and trace
    """

    def allocate(self, request):
        """
        Solves the signal-control CSP for the given request.

        Parameters
        ----------
        request : dict with fields:
            request_id         : str  — unique identifier
            emergency_corridor : bool — True if emergency corridor active
            priority_level     : str  — 'Low'|'Normal'|'High'|'Critical'
            control_zone       : str  — (optional) the focal intersection
            vehicle_id         : str  — (optional) vehicle being supported
            description_note   : str  — (optional) free text

        Returns
        -------
        dict with:
            request_id      : str
            success         : bool
            assignment      : dict {signal_id: phase} | None
            plan            : list of dicts — formatted signal plan rows
            constraint_trace: list of str  — step-by-step solver log
            steps           : int — number of assignments attempted
            summary         : str — human-readable decision summary
            error           : str | None
        """
        req_id    = request.get('request_id', 'REQ-???')
        emergency = request.get('emergency_corridor', False)
        priority  = request.get('priority_level', 'Normal')
        vehicle   = request.get('vehicle_id', 'N/A')

        # Build CSP
        problem = CSPProblem(
            emergency_corridor=emergency,
            priority_level=priority
        )

        # Solve 
        solver     = CSPSolver(problem)
        assignment = solver.solve()
        success    = assignment is not None

        # Build formatted plan
        plan = []
        if success:
            for sid in ['S1', 'S2', 'S3', 'S4', 'S5']:
                phase = assignment.get(sid, 'Unassigned')
                plan.append({
                    'signal_id'  : sid,
                    'location'   : INTERSECTIONS[sid],
                    'phase'      : phase,
                    'description': PHASE_DESCRIPTIONS.get(phase, ''),
                })

        #  Build summary
        if success:
            lines = [
                f"Signal control plan for request '{req_id}'"
                f" (Vehicle: {vehicle}):",
                f"  Emergency Mode   : {'ON' if emergency else 'OFF'}",
                f"  Priority Level   : {priority}",
                f"  Solver Steps     : {solver.steps}",
                "",
                f"  {'Signal':<6} {'Location':<22} {'Phase':<10} Description",
                "  " + "-" * 68,
            ]
            for row in plan:
                lines.append(
                    f"  {row['signal_id']:<6} {row['location']:<22}"
                    f" {row['phase']:<10} {row['description']}"
                )
            summary = '\n'.join(lines)
        else:
            summary = (
                f"CSP FAILED: No valid signal assignment found for "
                f"request '{req_id}'. Constraints may be over-constrained."
            )

        return {
            'request_id'      : req_id,
            'success'         : success,
            'assignment'      : assignment,
            'plan'            : plan,
            'constraint_trace': solver.trace,
            'steps'           : solver.steps,
            'summary'         : summary,
            'error'           : None if success else 'No solution found',
        }



# Section 5: Pretty Printer

def print_result(result, show_trace=True):
    """
    Prints a formatted CSP result to the console.

    Parameters
    ----------
    result     : dict returned by CSPSchedulerModule.allocate()
    show_trace : bool — if True, print the full solver trace
    """
    print("\n" + "=" * 70)
    print(" CSP SCHEDULER — SIGNAL CONTROL ALLOCATION RESULT")
    print("=" * 70)

    if not result['success']:
        print(f"  ✗ FAILED | {result['error']}")
        print(f"\n  Request: {result['request_id']}")
        return

    print(f"  ✓ SUCCESS | Request: {result['request_id']}"
          f" | Steps: {result['steps']}")
    print()
    print(f"  {'Signal':<6} {'Location':<22} {'Phase':<10} Description")
    print("  " + "-" * 66)
    for row in result['plan']:
        icon = "🚨" if row['phase'] == 'PhaseC' else (
               "🟢" if row['phase'] == 'PhaseA' else "🔵")
        print(f"  {row['signal_id']:<6} {row['location']:<22}"
              f" {row['phase']:<10} {row['description']}")

    if show_trace:
        print("\n  --- Constraint Solver Trace ---")
        for step in result['constraint_trace']:
            print(f"  {step}")

    print("=" * 70)





# Section 6: Demo / Test

def run_demo():
    """
    Demonstrates the CSP Scheduler with three scenarios:
    1. Normal traffic control    — all phases unconstrained
    2. Emergency (High priority) — corridor semi-cleared
    3. Emergency (Critical)      — corridor fully forced PhaseA, hospital PhaseC
    """
    csp = CSPSchedulerModule()

    print("\n" + "=" * 70)
    print(" CSP SCHEDULER / CONTROL ALLOCATION MODULE — DEMO")
    print("=" * 70)

    # Test 1: Normal traffic control 
    print("\n>>> Test 1: Normal Traffic Control (no emergency)")
    r1 = csp.allocate({
        'request_id'        : 'REQ-CSP-001',
        'emergency_corridor': False,
        'priority_level'    : 'Normal',
        'vehicle_id'        : 'CAR-22',
        'description_note'  : 'Routine signal scheduling for morning traffic'
    })
    print_result(r1, show_trace=True)

    #  Test 2: Emergency corridor — High priority 
    print("\n>>> Test 2: Emergency Corridor — High Priority (Fire Truck)")
    r2 = csp.allocate({
        'request_id'        : 'REQ-CSP-002',
        'emergency_corridor': True,
        'priority_level'    : 'High',
        'vehicle_id'        : 'FIRE-03',
        'description_note'  : 'Fire truck en route, partial corridor clearance'
    })
    print_result(r2, show_trace=True)

    #  Test 3: Emergency corridor — Critical priority (Ambulance) 
    print("\n>>> Test 3: Emergency Corridor — CRITICAL Priority (Ambulance)")
    r3 = csp.allocate({
        'request_id'        : 'REQ-CSP-003',
        'emergency_corridor': True,
        'priority_level'    : 'Critical',
        'vehicle_id'        : 'AMB-01',
        'description_note'  : 'Ambulance to City_Hospital, maximum priority'
    })
    print_result(r3, show_trace=True)





if __name__ == "__main__":
    run_demo()
