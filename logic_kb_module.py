"""
=============================================================================
AL-2002 - Artificial Intelligence Lab | Final Project
Smart City Traffic & Emergency Response AI System
=============================================================================
Module      : Logic / Knowledge Base Module (Module 4)
File        : logic_kb_module.py
Description : Implements a rule-based reasoning engine that validates traffic
              requests against a predefined knowledge base of traffic policy
              predicates and inference rules.

              The module mirrors formal logic predicates defined in the project
              spec and evaluates them using forward-chaining inference.

              Predicates modelled:
                Vehicle, EmergencyVehicle, CivilianVehicle,
                Location, SignalZone, Hospital, Request,
                RequestType, CurrentLocation, Destination,
                IncidentSeverity, TimeSensitive, Priority,
                Authorized, AllowedAction, EmergencyCorridor,
                EmergencyRoute, SignalOverride, Approved, Rejected

              Rules modelled (from spec):
                R01: EmergencyVehicle ∧ HighSeverity   -> Priority(Critical)
                R02: EmergencyVehicle ∧ TimeSensitive  -> Priority(High)
                R03: CivilianVehicle                   -> Priority(Normal)
                R04: EmergencyVehicle ∧ SignalZone      -> Authorized(SignalOverride)
                R05: CivilianVehicle ∧ SignalZone       -> ¬Authorized(SignalOverride)
                R06: EmergencyVehicle ∧ Dest=Hospital  -> EmergencyCorridor
                R07: EmergencyCorridor                 -> Authorized(EmergencyRoute)
                R08: Authorized(action)                -> AllowedAction(action)
                R09: ¬AllowedAction(action)            -> Rejected
                R10: Critical ∧ ¬Authorized(action)    -> ¬AllowedAction(action)
                R11: Critical ∧ Authorized(EmergRoute) -> AllowedAction(SignalOverride)
                R12: AllowedAction(action)             -> Approved
                R13–R18: RequestType-specific approval/rejection rules

Usage       : Import and call KnowledgeBaseModule().evaluate(request_dict)
              which returns a full reasoning result with approval status,
              derived facts, and a trace of fired rules.
=============================================================================
"""



# Section 1: Knowledge Base — Static Facts

class KnowledgeBase:
    """
    Stores the static world knowledge for the smart city traffic domain.

    Contains:
        - Known vehicles and their types
        - City locations
        - Signal zones
        - Hospital locations
        - Valid request categories
    """

    # Known emergency vehicle IDs
    EMERGENCY_VEHICLES = {
        'ambulance', 'fire_truck', 'police_car',
        'rescue_unit', 'hazmat_unit'
    }

    # Known civilian vehicle IDs
    CIVILIAN_VEHICLES = {
        'car', 'bus', 'motorcycle', 'truck', 'van', 'taxi'
    }

    # City locations (nodes from the city graph)
    LOCATIONS = {
        'Central_Junction', 'North_Station', 'East_Market',
        'River_Bridge', 'City_Hospital', 'South_Residential',
        'West_Terminal', 'Industrial_Zone', 'Airport_Road',
        'Stadium', 'Police_HQ', 'Traffic_Control_Center',
        'Fire_Station'
    }

    # Intersections that are designated signal-controlled zones
    SIGNAL_ZONES = {
        'Central_Junction', 'North_Station', 'East_Market',
        'River_Bridge', 'City_Hospital'
    }

    # Locations classified as hospitals
    HOSPITALS = {'City_Hospital'}

    # Valid request categories
    REQUEST_CATEGORIES = {
        'Route_Request',
        'Policy_Check',
        'Control_Allocation_Request',
        'Emergency_Response_Request',
        'Integrated_City_Service_Request'
    }

    # Severity levels
    SEVERITY_LEVELS = {'none', 'low', 'medium', 'high'}

    # Priority levels (ordered low → high)
    PRIORITY_ORDER = ['Normal', 'High', 'Critical']



# Section 2: Fact Store — Dynamic Working Memory

class FactStore:
    """
    Holds all derived facts produced during a reasoning session.
    Acts as the working memory for the forward-chaining engine.

    Facts are stored as a set of (predicate, *args) tuples, e.g.:
        ('Priority', 'v1', 'Critical')
        ('Authorized', 'v1', 'EmergencyRoute')
        ('Approved', 'v1', 'req1')
    """

    def __init__(self):
        """Initialises an empty fact store."""
        self.facts = set()

    def add(self, *fact):
        """
        Adds a fact tuple to the store.

        Parameters
        ----------
        *fact : components of the fact, e.g. ('Priority', 'v1', 'Critical')
        """
        self.facts.add(fact)

    def has(self, *fact):
        """
        Checks whether a fact exists in the store.

        Parameters
        ----------
        *fact : components to look up

        Returns
        -------
        bool
        """
        return fact in self.facts

    def remove(self, *fact):
        """
        Removes a fact from the store if it exists.

        Parameters
        ----------
        *fact : components of the fact to remove
        """
        self.facts.discard(fact)

    def get_all(self):
        """Returns all facts as a sorted list for display."""
        return sorted(self.facts)



# Section 3: Inference Engine — Forward Chaining

class InferenceEngine:
    """
    Forward-chaining inference engine that applies the traffic policy rules
    in sequence, deriving new facts until no new conclusions can be drawn.

    Each rule method checks preconditions and adds conclusions to the
    FactStore. A trace list records which rules fired and why.
    """

    def __init__(self, kb, facts, trace):
        """
        Parameters
        ----------
        kb    : KnowledgeBase instance (static world knowledge)
        facts : FactStore instance (working memory)
        trace : list — will be populated with fired-rule descriptions
        """
        self.kb    = kb
        self.facts = facts
        self.trace = trace

    
    # Rule R01: EmergencyVehicle ∧ IncidentSeverity(High) → Priority(Critical)
    def rule_r01_critical_priority(self, vehicle_id, severity):
        """
        If a vehicle is an emergency vehicle and has high incident severity,
        derive that its priority is Critical.
        """
        if (self.facts.has('EmergencyVehicle', vehicle_id) and
                severity == 'high' and
                not self.facts.has('Priority', vehicle_id, 'Critical')):

            self.facts.add('Priority', vehicle_id, 'Critical')
            self.trace.append(
                "R01 FIRED: EmergencyVehicle({v}) ∧ IncidentSeverity({v}, High)"
                " → Priority({v}, Critical)".format(v=vehicle_id)
            )

    
    # Rule R02: EmergencyVehicle ∧ TimeSensitive → Priority(High)
    def rule_r02_high_priority(self, vehicle_id, time_sensitive):
        """
        If a vehicle is an emergency vehicle and the request is time-sensitive,
        derive Priority(High) — unless Critical is already set.
        """
        if (self.facts.has('EmergencyVehicle', vehicle_id) and
                time_sensitive and
                not self.facts.has('Priority', vehicle_id, 'Critical') and
                not self.facts.has('Priority', vehicle_id, 'High')):

            self.facts.add('Priority', vehicle_id, 'High')
            self.trace.append(
                "R02 FIRED: EmergencyVehicle({v}) ∧ TimeSensitive({v})"
                " → Priority({v}, High)".format(v=vehicle_id)
            )

    
    # Rule R03: CivilianVehicle → Priority(Normal)
    def rule_r03_normal_priority(self, vehicle_id):
        """
        All civilian vehicles receive Normal priority by default.
        """
        if (self.facts.has('CivilianVehicle', vehicle_id) and
                not self.facts.has('Priority', vehicle_id, 'Normal')):

            self.facts.add('Priority', vehicle_id, 'Normal')
            self.trace.append(
                "R03 FIRED: CivilianVehicle({v})"
                " → Priority({v}, Normal)".format(v=vehicle_id)
            )

    
    # Rule R04: EmergencyVehicle ∧ SignalZone(z) → Authorized(SignalOverride(z))
    
    def rule_r04_signal_override_auth(self, vehicle_id, control_zone):
        """
        Emergency vehicles are authorized to override signals in signal zones.
        """
        if (self.facts.has('EmergencyVehicle', vehicle_id) and
                control_zone in self.kb.SIGNAL_ZONES and
                not self.facts.has('Authorized', vehicle_id, 'SignalOverride')):

            self.facts.add('Authorized', vehicle_id, 'SignalOverride')
            self.trace.append(
                "R04 FIRED: EmergencyVehicle({v}) ∧ SignalZone({z})"
                " → Authorized({v}, SignalOverride)".format(
                    v=vehicle_id, z=control_zone)
            )

    
    # Rule R05: CivilianVehicle ∧ SignalZone → ¬Authorized(SignalOverride)
    
    def rule_r05_no_signal_override(self, vehicle_id, control_zone):
        """
        Civilian vehicles are NOT authorized to override signals.
        Records a NotAuthorized fact.
        """
        if (self.facts.has('CivilianVehicle', vehicle_id) and
                control_zone in self.kb.SIGNAL_ZONES and
                not self.facts.has('NotAuthorized', vehicle_id, 'SignalOverride')):

            self.facts.add('NotAuthorized', vehicle_id, 'SignalOverride')
            self.trace.append(
                "R05 FIRED: CivilianVehicle({v}) ∧ SignalZone({z})"
                " → ¬Authorized({v}, SignalOverride)".format(
                    v=vehicle_id, z=control_zone)
            )

    
    # Rule R06: EmergencyVehicle ∧ Destination=Hospital → EmergencyCorridor
    
    def rule_r06_emergency_corridor(self, vehicle_id, destination):
        """
        An emergency vehicle heading to a hospital is granted an
        emergency corridor.
        """
        if (self.facts.has('EmergencyVehicle', vehicle_id) and
                destination in self.kb.HOSPITALS and
                not self.facts.has('EmergencyCorridor', vehicle_id)):

            self.facts.add('EmergencyCorridor', vehicle_id)
            self.trace.append(
                "R06 FIRED: EmergencyVehicle({v}) ∧ Destination({v}, Hospital)"
                " → EmergencyCorridor({v})".format(v=vehicle_id)
            )

    
    
    
    # Rule R07: EmergencyCorridor(v) → Authorized(v, EmergencyRoute)
    
    def rule_r07_emergency_route_auth(self, vehicle_id):
        """
        A vehicle with an emergency corridor is authorized to use the
        emergency route.
        """
        if (self.facts.has('EmergencyCorridor', vehicle_id) and
                not self.facts.has('Authorized', vehicle_id, 'EmergencyRoute')):

            self.facts.add('Authorized', vehicle_id, 'EmergencyRoute')
            self.trace.append(
                "R07 FIRED: EmergencyCorridor({v})"
                " → Authorized({v}, EmergencyRoute)".format(v=vehicle_id)
            )

    
    
    # Rule R08: Authorized(v, action) → AllowedAction(v, action)
    
    def rule_r08_allowed_from_authorized(self, vehicle_id):
        """
        For each authorization fact, derive the corresponding AllowedAction.
        """
        for action in ['SignalOverride', 'EmergencyRoute']:
            if (self.facts.has('Authorized', vehicle_id, action) and
                    not self.facts.has('AllowedAction', vehicle_id, action)):

                self.facts.add('AllowedAction', vehicle_id, action)
                self.trace.append(
                    "R08 FIRED: Authorized({v}, {a})"
                    " → AllowedAction({v}, {a})".format(
                        v=vehicle_id, a=action)
                )

    
    
    # Rule R09: ¬AllowedAction(v, action) → Rejected(v, req)
    
    def rule_r09_rejected_if_not_allowed(self, vehicle_id, req_id, action):
        """
        If an action is not allowed, the request is rejected.
        Only fires if no AllowedAction exists for this vehicle+action pair.
        """
        if (not self.facts.has('AllowedAction', vehicle_id, action) and
                not self.facts.has('Approved', vehicle_id, req_id) and
                not self.facts.has('Rejected', vehicle_id, req_id)):

            self.facts.add('Rejected', vehicle_id, req_id)
            self.trace.append(
                "R09 FIRED: ¬AllowedAction({v}, {a})"
                " → Rejected({v}, {req})".format(
                    v=vehicle_id, a=action, req=req_id)
            )

    
    
    
    # Rule R10: Priority(Critical) ∧ ¬Authorized → ¬AllowedAction
    
    def rule_r10_critical_no_auth(self, vehicle_id, action):
        """
        A critical-priority vehicle without authorization cannot take an action.
        Adds a NotAllowed marker.
        """
        if (self.facts.has('Priority', vehicle_id, 'Critical') and
                not self.facts.has('Authorized', vehicle_id, action) and
                not self.facts.has('NotAllowed', vehicle_id, action)):

            self.facts.add('NotAllowed', vehicle_id, action)
            self.trace.append(
                "R10 FIRED: Priority({v}, Critical) ∧ ¬Authorized({v}, {a})"
                " → ¬AllowedAction({v}, {a})".format(v=vehicle_id, a=action)
            )

    
    
    
    # Rule R11: Priority(Critical) ∧ Authorized(EmergencyRoute)
    #           → AllowedAction(SignalOverride)
    
    def rule_r11_critical_signal_override(self, vehicle_id):
        """
        A critical-priority vehicle with emergency route authorization may
        also override signals, even without explicit SignalOverride auth.
        """
        if (self.facts.has('Priority', vehicle_id, 'Critical') and
                self.facts.has('Authorized', vehicle_id, 'EmergencyRoute') and
                not self.facts.has('AllowedAction', vehicle_id, 'SignalOverride')):

            self.facts.add('AllowedAction', vehicle_id, 'SignalOverride')
            self.trace.append(
                "R11 FIRED: Priority({v}, Critical) ∧ Authorized({v}, EmergencyRoute)"
                " → AllowedAction({v}, SignalOverride)".format(v=vehicle_id)
            )

    
    
    # Rule R12: AllowedAction(v, action) → Approved(v, req)
    
    def rule_r12_approved_if_allowed(self, vehicle_id, req_id):
        """
        If any action is allowed for this vehicle, approve the request.
        """
        for action in ['SignalOverride', 'EmergencyRoute']:
            if (self.facts.has('AllowedAction', vehicle_id, action) and
                    not self.facts.has('Approved', vehicle_id, req_id)):

                self.facts.add('Approved', vehicle_id, req_id)
                self.trace.append(
                    "R12 FIRED: AllowedAction({v}, {a})"
                    " → Approved({v}, {req})".format(
                        v=vehicle_id, a=action, req=req_id)
                )
                break

    
    # Rules R13–R18: RequestType-specific approval / rejection
    
    def rule_r13_route_request_approved(self, vehicle_id, req_id, req_type):
        """
        R13: Route_Request is always approved (no authorization needed).
        """
        if (req_type == 'Route_Request' and
                not self.facts.has('Approved', vehicle_id, req_id)):

            self.facts.add('Approved', vehicle_id, req_id)
            self.trace.append(
                "R13 FIRED: RequestType({req}, Route_Request)"
                " → Approved({v}, {req})".format(v=vehicle_id, req=req_id)
            )

    def rule_r14_policy_check(self, vehicle_id, req_id, req_type, action):
        """
        R14: Policy_Check → Approved if action is authorized.
        R15: Policy_Check → Rejected if action is NOT authorized.
        """
        if req_type != 'Policy_Check':
            return

        if (self.facts.has('Authorized', vehicle_id, action) and
                not self.facts.has('Approved', vehicle_id, req_id)):

            self.facts.add('Approved', vehicle_id, req_id)
            self.trace.append(
                "R14 FIRED: Policy_Check ∧ Authorized({v}, {a})"
                " → Approved({v}, {req})".format(
                    v=vehicle_id, a=action, req=req_id)
            )

        elif (not self.facts.has('Authorized', vehicle_id, action) and
              not self.facts.has('Rejected', vehicle_id, req_id) and
              not self.facts.has('Approved', vehicle_id, req_id)):

            self.facts.add('Rejected', vehicle_id, req_id)
            self.trace.append(
                "R15 FIRED: Policy_Check ∧ ¬Authorized({v}, {a})"
                " → Rejected({v}, {req})".format(
                    v=vehicle_id, a=action, req=req_id)
            )

    def rule_r16_control_allocation(self, vehicle_id, req_id, req_type, action):
        """
        R16: Control_Allocation_Request → Approved if AllowedAction.
        R17: Control_Allocation_Request → Rejected if ¬AllowedAction.
        """
        if req_type != 'Control_Allocation_Request':
            return

        if (self.facts.has('AllowedAction', vehicle_id, action) and
                not self.facts.has('Approved', vehicle_id, req_id)):

            self.facts.add('Approved', vehicle_id, req_id)
            self.trace.append(
                "R16 FIRED: Control_Allocation_Request ∧ AllowedAction({v}, {a})"
                " → Approved({v}, {req})".format(
                    v=vehicle_id, a=action, req=req_id)
            )

        elif (not self.facts.has('AllowedAction', vehicle_id, action) and
              not self.facts.has('Rejected', vehicle_id, req_id) and
              not self.facts.has('Approved', vehicle_id, req_id)):

            self.facts.add('Rejected', vehicle_id, req_id)
            self.trace.append(
                "R17 FIRED: Control_Allocation_Request ∧ ¬AllowedAction({v}, {a})"
                " → Rejected({v}, {req})".format(
                    v=vehicle_id, a=action, req=req_id)
            )

    def rule_r18_emergency_response(self, vehicle_id, req_id, req_type):
        """
        R18: Emergency_Response_Request → Approved if Priority(any) AND
             Authorized(EmergencyRoute).
        """
        if req_type != 'Emergency_Response_Request':
            return

        has_priority = any(
            self.facts.has('Priority', vehicle_id, lvl)
            for lvl in ['Normal', 'High', 'Critical']
        )

        if (has_priority and
                self.facts.has('Authorized', vehicle_id, 'EmergencyRoute') and
                not self.facts.has('Approved', vehicle_id, req_id)):

            self.facts.add('Approved', vehicle_id, req_id)
            self.trace.append(
                "R18 FIRED: Emergency_Response_Request ∧ Priority({v}, level)"
                " ∧ Authorized({v}, EmergencyRoute)"
                " → Approved({v}, {req})".format(v=vehicle_id, req=req_id)
            )

    def rule_r19_integrated_service(self, vehicle_id, req_id, req_type, action):
        """
        R19: Integrated_City_Service_Request → Approved if Critical AND
             Authorized(EmergencyRoute) AND AllowedAction(action).
        """
        if req_type != 'Integrated_City_Service_Request':
            return

        if (self.facts.has('Priority', vehicle_id, 'Critical') and
                self.facts.has('Authorized', vehicle_id, 'EmergencyRoute') and
                self.facts.has('AllowedAction', vehicle_id, action) and
                not self.facts.has('Approved', vehicle_id, req_id)):

            self.facts.add('Approved', vehicle_id, req_id)
            self.trace.append(
                "R19 FIRED: Integrated_City_Service_Request ∧ Critical"
                " ∧ Authorized(EmergencyRoute) ∧ AllowedAction({a})"
                " → Approved({v}, {req})".format(
                    a=action, v=vehicle_id, req=req_id)
            )



# Section 4: Knowledge Base Module (Public Interface)


class KnowledgeBaseModule:
    """
    Main Logic / Knowledge Base Module for the Smart City Traffic system.

    Accepts a structured traffic request, asserts initial facts from the
    request fields, runs the forward-chaining inference engine, and returns
    a detailed reasoning result including:
        - approval status (Approved / Rejected)
        - derived priority level
        - derived authorizations
        - full rule-firing trace
        - validation errors (if input is invalid)
    """

    def __init__(self):
        """Instantiates the static Knowledge Base."""
        self.kb = KnowledgeBase()

    
    def _validate_request(self, request):
        """
        Validates required fields in the request dictionary.

        Parameters
        ----------
        request : dict

        Returns
        -------
        list of str — validation error messages (empty if valid)
        """
        errors = []
        required = ['request_id', 'vehicle_id', 'vehicle_type',
                    'request_category', 'current_location', 'destination']

        for field in required:
            if field not in request or not request[field]:
                errors.append(f"Missing required field: '{field}'")

        if 'vehicle_type' in request:
            vt = request['vehicle_type'].lower()
            if (vt not in self.kb.EMERGENCY_VEHICLES and
                    vt not in self.kb.CIVILIAN_VEHICLES):
                errors.append(
                    f"Unknown vehicle_type '{request['vehicle_type']}'. "
                    f"Known types: {sorted(self.kb.EMERGENCY_VEHICLES | self.kb.CIVILIAN_VEHICLES)}"
                )

        if 'request_category' in request:
            if request['request_category'] not in self.kb.REQUEST_CATEGORIES:
                errors.append(
                    f"Unknown request_category '{request['request_category']}'. "
                    f"Valid: {sorted(self.kb.REQUEST_CATEGORIES)}"
                )

        if 'current_location' in request:
            if request['current_location'] not in self.kb.LOCATIONS:
                errors.append(
                    f"Unknown location '{request['current_location']}'."
                )

        if 'destination' in request:
            if request['destination'] not in self.kb.LOCATIONS:
                errors.append(
                    f"Unknown destination '{request['destination']}'."
                )

        if 'incident_severity' in request:
            if request['incident_severity'] not in self.kb.SEVERITY_LEVELS:
                errors.append(
                    f"Unknown severity '{request['incident_severity']}'. "
                    f"Valid: {sorted(self.kb.SEVERITY_LEVELS)}"
                )

        return errors

    
    def _assert_initial_facts(self, facts, request):
        """
        Seeds the FactStore with base facts derived directly from the
        request fields (before any inference rules run).

        Parameters
        ----------
        facts   : FactStore
        request : dict
        """
        vid  = request['vehicle_id']
        vtype = request['vehicle_type'].lower()

        # Vehicle type facts
        if vtype in self.kb.EMERGENCY_VEHICLES:
            facts.add('EmergencyVehicle', vid)
            facts.add('Vehicle', vid)
        else:
            facts.add('CivilianVehicle', vid)
            facts.add('Vehicle', vid)

        # Location facts
        facts.add('Location', request['current_location'])
        facts.add('Location', request['destination'])
        facts.add('CurrentLocation', vid, request['current_location'])
        facts.add('Destination', vid, request['destination'])

        # Signal zone facts
        control_zone = request.get('control_zone', request['current_location'])
        if control_zone in self.kb.SIGNAL_ZONES:
            facts.add('SignalZone', control_zone)

        # Hospital fact
        if request['destination'] in self.kb.HOSPITALS:
            facts.add('Hospital', request['destination'])

        # Request facts
        req_id = request['request_id']
        facts.add('Request', req_id)
        facts.add('RequestType', req_id, request['request_category'])

        # Severity and time sensitivity
        severity = request.get('incident_severity', 'none')
        facts.add('IncidentSeverity', vid, severity)

        if request.get('time_sensitivity', False):
            facts.add('TimeSensitive', vid)

    
    def evaluate(self, request):
        """
        Main entry point. Validates the request, seeds initial facts,
        runs forward-chaining inference, and returns a full result dict.

        Parameters
        ----------
        request : dict with fields:
            request_id        : str  — unique request identifier
            vehicle_id        : str  — vehicle identifier
            vehicle_type      : str  — e.g. 'ambulance', 'car'
            request_category  : str  — one of the 5 valid categories
            current_location  : str  — must be a known city location
            destination       : str  — must be a known city location
            incident_severity : str  — 'none'|'low'|'medium'|'high'
            time_sensitivity  : bool — True if time-critical
            control_zone      : str  — (optional) intersection being controlled
            priority_claim    : bool — (optional) vehicle claims priority

        Returns
        -------
        dict with:
            status          : 'Approved' | 'Rejected' | 'Error'
            approved        : bool
            priority_level  : str | None
            authorized      : list of str — granted authorizations
            allowed_actions : list of str — derived allowed actions
            emergency_corridor : bool
            rule_trace      : list of str — fired rule descriptions
            derived_facts   : list of tuples — all facts in working memory
            errors          : list of str — validation errors if any
            summary         : str — human-readable decision summary
        """
        # Step 1: Validate input 
        errors = self._validate_request(request)
        # from returned if errors: 
        if errors:
            return {
                'status'            : 'Error',
                'approved'          : False,
                'priority_level'    : None,
                'authorized'        : [],
                'allowed_actions'   : [],
                'emergency_corridor': False,
                'rule_trace'        : [],
                'derived_facts'     : [],
                'errors'            : errors,
                'summary'           : 'Request rejected due to validation errors: '
                                      + '; '.join(errors)
            }
        
        # else
        vid      = request['vehicle_id']
        req_id   = request['request_id']
        req_type = request['request_category']
        severity = request.get('incident_severity', 'none')
        time_s   = request.get('time_sensitivity', False)
        dest     = request['destination']
        control_zone = request.get('control_zone', request['current_location'])
        action   = request.get('requested_action', 'SignalOverride')

        # Step 2: Seed working memory 
        facts = FactStore()
        trace = []
        self._assert_initial_facts(facts, request)

        # Step 3: Forward-chaining — run all rules until stable
        engine = InferenceEngine(self.kb, facts, trace)
        changed = True
        iterations = 0

        while changed and iterations < 20:         # Safety cap on iterations
            iterations += 1
            before = len(facts.facts)

            # Fire all rules in order
            engine.rule_r01_critical_priority(vid, severity)
            engine.rule_r02_high_priority(vid, time_s)
            engine.rule_r03_normal_priority(vid)
            engine.rule_r04_signal_override_auth(vid, control_zone)
            engine.rule_r05_no_signal_override(vid, control_zone)
            engine.rule_r06_emergency_corridor(vid, dest)
            engine.rule_r07_emergency_route_auth(vid)
            engine.rule_r08_allowed_from_authorized(vid)
            engine.rule_r10_critical_no_auth(vid, action)
            engine.rule_r11_critical_signal_override(vid)
            engine.rule_r12_approved_if_allowed(vid, req_id)

            # Request-type specific rules
            engine.rule_r13_route_request_approved(vid, req_id, req_type)
            engine.rule_r14_policy_check(vid, req_id, req_type, action)
            engine.rule_r16_control_allocation(vid, req_id, req_type, action)
            engine.rule_r18_emergency_response(vid, req_id, req_type)
            engine.rule_r19_integrated_service(vid, req_id, req_type, action)

            # R09 runs last — only rejects if nothing approved it
            if not facts.has('Approved', vid, req_id):
                engine.rule_r09_rejected_if_not_allowed(vid, req_id, action)

            after = len(facts.facts)
            changed = (after != before)     # Keep going if new facts added

        # Step 4: Extract conclusions
        approved   = facts.has('Approved', vid, req_id)
        rejected   = facts.has('Rejected', vid, req_id)

        priority_level = None
        for lvl in ['Critical', 'High', 'Normal']:
            if facts.has('Priority', vid, lvl):
                priority_level = lvl
                break

        authorized = [a for a in ['SignalOverride', 'EmergencyRoute']
                      if facts.has('Authorized', vid, a)]

        allowed_actions = [a for a in ['SignalOverride', 'EmergencyRoute']
                           if facts.has('AllowedAction', vid, a)]

        emergency_corridor = facts.has('EmergencyCorridor', vid)

        status = 'Approved' if approved else ('Rejected' if rejected else 'Pending')

        # Step 5: Build summary 
        summary_parts = [
            f"Request '{req_id}' ({req_type}) for vehicle '{vid}'"
            f" [{request['vehicle_type']}]:",
            f"  Decision         : {status}",
            f"  Priority Level   : {priority_level or 'Not Assigned'}",
            f"  Authorizations   : {authorized if authorized else 'None'}",
            f"  Allowed Actions  : {allowed_actions if allowed_actions else 'None'}",
            f"  Emergency Corridor: {'Yes' if emergency_corridor else 'No'}",
            f"  Rules Fired      : {len(trace)}",
        ]
        summary = '\n'.join(summary_parts)
        
        # after the whole execution and checking all conditions
        return {
            'status'            : status,
            'approved'          : approved,
            'priority_level'    : priority_level,
            'authorized'        : authorized,
            'allowed_actions'   : allowed_actions,
            'emergency_corridor': emergency_corridor,
            'rule_trace'        : trace,
            'derived_facts'     : facts.get_all(),
            'errors'            : [],
            'summary'           : summary
        }





# Section 5: Pretty Printer

def print_result(result, show_facts=False):
    """
    Prints a formatted reasoning result to the console.

    Parameters
    ----------
    result     : dict returned by KnowledgeBaseModule.evaluate()
    show_facts : bool — if True, also print all derived facts
    """
    print("\n" + "=" * 60)
    print(" KNOWLEDGE BASE MODULE — REASONING RESULT")
    print("=" * 60)

    if result['status'] == 'Error':
        print("  STATUS  : ERROR")
        for e in result['errors']:
            print(f"  ✗ {e}")
        return

    status_icon = "✓" if result['approved'] else "✗"
    print(f"  STATUS           : {status_icon} {result['status']}")
    print(f"  Priority Level   : {result['priority_level'] or 'Not Assigned'}")
    print(f"  Authorizations   : {result['authorized'] or ['None']}")
    print(f"  Allowed Actions  : {result['allowed_actions'] or ['None']}")
    print(f"  Emerg. Corridor  : {'Yes' if result['emergency_corridor'] else 'No'}")

    print("\n  --- Rule Firing Trace ---")
    if result['rule_trace']:
        for i, rule in enumerate(result['rule_trace'], 1):
            print(f"  {i:2d}. {rule}")
    else:
        print("  (no rules fired)")

    if show_facts:
        print("\n  --- All Derived Facts ---")
        for fact in result['derived_facts']:
            print(f"  {fact}")

    print("\n  --- Summary ---")
    print(result['summary'])
    print("=" * 60)



# Section 6: Demo / Test

def run_demo():
    """
    Demonstrates the Knowledge Base Module with four test scenarios:
    1. Ambulance to City_Hospital (should be Approved, Critical)
    2. Civilian car requesting signal override (should be Rejected)
    3. Standard civilian route request (should be Approved, Normal)
    4. Emergency_Response_Request for police car (should be Approved, High)
    """
    kb_module = KnowledgeBaseModule()

    test_cases = [
        {
            'label': "Ambulance → City_Hospital (Emergency Response)",
            'request': {
                'request_id'       : 'REQ-001',
                'vehicle_id'       : 'AMB-01',
                'vehicle_type'     : 'ambulance',
                'request_category' : 'Emergency_Response_Request',
                'current_location' : 'Central_Junction',
                'destination'      : 'City_Hospital',
                'incident_severity': 'high',
                'time_sensitivity' : True,
                'control_zone'     : 'Central_Junction',
                'requested_action' : 'SignalOverride',
                'priority_claim'   : True
            }
        },
        {
            'label': "Civilian car requesting signal override (Policy Check)",
            'request': {
                'request_id'       : 'REQ-002',
                'vehicle_id'       : 'CAR-99',
                'vehicle_type'     : 'car',
                'request_category' : 'Policy_Check',
                'current_location' : 'North_Station',
                'destination'      : 'East_Market',
                'incident_severity': 'none',
                'time_sensitivity' : False,
                'control_zone'     : 'North_Station',
                'requested_action' : 'SignalOverride',
                'priority_claim'   : False
            }
        },
        {
            'label': "Civilian car — standard route request",
            'request': {
                'request_id'       : 'REQ-003',
                'vehicle_id'       : 'CAR-22',
                'vehicle_type'     : 'car',
                'request_category' : 'Route_Request',
                'current_location' : 'South_Residential',
                'destination'      : 'East_Market',
                'incident_severity': 'none',
                'time_sensitivity' : False,
                'control_zone'     : 'South_Residential',
                'requested_action' : 'SignalOverride',
                'priority_claim'   : False
            }
        },
        {
            'label': "Police car — Integrated City Service Request",
            'request': {
                'request_id'       : 'REQ-004',
                'vehicle_id'       : 'POL-07',
                'vehicle_type'     : 'police_car',
                'request_category' : 'Integrated_City_Service_Request',
                'current_location' : 'Police_HQ',
                'destination'      : 'City_Hospital',
                'incident_severity': 'high',
                'time_sensitivity' : True,
                'control_zone'     : 'River_Bridge',
                'requested_action' : 'SignalOverride',
                'priority_claim'   : True
            }
        },
    ]

    print("\n" + "=" * 60)
    print(" LOGIC / KNOWLEDGE BASE MODULE — DEMO")
    print("=" * 60)

    for i, case in enumerate(test_cases, 1):
        print(f"\n>>> Test {i}: {case['label']}")
        result = kb_module.evaluate(case['request'])
        print_result(result, show_facts=False)




if __name__ == "__main__":
    run_demo()
