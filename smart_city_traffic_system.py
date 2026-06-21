"""
=============================================================================
AL-2002 - Artificial Intelligence Lab | Final Project
Smart City Traffic & Emergency Response AI System
=============================================================================
Module      : Final Response Layer + Full System Integration (Module 7)
File        : smart_city_traffic_system.py
Description : Integrates all six previous modules into one unified system.

              This file is the TOP-LEVEL entry point of the entire project.
              Run this file to start the Smart City Traffic & Emergency
              Response AI System.

              Integration order (per pipeline):
                1. Input & Preprocessing  — validate and normalise request
                2. Request Router         — select correct pipeline
                3. ANN Priority Module    — predict urgency/priority (if needed)
                4. Logic / KB Module      — policy validation (if needed)
                5. CSP Scheduler          — signal allocation (if needed)
                6. Search & Navigation    — route finding (if needed)
                7. Final Response Layer   — aggregate and present results

              The Final Response Layer:
                - Collects only the outputs of modules that were activated
                - Never shows fields from modules that were not used
                - Builds a structured result object
                - Prints a clear, formatted, operator-readable response

              System Menu:
                The integrated system runs as an interactive console
                application with a menu for submitting new requests,
                viewing predefined demo scenarios, and exiting.

HOW TO RUN:
    python smart_city_traffic_system.py

FILES REQUIRED (all in the same directory):
    ann_priority_module.py
    logic_kb_module.py
    csp_scheduler_module.py
    search_navigation_module.py
    input_preprocessing_router.py
    smart_city_traffic_system.py   <- this file
=============================================================================
"""

import sys





# Import all modules
try:
    from ann_priority_module        import ANNPriorityModule
    from logic_kb_module            import KnowledgeBaseModule
    from csp_scheduler_module       import CSPSchedulerModule
    from search_navigation_module   import SearchNavigationModule
    from input_preprocessing_router import (InputPreprocessor, RequestRouter,
                                            InteractiveInput)
except ImportError as e:
    print(f"\n[ERROR] Could not import a required module: {e}")
    print("Make sure all 5 module files are in the same directory as this file.")
    sys.exit(1)



# Section 1: Final Response Builder

class FinalResponseLayer:
    """
    Aggregates the outputs of whichever modules were activated for a request
    and produces a single, clean, operator-readable response.

    Rules:
      - Only include fields from modules that were actually used.
      - Emergency responses include priority, authorisation, corridor,
        signal plan, and route together.
      - Route-only responses include only the path and travel info.
      - Policy checks include only the KB validation result.
      - All responses include a plain-English decision summary.
    """

    def build(self, request, pipeline, module_outputs):
        """
        Builds the final response object.

        Parameters
        ----------
        request        : dict — standardised request from preprocessor
        pipeline       : dict — pipeline descriptor from router
        module_outputs : dict — keyed by module name, values are their results
                         Keys may include: 'ANN', 'KB', 'CSP', 'Search'

        Returns
        -------
        dict with:
            request_id      : str
            status          : 'Approved' | 'Rejected' | 'Partial' | 'Error'
            category        : str
            vehicle_id      : str
            vehicle_type    : str
            sections        : list of section dicts (for display)
            decision_summary: str — plain-English final decision
        """
        req_id   = request.get('request_id', 'N/A')
        category = request.get('request_category', 'N/A')
        vid      = request.get('vehicle_id', 'N/A')
        vtype    = request.get('vehicle_type', 'N/A')

        sections = []
        status   = 'Approved'

        # Section: ANN Priority
        if 'ANN' in module_outputs:
            ann = module_outputs['ANN']
            sections.append({
                'title': 'Priority Prediction (ANN)',
                'fields': [
                    ('Urgency Classification',
                     ann['binary']['label'] +
                     f"  (confidence: {ann['binary']['confidence']:.2%})"),
                    ('Priority Level',
                     ann['priority']['priority_level'] +
                     f"  (confidence: {ann['priority']['confidence']:.2%})"),
                    ('All Priority Scores',
                     ', '.join(f"{k}: {v:.2f}"
                               for k, v in
                               ann['priority']['all_scores'].items())),
                ]
            })

        # Section: Policy Validation (KB)
        if 'KB' in module_outputs:
            kb = module_outputs['KB']
            kb_status = kb.get('status', 'Unknown')
            if kb_status == 'Rejected':
                status = 'Rejected'

            auth_list  = kb.get('authorized', []) or ['None']
            allow_list = kb.get('allowed_actions', []) or ['None']

            sections.append({
                'title': 'Policy Validation (Knowledge Base)',
                'fields': [
                    ('Decision',         kb_status),
                    ('Priority Level',   kb.get('priority_level') or 'N/A'),
                    ('Authorizations',   ', '.join(auth_list)),
                    ('Allowed Actions',  ', '.join(allow_list)),
                    ('Emergency Corridor',
                     'Yes' if kb.get('emergency_corridor') else 'No'),
                    ('Rules Fired',      str(len(kb.get('rule_trace', [])))),
                ]
            })

        # Section: Signal Control Plan (CSP)
        if 'CSP' in module_outputs:
            csp = module_outputs['CSP']
            if not csp.get('success'):
                status = 'Partial'

            csp_fields = [
                ('Allocation Status',
                 'Success' if csp.get('success') else 'Failed'),
                ('Solver Steps', str(csp.get('steps', 'N/A'))),
            ]

            if csp.get('plan'):
                for row in csp['plan']:
                    csp_fields.append(
                        (f"  {row['signal_id']} {row['location']}",
                         f"{row['phase']}  —  {row['description']}")
                    )

            sections.append({
                'title' : 'Signal Control Plan (CSP Scheduler)',
                'fields': csp_fields,
            })

        # Section: Route & Navigation (Search)
        if 'Search' in module_outputs:
            nav = module_outputs['Search']
            if not nav.get('found'):
                status = 'Partial'

            path_str = (' → '.join(nav['path'])
                        if nav.get('path') else 'No path found')
            cost_label = ('hops' if nav.get('algorithm') == 'BFS'
                          else 'cost units')
            cost_val   = (str(nav['cost'])
                          if nav.get('found') else '∞')

            sections.append({
                'title': 'Route & Navigation (Search)',
                'fields': [
                    ('Algorithm Used',   nav.get('algorithm', 'N/A')),
                    ('Route Found',      'Yes' if nav.get('found') else 'No'),
                    ('Recommended Path', path_str),
                    ('Total Cost',
                     f"{cost_val} {cost_label}"),
                    ('Nodes Explored',
                     str(len(nav.get('explored', [])))),
                ]
            })

        # Build plain-English decision summary 
        summary = self._build_summary(
            request, pipeline, module_outputs, status)

        return {
            'request_id'      : req_id,
            'status'          : status,
            'category'        : category,
            'vehicle_id'      : vid,
            'vehicle_type'    : vtype,
            'sections'        : sections,
            'decision_summary': summary,
        }

   
   
   
   
   
   
    def _build_summary(self, request, pipeline, module_outputs, status):
        """
        Constructs a plain-English paragraph describing the final decision.

        Parameters
        ----------
        request        : dict
        pipeline       : dict
        module_outputs : dict
        status         : str

        Returns
        -------
        str
        """
        vid      = request.get('vehicle_id', 'N/A')
        vtype    = request.get('vehicle_type', 'unknown vehicle')
        src      = request.get('current_location', '?')
        dst      = request.get('destination', '?')
        category = request.get('request_category', '?')

        parts = []

        # Opening line
        parts.append(
            f"Request '{request.get('request_id')}' submitted for "
            f"{vtype} '{vid}' travelling from {src} to {dst}."
        )

        # ANN summary
        if 'ANN' in module_outputs:
            ann = module_outputs['ANN']
            parts.append(
                f"The ANN module classified this as "
                f"'{ann['binary']['label']}' with a predicted priority "
                f"level of '{ann['priority']['priority_level']}'."
            )

        # KB summary
        if 'KB' in module_outputs:
            kb = module_outputs['KB']
            kb_status = kb.get('status', 'Unknown')
            priority  = kb.get('priority_level', 'N/A')
            corridor  = kb.get('emergency_corridor', False)
            auth      = kb.get('authorized', [])

            if kb_status == 'Approved':
                parts.append(
                    f"Policy validation approved the request with "
                    f"{priority} priority."
                    + (" An emergency corridor has been granted." if corridor
                       else "")
                    + (f" Authorizations: {', '.join(auth)}." if auth else "")
                )
            else:
                parts.append(
                    f"Policy validation REJECTED the request — "
                    f"the vehicle is not authorised for the requested action."
                )

        # CSP summary
        if 'CSP' in module_outputs:
            csp = module_outputs['CSP']
            if csp.get('success'):
                phases = {row['signal_id']: row['phase']
                          for row in csp.get('plan', [])}
                parts.append(
                    f"Signal control plan allocated: "
                    + ', '.join(f"{sid}={ph}"
                                for sid, ph in phases.items()) + '.'
                )
            else:
                parts.append(
                    "Signal control allocation could not find a valid plan."
                )

        # Search summary
        if 'Search' in module_outputs:
            nav = module_outputs['Search']
            if nav.get('found'):
                algo = nav.get('algorithm', '?')
                cost = nav.get('cost', '?')
                cost_label = 'hops' if algo == 'BFS' else 'cost units'
                path = nav.get('path', [])
                parts.append(
                    f"{algo} search found a route in {cost} {cost_label}: "
                    f"{' → '.join(path)}."
                )
            else:
                parts.append(
                    f"No navigable route was found from {src} to {dst}."
                )

        # Final decision line
        if status == 'Approved':
            parts.append("FINAL DECISION: Request approved. Proceed as planned.")
        elif status == 'Rejected':
            parts.append("FINAL DECISION: Request rejected. Action not authorised.")
        else:
            parts.append(
                "FINAL DECISION: Partial result — some modules could not "
                "complete. Manual review recommended."
            )

        return ' '.join(parts)



# Section 2: System Orchestrator

class SmartCityTrafficSystem:
    """
    Top-level orchestrator that connects all modules in sequence.

    Startup initialises the ANN (trains both networks), KB, CSP, Search,
    Preprocessor, and Router. After startup, each call to process_request()
    runs the full pipeline for a single request and returns the final result.
    """

    def __init__(self):
        """Initialises and warms up all AI modules."""
        print("\n" + "=" * 65)
        print("  SMART CITY TRAFFIC & EMERGENCY RESPONSE AI SYSTEM")
        print("  AL-2002 — Artificial Intelligence Lab — Final Project")
        print("=" * 65)
        print("\n  Initialising modules, please wait...\n")

        self.preprocessor    = InputPreprocessor()
        self.router          = RequestRouter()
        self.ann_module      = ANNPriorityModule()    # Trains on init
        self.kb_module       = KnowledgeBaseModule()
        self.csp_module      = CSPSchedulerModule()
        self.nav_module      = SearchNavigationModule()
        self.response_layer  = FinalResponseLayer()

        print("\n  All modules ready. System online.\n")

    
    def process_request(self, raw_input):
        """
        Runs the full pipeline for a single raw request.

        Parameters
        ----------
        raw_input : dict — the unvalidated request from user or operator

        Returns
        -------
        dict — final response from FinalResponseLayer.build()
        """
        # Step 1: Input & Preprocessing 
        pre_result = self.preprocessor.process(raw_input)

        if not pre_result['valid']:
            return {
                'request_id'      : raw_input.get('request_id', 'N/A'),
                'status'          : 'Error',
                'category'        : raw_input.get('request_category', 'N/A'),
                'vehicle_id'      : raw_input.get('vehicle_id', 'N/A'),
                'vehicle_type'    : raw_input.get('vehicle_type', 'N/A'),
                'sections'        : [],
                'decision_summary': ('Input validation failed: ' +
                                     '; '.join(pre_result['errors'])),
                'errors'          : pre_result['errors'],
            }

        request = pre_result['request']

        # Step 2: Request Router 
        pipeline = self.router.route(request)

        if pipeline.get('error'):
            return {
                'request_id'      : request['request_id'],
                'status'          : 'Error',
                'category'        : request['request_category'],
                'vehicle_id'      : request['vehicle_id'],
                'vehicle_type'    : request['vehicle_type'],
                'sections'        : [],
                'decision_summary': f"Routing error: {pipeline['error']}",
            }

        module_outputs = {}

        # Step 3: ANN Priority Module 
        if pipeline['needs_ann']:
            ann_features = request.get('ann_features', [])
            raw_features = {
                'vehicle_type'    : request.get('vehicle_class', 'civilian'),
                'severity'        : request.get('incident_severity', 'none'),
                'time_sensitivity': request.get('time_sensitivity', False),
                'traffic_density' : request.get('traffic_density', 'low'),
                'distance'        : request.get('estimated_distance_km', 6.0),
                'priority_claim'  : request.get('priority_claim', False),
            }
            module_outputs['ANN'] = {
                'binary'  : self.ann_module.predict_binary(raw_features),
                'priority': self.ann_module.predict_priority(raw_features),
                'features': ann_features,
            }

        # Step 4: Logic / Knowledge Base 
        if pipeline['needs_kb']:
            kb_result = self.kb_module.evaluate(request)
            module_outputs['KB'] = kb_result

        # Step 5: CSP Scheduler
        if pipeline['needs_csp']:
            # Determine emergency corridor from KB output (if available)
            emergency_corridor = False
            priority_level     = 'Normal'

            if 'KB' in module_outputs:
                emergency_corridor = module_outputs['KB'].get(
                    'emergency_corridor', False)
                priority_level = (module_outputs['KB'].get('priority_level')
                                  or 'Normal')
            elif 'ANN' in module_outputs:
                priority_level = (module_outputs['ANN']['priority']
                                  .get('priority_level', 'Normal'))
                emergency_corridor = (
                    request.get('vehicle_class') == 'emergency' and
                    request.get('destination') == 'City_Hospital'
                )

            csp_result = self.csp_module.allocate({
                'request_id'        : request['request_id'],
                'emergency_corridor': emergency_corridor,
                'priority_level'    : priority_level,
                'vehicle_id'        : request['vehicle_id'],
                'control_zone'      : request.get('control_zone', ''),
                'description_note'  : request.get('description_note', ''),
            })
            module_outputs['CSP'] = csp_result

        # Step 6: Search & Navigation 
        if pipeline['needs_search']:
            nav_result = self.nav_module.find_route({
                'request_id'      : request['request_id'],
                'current_location': request['current_location'],
                'destination'     : request['destination'],
                'request_category': request['request_category'],
                'algorithm'       : pipeline['algorithm'],
                'use_weighted'    : pipeline['use_weighted'],
            })
            module_outputs['Search'] = nav_result

        # Step 7: Final Response Layer 
        final_response = self.response_layer.build(
            request, pipeline, module_outputs)

        return final_response



# Section 3: Console Display

def print_final_response(response):
    """
    Displays the final system response in a clean, operator-readable format.
    Uses simple lines instead of box-drawing characters for compatibility
    across all terminals and operating systems.

    Parameters
    ----------
    response : dict — returned by SmartCityTrafficSystem.process_request()
    """
    import shutil
    W = shutil.get_terminal_size(fallback=(120, 40)).columns - 2

    def divider(char='='):
        print(char * W)

    def section_divider():
        print('-' * W)

    def print_field(label, value):
        """Print label-value row. Label col = 30 chars, value fills rest of W."""
        LABEL_W = 30
        label_col   = f"  {label:<{LABEL_W}}: "
        label_width = len(label_col)           # 34 chars always
        value_width = W - label_width
        value       = str(value)

        if len(value) <= value_width:
            # Pad value with spaces so line always reaches full width
            print(f"{label_col}{value:<{value_width}}")
        else:
            # Word-wrap at word boundaries, each line padded to full width
            words  = value.split()
            line   = ""
            first  = True
            indent = " " * label_width
            for word in words:
                test = (line + " " + word).strip()
                if len(test) > value_width and line:
                    row = f"{label_col}{line:<{value_width}}" if first else f"{indent}{line:<{value_width}}"
                    print(row)
                    first = False
                    line  = word
                else:
                    line = test
            if line:
                row = f"{label_col}{line:<{value_width}}" if first else f"{indent}{line:<{value_width}}"
                print(row)

    def print_wrapped(text, indent=2):
        """Word-wrap decision summary to full W, each line padded."""
        words = text.split()
        line  = ""
        pad   = " " * indent
        avail = W - indent
        for word in words:
            test = (line + " " + word).strip()
            if len(test) > avail and line:
                print(f"{pad}{line:<{avail}}")
                line = word
            else:
                line = test
        if line:
            print(f"{pad}{line:<{avail}}")

    # Header 
    print()
    print("\n-\n")
    divider('=')
    print(f"  SMART CITY TRAFFIC SYSTEM  --  FINAL RESPONSE")
    divider('=')

    status_icon = {
        'Approved': '[APPROVED]',
        'Rejected': '[REJECTED]',
        'Partial' : '[PARTIAL] ',
        'Error'   : '[ERROR]   ',
    }.get(response.get('status', ''), '[UNKNOWN] ')

    print_field("Request ID",  response.get('request_id', 'N/A'))
    print_field("Vehicle",
                f"{response.get('vehicle_id','N/A')} "
                f"({response.get('vehicle_type','N/A')})")
    print_field("Category",    response.get('category', 'N/A'))
    print_field("Status",      status_icon)
    divider('=')

    # Module sections 
    for section in response.get('sections', []):
        title = section.get('title', 'Section')
        print(f"\n  >> {title}")
        section_divider()
        for field_name, field_value in section.get('fields', []):
            print_field(field_name, field_value)

    # Decision summary
    print()
    divider('=')
    print("  DECISION SUMMARY")
    section_divider()
    print_wrapped(response.get('decision_summary', ''), indent=2)
    divider('=')



# Section 4: Predefined Demo Scenarios

DEMO_SCENARIOS = [
    {
        'label': "Ambulance → City_Hospital (Integrated — Critical)",
        'raw': {
            'request_id'       : 'DEMO-001',
            'vehicle_id'       : 'AMB-01',
            'vehicle_type'     : 'ambulance',
            'request_category' : 'Integrated_City_Service_Request',
            'current_location' : 'Central_Junction',
            'destination'      : 'City_Hospital',
            'incident_severity': 'high',
            'time_sensitivity' : True,
            'traffic_density'  : 'high',
            'priority_claim'   : True,
            'control_zone'     : 'Central_Junction',
            'requested_action' : 'SignalOverride',
            'description_note' : 'Cardiac arrest patient — critical',
        }
    },
    {
        'label': "Civilian Car — Standard Route Request (BFS)",
        'raw': {
            'request_id'       : 'DEMO-002',
            'vehicle_id'       : 'CAR-55',
            'vehicle_type'     : 'car',
            'request_category' : 'Route_Request',
            'current_location' : 'South_Residential',
            'destination'      : 'East_Market',
            'incident_severity': 'none',
            'time_sensitivity' : False,
            'traffic_density'  : 'medium',
            'priority_claim'   : False,
        }
    },
    {
        'label': "Civilian Car — Policy Check (Signal Override → Rejected)",
        'raw': {
            'request_id'       : 'DEMO-003',
            'vehicle_id'       : 'CAR-99',
            'vehicle_type'     : 'car',
            'request_category' : 'Policy_Check',
            'current_location' : 'North_Station',
            'destination'      : 'East_Market',
            'incident_severity': 'none',
            'time_sensitivity' : False,
            'control_zone'     : 'North_Station',
            'requested_action' : 'SignalOverride',
            'priority_claim'   : False,
        }
    },
    {
        'label': "Fire Truck — Emergency Response (A* + CSP)",
        'raw': {
            'request_id'       : 'DEMO-004',
            'vehicle_id'       : 'FIRE-03',
            'vehicle_type'     : 'fire_truck',
            'request_category' : 'Emergency_Response_Request',
            'current_location' : 'North_Station',
            'destination'      : 'City_Hospital',
            'incident_severity': 'high',
            'time_sensitivity' : True,
            'traffic_density'  : 'high',
            'priority_claim'   : True,
            'control_zone'     : 'North_Station',
            'requested_action' : 'SignalOverride',
            'description_note' : 'Structure fire, casualties en route to hospital',
        }
    },
    {
        'label': "Police Car — Control Allocation (KB + CSP + UCS)",
        'raw': {
            'request_id'       : 'DEMO-005',
            'vehicle_id'       : 'POL-07',
            'vehicle_type'     : 'police_car',
            'request_category' : 'Control_Allocation_Request',
            'current_location' : 'Police_HQ',
            'destination'      : 'City_Hospital',
            'incident_severity': 'medium',
            'time_sensitivity' : True,
            'traffic_density'  : 'medium',
            'priority_claim'   : True,
            'control_zone'     : 'River_Bridge',
            'requested_action' : 'SignalOverride',
        }
    },
]



# Section 5: Main Menu

def print_menu():
    """Prints the main system menu."""
    print("\n" + "─" * 65)
    print("  MAIN MENU")
    print("─" * 65)
    print("  [1]  — Ambulance Emergency (Integrated)")
    print("  [2]  — Civilian Route Request")
    print("  [3]  — Civilian Policy Check")
    print("  [4]  — Fire Truck Emergency Response")
    print("  [5]  — Police Control Allocation")
    print("  [6]  Run ALL demo scenarios")
    print("  [7]  Enter a custom request manually")
    print("  [0]  Exit")
    print("─" * 65)


def run_system():
    """
    Starts the full interactive Smart City Traffic System.
    Initialises all modules once, then serves requests from the menu.
    """
    system = SmartCityTrafficSystem()

    while True:
        print_menu()

        try:
            choice = input("  Enter choice: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  System shutting down. Goodbye.\n")
            break

        if choice == '0':
            print("\n  System shutting down. Goodbye.\n")
            break

        elif choice in ('1', '2', '3', '4', '5'):
            scenario = DEMO_SCENARIOS[int(choice) - 1]
            print(f"\n  Running: {scenario['label']}")
            response = system.process_request(scenario['raw'])
            print_final_response(response)

        elif choice == '6':
            print("\n  Running all demo scenarios...\n")
            for i, scenario in enumerate(DEMO_SCENARIOS, 1):
                print(f"\n{'='*65}")
                print(f"  SCENARIO {i}: {scenario['label']}")
                print('='*65)
                response = system.process_request(scenario['raw'])
                print_final_response(response)
            print("\n  All scenarios complete.")

        elif choice == '7':
            interactive = InteractiveInput()
            collected   = interactive.collect()
            if collected:
                response = system.process_request(collected)
                print_final_response(response)
            else:
                print("\n  Request entry cancelled or failed validation.")

        else:
            print("  Invalid choice. Please enter 0–7.")



# Entry Point

if __name__ == "__main__":
    run_system()