"""
=============================================================================
AL-2002 - Artificial Intelligence Lab | Final Project
Smart City Traffic & Emergency Response AI System
=============================================================================
Module      : Input & Preprocessing + Request Router (Modules 1 & 2)
File        : input_preprocessing_router.py
Description : Implements two tightly coupled modules:

              MODULE 1 — Input & Preprocessing
              
              Entry point of the entire system. Responsible for:
                - Accepting a raw traffic request (dict / manual input)
                - Validating all required and optional fields
                - Normalising field values (case, whitespace, type coercion)
                - Estimating route distance from a lookup table
                - Building the standardised internal request object
                - Preparing the ANN feature vector for priority prediction

              All inputs are structured (dict-based). No NLP is used.
              Field validation uses explicit checks with clear error messages.

              MODULE 2 — Request Router
              
              Control-flow manager of the system. Receives the standardised
              request and decides which AI pipeline to activate:

                Route_Request
                   Search only

                Policy_Check
                   Logic / KB only

                Control_Allocation_Request
                   Logic / KB → CSP

                Emergency_Response_Request
                   ANN -> Logic / KB -> CSP -> Search

                Integrated_City_Service_Request
                   ANN -> Logic / KB -> CSP -> Search -> Final Response

              The router returns a pipeline descriptor that downstream
              modules use to sequence their execution.

Usage       : Call InputPreprocessor().process(raw_input) to validate and
              normalise a request, then pass the result to
              RequestRouter().route(processed_request) to get the pipeline.
              Use InteractiveInput().collect() for console-based data entry.
=============================================================================
"""



# Section 1: System-wide Constants

# Valid request categories and their required pipeline modules
PIPELINE_MAP = {
    'Route_Request': {
        'modules' : ['Search'],
        'label'   : 'Standard Route Guidance',
        'needs_ann': False,
        'needs_kb' : False,
        'needs_csp': False,
        'needs_search': True,
    },
    'Policy_Check': {
        'modules' : ['Logic_KB'],
        'label'   : 'Policy & Rule Validation',
        'needs_ann': False,
        'needs_kb' : True,
        'needs_csp': False,
        'needs_search': False,
    },
    'Control_Allocation_Request': {
        'modules' : ['Logic_KB', 'CSP'],
        'label'   : 'Signal / Lane Control Allocation',
        'needs_ann': False,
        'needs_kb' : True,
        'needs_csp': True,
        'needs_search': False,
    },
    'Emergency_Response_Request': {
        'modules' : ['ANN', 'Logic_KB', 'CSP', 'Search'],
        'label'   : 'Emergency Vehicle Priority & Routing',
        'needs_ann': True,
        'needs_kb' : True,
        'needs_csp': True,
        'needs_search': True,
    },
    'Integrated_City_Service_Request': {
        'modules' : ['ANN', 'Logic_KB', 'CSP', 'Search', 'FinalResponse'],
        'label'   : 'Full Integrated City Emergency Service',
        'needs_ann': True,
        'needs_kb' : True,
        'needs_csp': True,
        'needs_search': True,
    },
}

# Valid city locations 
VALID_LOCATIONS = {
    'Central_Junction', 'North_Station', 'East_Market',
    'River_Bridge', 'City_Hospital', 'South_Residential',
    'West_Terminal', 'Industrial_Zone', 'Airport_Road',
    'Stadium', 'Police_HQ', 'Traffic_Control_Center', 'Fire_Station',
}

# Valid vehicle types split by class
EMERGENCY_VEHICLE_TYPES = {
    'ambulance', 'fire_truck', 'police_car', 'rescue_unit', 'hazmat_unit'
}
CIVILIAN_VEHICLE_TYPES = {
    'car', 'bus', 'motorcycle', 'truck', 'van', 'taxi'
}
ALL_VEHICLE_TYPES = EMERGENCY_VEHICLE_TYPES | CIVILIAN_VEHICLE_TYPES

# Valid severity and density levels
VALID_SEVERITIES       = {'none', 'low', 'medium', 'high'}
VALID_TRAFFIC_DENSITIES = {'low', 'medium', 'high'}

# Signal zones 
# subset of VALID_LOCATIONS that have signal control
SIGNAL_ZONES = {
    'Central_Junction', 'North_Station', 'East_Market',
    'River_Bridge', 'City_Hospital',
}

# Approximate distance table between city locations (in km).
# Used to estimate route distance for the ANN feature vector.
DISTANCE_TABLE = {
    ('Central_Junction',  'City_Hospital')      : 4.0,
    ('Central_Junction',  'North_Station')      : 3.0,
    ('Central_Junction',  'East_Market')        : 3.0,
    ('Central_Junction',  'West_Terminal')      : 4.0,
    ('Central_Junction',  'River_Bridge')       : 5.0,
    ('Central_Junction',  'South_Residential')  : 5.0,
    ('Central_Junction',  'Police_HQ')          : 7.0,
    ('Central_Junction',  'Fire_Station')       : 6.0,
    ('Central_Junction',  'Traffic_Control_Center'): 8.0,
    ('Central_Junction',  'Airport_Road')       : 9.0,
    ('Central_Junction',  'Stadium')            : 7.0,
    ('Central_Junction',  'Industrial_Zone')    : 8.0,
    ('North_Station',     'City_Hospital')      : 7.0,
    ('North_Station',     'River_Bridge')       : 4.0,
    ('North_Station',     'Traffic_Control_Center'): 3.0,
    ('South_Residential', 'City_Hospital')      : 3.0,
    ('South_Residential', 'East_Market')        : 3.0,
    ('South_Residential', 'Airport_Road')       : 5.0,
    ('East_Market',       'City_Hospital')      : 3.0,
    ('East_Market',       'Stadium')            : 3.0,
    ('River_Bridge',      'Police_HQ')          : 2.0,
    ('Airport_Road',      'Stadium')            : 2.0,
    ('West_Terminal',     'Fire_Station')       : 2.0,
    ('West_Terminal',     'Industrial_Zone')    : 4.0,
    ('Police_HQ',         'Traffic_Control_Center'): 2.0,
}

# Normalisation maps for ANN feature vector preparation
VEHICLE_TYPE_MAP   = {'civilian': 0.0, 'emergency': 1.0}
SEVERITY_MAP       = {'none': 0.0, 'low': 0.33, 'medium': 0.67, 'high': 1.0}
DENSITY_MAP        = {'low': 0.0, 'medium': 0.5, 'high': 1.0}
MAX_DISTANCE_KM    = 20.0



# Section 2: Field Validators

def _validate_string_field(value, field_name, allowed=None, required=True):
    """
    Validates a string field from the raw request.

    Parameters
    ----------
    value      : any    — the raw value to validate
    field_name : str    — used in error messages
    allowed    : set    — if provided, value must be in this set
    required   : bool   — if True and value is missing, returns an error

    Returns
    -------
    (normalised_value, error_message)
    normalised_value is None if validation fails.
    error_message is None if validation passes.
    """
    if value is None or str(value).strip() == '':
        if required:
            return None, f"'{field_name}' is required but missing or empty."
        return None, None                              # Optional field, absent

    normalised = str(value).strip()

    if allowed is not None and normalised.lower() not in {a.lower() for a in allowed}:
        # Try to find the correctly-cased version
        matched = next((a for a in allowed
                        if a.lower() == normalised.lower()), None)
        if matched:
            return matched, None                       # Corrected casing
        return None, (f"'{field_name}' value '{normalised}' is not valid. "
                      f"Allowed: {sorted(allowed)}")

    # Return with corrected casing from allowed set
    if allowed:
        matched = next((a for a in allowed
                        if a.lower() == normalised.lower()), normalised)
        return matched, None

    return normalised, None


def _validate_bool_field(value, field_name, default=False):
    """
    Validates and coerces a boolean field.
    Accepts: True/False, 'true'/'false', 'yes'/'no', '1'/'0', 1/0.

    Parameters
    ----------
    value      : any  — the raw value
    field_name : str  — used in error messages
    default    : bool — returned when value is None / empty

    Returns
    -------
    (bool_value, error_message)
    """
    if value is None or str(value).strip() == '':
        return default, None

    if isinstance(value, bool):
        return value, None

    s = str(value).strip().lower()
    if s in ('true', 'yes', '1'):
        return True, None
    if s in ('false', 'no', '0'):
        return False, None

    return None, (f"'{field_name}' must be a boolean "
                  f"(true/false/yes/no/1/0). Got: '{value}'")


def _validate_float_field(value, field_name, min_val=0.0, max_val=None,
                          default=None, required=False):
    """
    Validates and coerces a numeric float field.

    Parameters
    ----------
    value      : any   — the raw value
    field_name : str   — used in error messages
    min_val    : float — minimum allowed value (inclusive)
    max_val    : float — maximum allowed value (inclusive), or None
    default    : float — returned when value is None / empty
    required   : bool  — if True, missing value is an error

    Returns
    -------
    (float_value, error_message)
    """
    if value is None or str(value).strip() == '':
        if required:
            return None, f"'{field_name}' is required but missing."
        return default, None

    try:
        f = float(value)
    except (ValueError, TypeError):
        return None, f"'{field_name}' must be a number. Got: '{value}'"

    if f < min_val:
        return None, (f"'{field_name}' must be >= {min_val}. Got: {f}")
    if max_val is not None and f > max_val:
        return None, (f"'{field_name}' must be <= {max_val}. Got: {f}")

    return f, None



# Section 3: Distance Estimator

def estimate_distance(origin, destination):
    """
    Estimates the route distance (in km) between two city locations.
    Uses a symmetric lookup table; returns a default if the pair is unknown.

    Parameters
    ----------
    origin      : str — normalised start location name
    destination : str — normalised destination name

    Returns
    -------
    float — estimated distance in km
    """
    if origin == destination:
        return 0.0

    key     = (origin, destination)
    key_rev = (destination, origin)

    if key in DISTANCE_TABLE:
        return DISTANCE_TABLE[key]
    if key_rev in DISTANCE_TABLE:
        return DISTANCE_TABLE[key_rev]

    # Fallback: average distance for unknown pairs
    return 6.0



# Section 4: ANN Feature Vector Builder

def build_ann_feature_vector(processed_request):
    """
    Prepares the 6-element normalised feature vector for the ANN module.

    Feature order (must match ann_priority_module.py):
        [0] vehicle_type_encoded  — 0.0=civilian, 1.0=emergency
        [1] severity_encoded      — 0.0 to 1.0
        [2] time_sensitivity      — 0.0 or 1.0
        [3] traffic_density       — 0.0 / 0.5 / 1.0
        [4] distance_normalised   — distance / MAX_DISTANCE_KM
        [5] priority_claim        — 0.0 or 1.0

    Parameters
    ----------
    processed_request : dict — output of InputPreprocessor.process()

    Returns
    -------
    list of 6 floats — all values in [0.0, 1.0]
    """
    vtype    = processed_request.get('vehicle_class', 'civilian')
    severity = processed_request.get('incident_severity', 'none')
    time_s   = processed_request.get('time_sensitivity', False)
    density  = processed_request.get('traffic_density', 'low')
    distance = processed_request.get('estimated_distance_km', 6.0)
    p_claim  = processed_request.get('priority_claim', False)

    return [
        VEHICLE_TYPE_MAP.get(vtype, 0.0),
        SEVERITY_MAP.get(severity, 0.0),
        1.0 if time_s else 0.0,
        DENSITY_MAP.get(density, 0.0),
        min(distance, MAX_DISTANCE_KM) / MAX_DISTANCE_KM,
        1.0 if p_claim else 0.0,
    ]



# Section 5: Input & Preprocessing Module

class InputPreprocessor:
    """
    MODULE 1 — Input & Preprocessing

    Validates, normalises, and standardises a raw traffic request dict.
    Returns a clean internal request object ready for routing and AI modules.

    All inputs are expected as Python dicts with string/bool/numeric values.
    No NLP is used. Unknown or invalid fields produce clear error messages.
    """

    def process(self, raw_input):
        """
        Main entry point. Validates and normalises all fields, estimates
        distance, and builds the ANN feature vector.

        Parameters
        ----------
        raw_input : dict — the raw request from a user or operator

        Returns
        -------
        dict with two top-level keys:
            'valid'   : bool — True if processing succeeded
            'errors'  : list of str — validation error messages
            'request' : dict — the standardised internal request object
                        (None if validation failed)
        """
        errors  = []
        request = {}

        # Required fields 

        # request_id
        val, err = _validate_string_field(
            raw_input.get('request_id'), 'request_id', required=True)
        if err:
            errors.append(err)
        else:
            request['request_id'] = val

        # vehicle_id
        val, err = _validate_string_field(
            raw_input.get('vehicle_id'), 'vehicle_id', required=True)
        if err:
            errors.append(err)
        else:
            request['vehicle_id'] = val

        # vehicle_type
        val, err = _validate_string_field(
            raw_input.get('vehicle_type'), 'vehicle_type',
            allowed=ALL_VEHICLE_TYPES, required=True)
        if err:
            errors.append(err)
        else:
            request['vehicle_type']  = val
            request['vehicle_class'] = (
                'emergency' if val in EMERGENCY_VEHICLE_TYPES else 'civilian'
            )

        # request_category
        val, err = _validate_string_field(
            raw_input.get('request_category'), 'request_category',
            allowed=set(PIPELINE_MAP.keys()), required=True)
        if err:
            errors.append(err)
        else:
            request['request_category'] = val

        # current_location
        val, err = _validate_string_field(
            raw_input.get('current_location'), 'current_location',
            allowed=VALID_LOCATIONS, required=True)
        if err:
            errors.append(err)
        else:
            request['current_location'] = val

        # destination
        val, err = _validate_string_field(
            raw_input.get('destination'), 'destination',
            allowed=VALID_LOCATIONS, required=True)
        if err:
            errors.append(err)
        else:
            request['destination'] = val

        # Optional fields 

        # incident_severity
        val, err = _validate_string_field(
            raw_input.get('incident_severity', 'none'), 'incident_severity',
            allowed=VALID_SEVERITIES, required=False)
        if err:
            errors.append(err)
        else:
            request['incident_severity'] = val or 'none'

        # time_sensitivity
        val, err = _validate_bool_field(
            raw_input.get('time_sensitivity', False), 'time_sensitivity')
        if err:
            errors.append(err)
        else:
            request['time_sensitivity'] = val

        # traffic_density
        val, err = _validate_string_field(
            raw_input.get('traffic_density', 'low'), 'traffic_density',
            allowed=VALID_TRAFFIC_DENSITIES, required=False)
        if err:
            errors.append(err)
        else:
            request['traffic_density'] = val or 'low'

        # priority_claim
        val, err = _validate_bool_field(
            raw_input.get('priority_claim', False), 'priority_claim')
        if err:
            errors.append(err)
        else:
            request['priority_claim'] = val

        # control_zone (defaults to current_location)
        raw_zone = raw_input.get('control_zone',
                                 raw_input.get('current_location', ''))
        val, err = _validate_string_field(
            raw_zone, 'control_zone',
            allowed=VALID_LOCATIONS, required=False)
        if err:
            errors.append(err)
        else:
            request['control_zone'] = val or request.get('current_location')

        # requested_action
        val, err = _validate_string_field(
            raw_input.get('requested_action', 'SignalOverride'),
            'requested_action',
            allowed={'SignalOverride', 'EmergencyRoute', 'LaneControl'},
            required=False)
        if err:
            errors.append(err)
        else:
            request['requested_action'] = val or 'SignalOverride'

        # description_note (free text, no validation)
        request['description_note'] = str(
            raw_input.get('description_note', '')).strip()

        # Derived fields 

        if 'current_location' in request and 'destination' in request:
            dist = estimate_distance(request['current_location'],
                                     request['destination'])
            request['estimated_distance_km'] = dist
        else:
            request['estimated_distance_km'] = 6.0

        # ANN feature vector (only built if no fatal errors so far)
        if not errors:
            request['ann_features'] = build_ann_feature_vector(request)
        else:
            request['ann_features'] = []

        # Result 
        if errors:
            return {'valid': False, 'errors': errors, 'request': None}

        return {'valid': True, 'errors': [], 'request': request}



# Section 6: Request Router

class RequestRouter:
    """
    MODULE 2 — Request Router

    Determines which AI modules should be activated for a given
    standardised request. Returns a pipeline descriptor dict.

    The router enforces module sequencing — it never calls modules
    out of order or includes modules not needed for the request type.
    """

    def route(self, processed_request):
        """
        Maps a standardised request to its processing pipeline.

        Parameters
        ----------
        processed_request : dict — output of InputPreprocessor.process()
                            (the inner 'request' dict, not the wrapper)

        Returns
        -------
        dict with:
            request_category : str  — the category that was routed
            pipeline_label   : str  — human-readable pipeline name
            modules          : list — ordered module names to execute
            needs_ann        : bool
            needs_kb         : bool
            needs_csp        : bool
            needs_search     : bool
            use_weighted     : bool — True for emergency routes (use A*/UCS)
            algorithm        : str  — 'BFS' | 'UCS' | 'A*'
            error            : str | None
        """
        category = processed_request.get('request_category', '')

        if category not in PIPELINE_MAP:
            return {
                'request_category': category,
                'pipeline_label'  : 'Unknown',
                'modules'         : [],
                'needs_ann'       : False,
                'needs_kb'        : False,
                'needs_csp'       : False,
                'needs_search'    : False,
                'use_weighted'    : False,
                'algorithm'       : 'BFS',
                'error': (f"Unknown request_category '{category}'. "
                          f"Valid: {list(PIPELINE_MAP.keys())}")
            }

        pipeline = PIPELINE_MAP[category]

        # Determine search algorithm based on request type
        is_emergency = category in ('Emergency_Response_Request',
                                    'Integrated_City_Service_Request')

        algorithm    = 'A*'  if is_emergency else (
                       'UCS' if category == 'Control_Allocation_Request'
                       else 'BFS')
        use_weighted = algorithm in ('A*', 'UCS')

        return {
            'request_category': category,
            'pipeline_label'  : pipeline['label'],
            'modules'         : list(pipeline['modules']),
            'needs_ann'       : pipeline['needs_ann'],
            'needs_kb'        : pipeline['needs_kb'],
            'needs_csp'       : pipeline['needs_csp'],
            'needs_search'    : pipeline['needs_search'],
            'use_weighted'    : use_weighted,
            'algorithm'       : algorithm,
            'error'           : None,
        }



# Section 7: Interactive Console Input

class InteractiveInput:
    """
    Collects a traffic request from the user via interactive console prompts.
    Loops on invalid input until a valid value is entered.
    All collected data is passed through InputPreprocessor before returning.
    """

    def _prompt(self, prompt_text, allowed=None, default=None,
                is_bool=False, is_float=False):
        """
        Displays a prompt and collects validated input from the user.

        Parameters
        ----------
        prompt_text : str  — message shown to the user
        allowed     : list — if given, only these values are accepted
        default     : any  — returned on empty input
        is_bool     : bool — if True, accept yes/no/true/false/1/0
        is_float    : bool — if True, accept numeric float input

        Returns
        -------
        str | bool | float — validated user input
        """
        import shutil
        W = shutil.get_terminal_size(fallback=(120, 40)).columns - 2

        def wrap_options(opts, indent=4):
            """Print options in rows that fit terminal width."""
            pad    = ' ' * indent
            avail  = W - indent
            line   = ''
            for opt in sorted(opts):
                token = opt + '  '
                if len(line) + len(token) > avail and line:
                    print(f"{pad}{line.rstrip()}")
                    line = token
                else:
                    line += token
            if line.strip():
                print(f"{pad}{line.rstrip()}")

        while True:
            print()
            print('─' * W)
            print(f"  {prompt_text}")
            if allowed:
                print(f"  Options:")
                wrap_options(allowed, indent=4)
            if default is not None:
                print(f"  [default: {default}]")

            raw = input("  > ").strip()
            print('─' * W)

            if raw == '' and default is not None:
                return default

            if is_bool:
                val, err = _validate_bool_field(raw, 'input')
                if err:
                    print(f"  ✗ {err}")
                    continue
                return val

            if is_float:
                val, err = _validate_float_field(raw, 'input', min_val=0.0)
                if err:
                    print(f"  ✗ {err}")
                    continue
                return val

            if allowed:
                matched = next((a for a in allowed
                                if a.lower() == raw.lower()), None)
                if not matched:
                    print(f"  ✗ '{raw}' is not a valid option.")
                    continue
                return matched

            if raw == '':
                print("  ✗ This field cannot be empty.")
                continue

            return raw

    def collect(self):
        """
        Guides the user through entering all request fields interactively.
        Validates each field as it is entered.

        Returns
        -------
        dict — the validated 'request' dict from InputPreprocessor,
               or None if validation fails after collection
        """
        import shutil
        W = shutil.get_terminal_size(fallback=(120, 40)).columns - 2
        print()
        print("=" * W)
        print(f"  SMART CITY TRAFFIC SYSTEM  --  New Request Entry")
        print("=" * W)

        raw = {}

        raw['request_id']  = self._prompt("Enter Request ID (e.g. REQ-001)")
        raw['vehicle_id']  = self._prompt("Enter Vehicle ID (e.g. AMB-01)")

        raw['vehicle_type'] = self._prompt(
            "Enter Vehicle Type",
            allowed=sorted(ALL_VEHICLE_TYPES))

        raw['request_category'] = self._prompt(
            "Enter Request Category",
            allowed=sorted(PIPELINE_MAP.keys()))

        raw['current_location'] = self._prompt(
            "Enter Current Location",
            allowed=sorted(VALID_LOCATIONS))

        raw['destination'] = self._prompt(
            "Enter Destination",
            allowed=sorted(VALID_LOCATIONS))

        raw['incident_severity'] = self._prompt(
            "Enter Incident Severity",
            allowed=sorted(VALID_SEVERITIES),
            default='none')

        raw['time_sensitivity'] = self._prompt(
            "Is this time-sensitive? (yes/no)",
            is_bool=True, default=False)

        raw['traffic_density'] = self._prompt(
            "Enter Traffic Density",
            allowed=sorted(VALID_TRAFFIC_DENSITIES),
            default='low')

        raw['priority_claim'] = self._prompt(
            "Does the vehicle claim priority? (yes/no)",
            is_bool=True, default=False)

        raw['control_zone'] = self._prompt(
            "Enter Control Zone (or press Enter to use current location)",
            allowed=sorted(VALID_LOCATIONS),
            default=raw['current_location'])

        raw['description_note'] = self._prompt(
            "Enter a description note (optional, press Enter to skip)",
            default='')

        preprocessor = InputPreprocessor()
        result = preprocessor.process(raw)

        if not result['valid']:
            print(f"\n  {'=' * 60}")
            print("  ✗  INPUT VALIDATION FAILED")
            print(f"  {'=' * 60}")
            for err in result['errors']:
                print(f"    - {err}")
            return None

        print(f"\n  ✓  Request validated successfully. Proceeding...\n")
        return result['request']



# Section 8: Pretty Printers

def print_processed_request(result):
    """
    Prints the output of InputPreprocessor.process() in a readable format.

    Parameters
    ----------
    result : dict — returned by InputPreprocessor.process()
    """
    print("\n" + "=" * 60)
    print(" INPUT & PREPROCESSING — RESULT")
    print("=" * 60)

    if not result['valid']:
        print("  ✗ VALIDATION FAILED")
        for err in result['errors']:
            print(f"    - {err}")
        return

    req = result['request']
    print("  ✓ VALID REQUEST\n")
    print(f"  {'Field':<25} {'Value'}")
    print("  " + "-" * 50)

    fields = [
        ('request_id',           req.get('request_id')),
        ('vehicle_id',           req.get('vehicle_id')),
        ('vehicle_type',         req.get('vehicle_type')),
        ('vehicle_class',        req.get('vehicle_class')),
        ('request_category',     req.get('request_category')),
        ('current_location',     req.get('current_location')),
        ('destination',          req.get('destination')),
        ('incident_severity',    req.get('incident_severity')),
        ('time_sensitivity',     req.get('time_sensitivity')),
        ('traffic_density',      req.get('traffic_density')),
        ('priority_claim',       req.get('priority_claim')),
        ('control_zone',         req.get('control_zone')),
        ('requested_action',     req.get('requested_action')),
        ('estimated_distance_km',f"{req.get('estimated_distance_km', 0):.1f} km"),
        ('description_note',     req.get('description_note') or '(none)'),
    ]
    for name, value in fields:
        print(f"  {name:<25} {value}")

    ann = req.get('ann_features', [])
    if ann:
        labels = ['vehicle_type', 'severity', 'time_sens',
                  'density', 'distance', 'priority_claim']
        ann_str = ', '.join(f"{l}={v:.2f}" for l, v in zip(labels, ann))
        print(f"\n  ANN Feature Vector:\n    [{ann_str}]")

    print("=" * 60)


def print_pipeline(pipeline):
    """
    Prints the routing decision from RequestRouter.route().

    Parameters
    ----------
    pipeline : dict — returned by RequestRouter.route()
    """
    print("\n" + "=" * 60)
    print(" REQUEST ROUTER — PIPELINE DECISION")
    print("=" * 60)

    if pipeline.get('error'):
        print(f"  ✗ ROUTING ERROR: {pipeline['error']}")
        return

    print(f"  Category      : {pipeline['request_category']}")
    print(f"  Pipeline      : {pipeline['pipeline_label']}")
    print(f"  Module Order  : {' → '.join(pipeline['modules'])}")
    print(f"  Algorithm     : {pipeline['algorithm']}")
    print(f"  Weighted Graph: {'Yes' if pipeline['use_weighted'] else 'No'}")
    print(f"\n  Module Flags:")
    print(f"    ANN         : {'ON' if pipeline['needs_ann']    else 'off'}")
    print(f"    Logic / KB  : {'ON' if pipeline['needs_kb']     else 'off'}")
    print(f"    CSP         : {'ON' if pipeline['needs_csp']    else 'off'}")
    print(f"    Search      : {'ON' if pipeline['needs_search'] else 'off'}")
    print("=" * 60)



# Section 9: Demo / Test

def run_demo():
    """
    Demonstrates the Input & Preprocessing and Request Router modules
    with five test cases covering all request categories and edge cases.
    """
    preprocessor = InputPreprocessor()
    router       = RequestRouter()

    print("\n" + "=" * 60)
    print(" INPUT & PREPROCESSING + ROUTER — DEMO")
    print("=" * 60)

    test_cases = [
        {
            'label': "Test 1: Ambulance emergency — Integrated City Service",
            'raw': {
                'request_id'      : 'REQ-001',
                'vehicle_id'      : 'AMB-01',
                'vehicle_type'    : 'ambulance',
                'request_category': 'Integrated_City_Service_Request',
                'current_location': 'Central_Junction',
                'destination'     : 'City_Hospital',
                'incident_severity': 'high',
                'time_sensitivity': True,
                'traffic_density' : 'high',
                'priority_claim'  : True,
                'control_zone'    : 'Central_Junction',
                'requested_action': 'SignalOverride',
                'description_note': 'Cardiac arrest patient, critical condition',
            }
        },
        {
            'label': "Test 2: Civilian car — Standard Route Request",
            'raw': {
                'request_id'      : 'REQ-002',
                'vehicle_id'      : 'CAR-55',
                'vehicle_type'    : 'car',
                'request_category': 'Route_Request',
                'current_location': 'South_Residential',
                'destination'     : 'East_Market',
                'incident_severity': 'none',
                'time_sensitivity': False,
                'traffic_density' : 'medium',
                'priority_claim'  : False,
            }
        },
        {
            'label': "Test 3: Police car — Policy Check",
            'raw': {
                'request_id'      : 'REQ-003',
                'vehicle_id'      : 'POL-07',
                'vehicle_type'    : 'police_car',
                'request_category': 'Policy_Check',
                'current_location': 'Police_HQ',
                'destination'     : 'City_Hospital',
                'incident_severity': 'medium',
                'time_sensitivity': True,
                'requested_action': 'SignalOverride',
                'priority_claim'  : True,
            }
        },
        {
            'label': "Test 4: Fire truck — Control Allocation Request",
            'raw': {
                'request_id'      : 'REQ-004',
                'vehicle_id'      : 'FIRE-02',
                'vehicle_type'    : 'fire_truck',
                'request_category': 'Control_Allocation_Request',
                'current_location': 'North_Station',
                'destination'     : 'Industrial_Zone',
                'incident_severity': 'high',
                'time_sensitivity': True,
                'traffic_density' : 'high',
                'control_zone'    : 'North_Station',
                'priority_claim'  : True,
            }
        },
        {
            'label': "Test 5: Invalid request — error handling",
            'raw': {
                'request_id'      : '',
                'vehicle_id'      : 'VEH-X',
                'vehicle_type'    : 'hovercraft',            # invalid
                'request_category': 'Teleport_Request',       # invalid
                'current_location': 'Moon_Base',              # invalid
                'destination'     : 'City_Hospital',
                'incident_severity': 'catastrophic',           # invalid
                'time_sensitivity': 'maybe',                   # invalid bool
            }
        },
    ]

    for case in test_cases:
        print(f"\n>>> {case['label']}")
        result = preprocessor.process(case['raw'])
        print_processed_request(result)

        if result['valid']:
            pipeline = router.route(result['request'])
            print_pipeline(pipeline)



if __name__ == "__main__":
    run_demo()