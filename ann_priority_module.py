"""
=============================================================================
AL-2002 - Artificial Intelligence Lab | Final Project
Smart City Traffic & Emergency Response AI System
=============================================================================
Module      : ANN Priority Module (Module 3)
File        : ann_priority_module.py
Description : Implements two Artificial Neural Networks from scratch using
              only Python (no ML libraries). 
              
              1. Binary Classifier  - Predicts whether a request is URGENT (1)
                                      or NON-URGENT (0).
              2. Multiclass MLP     - Predicts priority level: Low / Normal /
                                      High / Critical.

              Both networks use manually prepared training data that covers
              a range of vehicle types, severities, and traffic conditions.
              
              Features used (6 inputs):
                - vehicle_type      (0 = civilian, 1 = emergency)
                - severity          (0=none, 1=low, 2=medium, 3=high)
                - time_sensitivity  (0 = not sensitive, 1 = time sensitive)
                - traffic_density   (0=low, 1=medium, 2=high)
                - distance          (estimated route distance, normalised)
                - priority_claim    (0 = no claim, 1 = claim made)

Usage       : Run this file directly for a demo, or import and call
              predict_binary(features) / predict_priority(features).
=============================================================================
"""

import math
import random




# Section 1: Math Utilities

def sigmoid(x):
    """
    Sigmoid activation function.
    Squashes any real value into the range (0, 1).
    Used in the binary classifier output layer.
    """
    # Clip to avoid math overflow on very large/small values
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))


def sigmoid_derivative(output):
    """
    Derivative of sigmoid, given the already-computed sigmoid output.
    Used during backpropagation to compute gradients.
    """
    return output * (1.0 - output)


def relu(x):
    """
    ReLU activation function.
    Returns x if positive, else 0. Used in hidden layers.
    """
    return max(0.0, x)


def relu_derivative(x):
    """
    Derivative of ReLU.
    Returns 1 if x > 0, else 0.
    """
    return 1.0 if x > 0 else 0.0


def softmax(values):
    """
    Softmax activation for multiclass output layer.
    Converts raw scores into a probability distribution summing to 1.
    """
    max_val = max(values)  # Numerical stability trick
    exps = [math.exp(v - max_val) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def dot_product(weights, inputs):
    """
    Computes the weighted sum of inputs: w1*x1 + w2*x2 + ... + bias.
    weights : list of floats [w1, w2, ..., wn, bias]
    inputs  : list of floats [x1, x2, ..., xn]
    """
    total = weights[-1]    # Start with bias
    for w, x in zip(weights[:-1], inputs):
        total += w * x
    return total


def normalize_features(raw):
    """
    Normalises a raw feature dictionary into a list of floats in [0, 1].

    Parameters
    ----------
    raw : dict with keys:
        vehicle_type    : 'emergency' or 'civilian'
        severity        : 'none' | 'low' | 'medium' | 'high'
        time_sensitivity: True / False
        traffic_density : 'low' | 'medium' | 'high'
        distance        : float (raw km value, capped at 20 km)
        priority_claim  : True / False

    Returns
    -------
    list of 6 floats, each in [0.0, 1.0]
    """
    vehicle_map   = {'civilian': 0.0, 'emergency': 1.0}
    severity_map  = {'none': 0.0, 'low': 0.33, 'medium': 0.67, 'high': 1.0}
    density_map   = {'low': 0.0, 'medium': 0.5, 'high': 1.0}

    v  = vehicle_map.get(raw.get('vehicle_type', 'civilian'), 0.0)
    s  = severity_map.get(raw.get('severity', 'none'), 0.0)
    t  = 1.0 if raw.get('time_sensitivity', False) else 0.0
    d  = density_map.get(raw.get('traffic_density', 'low'), 0.0)
    di = min(raw.get('distance', 0.0), 20.0) / 20.0   # Normalise to [0,1]
    p  = 1.0 if raw.get('priority_claim', False) else 0.0

    return [v, s, t, d, di, p]





# Section 2: Training Data

def get_binary_training_data():
    """
    Returns labelled training samples for the binary urgency classifier.
    Each sample is ([features], label) where label 1 = urgent, 0 = not urgent.

    Features: [vehicle_type, severity, time_sensitivity,
               traffic_density, distance, priority_claim]
    All values are already normalised.
    """
    data = [
        # Emergency + high severity + time sensitive → urgent
        ([1.0, 1.0, 1.0, 1.0, 0.8, 1.0], 1),
        ([1.0, 1.0, 1.0, 0.5, 0.6, 1.0], 1),
        ([1.0, 0.67, 1.0, 1.0, 0.5, 1.0], 1),
        ([1.0, 1.0, 0.0, 1.0, 0.9, 1.0], 1),
        ([1.0, 0.67, 1.0, 0.5, 0.4, 0.0], 1),
        ([1.0, 1.0, 1.0, 0.0, 0.3, 1.0], 1),
        ([1.0, 0.33, 1.0, 1.0, 0.7, 1.0], 1),
        ([1.0, 1.0, 1.0, 1.0, 0.2, 0.0], 1),
        ([1.0, 0.67, 0.0, 0.5, 0.5, 1.0], 1),
        ([1.0, 1.0, 1.0, 0.5, 1.0, 1.0], 1),

        # Civilian + low severity → not urgent
        ([0.0, 0.0, 0.0, 0.0, 0.1, 0.0], 0),
        ([0.0, 0.33, 0.0, 0.5, 0.3, 0.0], 0),
        ([0.0, 0.0, 0.0, 1.0, 0.5, 0.0], 0),
        ([0.0, 0.33, 1.0, 0.5, 0.2, 0.0], 0),
        ([0.0, 0.0, 1.0, 0.0, 0.4, 0.0], 0),
        ([0.0, 0.67, 0.0, 0.5, 0.6, 0.0], 0),
        ([0.0, 0.33, 0.0, 1.0, 0.3, 0.0], 0),
        ([0.0, 0.0, 0.0, 0.5, 0.7, 0.0], 0),
        ([0.0, 0.67, 1.0, 0.0, 0.8, 0.0], 0),
        ([0.0, 0.33, 1.0, 1.0, 0.5, 0.0], 0),
    ]
    return data


def get_multiclass_training_data():
    """
    Returns labelled training samples for the multiclass priority MLP.
    Labels: 0=Low, 1=Normal, 2=High, 3=Critical

    Features: [vehicle_type, severity, time_sensitivity,
               traffic_density, distance, priority_claim]
    """
    data = [
        # Critical (3): emergency + high severity + time sensitive
        ([1.0, 1.0, 1.0, 1.0, 0.8, 1.0], 3),
        ([1.0, 1.0, 1.0, 0.5, 0.6, 1.0], 3),
        ([1.0, 1.0, 1.0, 0.0, 0.9, 1.0], 3),
        ([1.0, 0.67, 1.0, 1.0, 0.7, 1.0], 3),
        ([1.0, 1.0, 0.0, 1.0, 1.0, 1.0], 3),

        # High (2): emergency + medium severity or no time sensitivity
        ([1.0, 0.67, 1.0, 0.5, 0.5, 0.0], 2),
        ([1.0, 0.67, 0.0, 1.0, 0.4, 1.0], 2),
        ([1.0, 0.33, 1.0, 1.0, 0.6, 1.0], 2),
        ([1.0, 0.67, 1.0, 0.0, 0.3, 0.0], 2),
        ([1.0, 0.33, 0.0, 0.5, 0.5, 1.0], 2),

        # Normal (1): civilian + some sensitivity or medium density
        ([0.0, 0.33, 1.0, 0.5, 0.3, 0.0], 1),
        ([0.0, 0.67, 0.0, 0.5, 0.4, 0.0], 1),
        ([0.0, 0.33, 1.0, 1.0, 0.5, 0.0], 1),
        ([0.0, 0.67, 1.0, 0.5, 0.6, 0.0], 1),
        ([0.0, 0.33, 0.0, 1.0, 0.2, 0.0], 1),

        # Low (0): civilian + low severity + low density
        ([0.0, 0.0, 0.0, 0.0, 0.1, 0.0], 0),
        ([0.0, 0.0, 0.0, 0.5, 0.2, 0.0], 0),
        ([0.0, 0.0, 1.0, 0.0, 0.3, 0.0], 0),
        ([0.0, 0.33, 0.0, 0.0, 0.1, 0.0], 0),
        ([0.0, 0.0, 0.0, 0.0, 0.4, 0.0], 0),
    ]
    return data





# Section 3: Binary Classifier (Urgent / Not Urgent)

class BinaryClassifier:
    """
    A simple 3-layer MLP for binary urgency classification.
    Architecture: 6 inputs → 8 hidden (ReLU) → 1 output (Sigmoid)

    Trained using standard gradient descent with backpropagation.
    All weights and biases are stored as flat lists (no external libraries).
    """

    def __init__(self, learning_rate=0.1, epochs=3000):
        """
        Initialises the network with random weights.

        Parameters
        ----------
        learning_rate : float - step size for gradient updates
        epochs        : int   - number of full passes over training data
        """
        self.lr     = learning_rate
        self.epochs = epochs
        self.input_size  = 6
        self.hidden_size = 8
        self.output_size = 1

        random.seed(42)   # For reproducibility

        # Hidden layer weights: hidden_size rows, each has (input_size+1) values
        # Last value in each row is the bias
        self.w_hidden = [
            [random.uniform(-0.5, 0.5) for _ in range(self.input_size + 1)]
            for _ in range(self.hidden_size)
        ]

        # Output layer weights: 1 row with (hidden_size+1) values
        self.w_output = [
            [random.uniform(-0.5, 0.5) for _ in range(self.hidden_size + 1)]
        ]

    
    
    
    
    def forward(self, inputs):
        """
        Performs a forward pass through the network.

        Parameters
        ----------
        inputs : list of 6 floats (normalised feature vector)

        Returns
        -------
        hidden_outputs : list of 8 floats (hidden layer activations)
        output         : float in (0,1) — urgency probability
        """
        # Hidden layer: compute weighted sum then apply ReLU
        hidden_outputs = []
        for neuron_weights in self.w_hidden:
            z = dot_product(neuron_weights, inputs)
            hidden_outputs.append(relu(z))

        # Output layer: compute weighted sum then apply Sigmoid
        z_out = dot_product(self.w_output[0], hidden_outputs)
        output = sigmoid(z_out)

        return hidden_outputs, output

    
    
    
    
    def train(self, training_data):
        """
        Trains the binary classifier using backpropagation.

        Parameters
        ----------
        training_data : list of ([features], label) tuples
                        label is 0 or 1
        """
        print("  [Binary Classifier] Training started...")

        for epoch in range(self.epochs):
            total_loss = 0.0

            for features, label in training_data:
                target = float(label)

                # Forward pass
                hidden_out, output = self.forward(features)

                # Binary cross-entropy loss (for monitoring only)
                output_clipped = max(1e-9, min(1 - 1e-9, output))
                loss = -(target * math.log(output_clipped) +
                         (1 - target) * math.log(1 - output_clipped))
                total_loss += loss

                # Backward pass
                # Output layer error signal
                output_delta = (output - target) * sigmoid_derivative(output)

                # Hidden layer error signals
                hidden_deltas = []
                for i, hw in enumerate(self.w_hidden):
                    z = dot_product(hw, features)
                    error = self.w_output[0][i] * output_delta
                    hidden_deltas.append(error * relu_derivative(z))

                # Update output weights 
                for i in range(self.hidden_size):
                    self.w_output[0][i] -= self.lr * output_delta * hidden_out[i]
                self.w_output[0][-1] -= self.lr * output_delta  # bias

                # Update hidden weights
                for i in range(self.hidden_size):
                    for j in range(self.input_size):
                        self.w_hidden[i][j] -= self.lr * hidden_deltas[i] * features[j]
                    self.w_hidden[i][-1] -= self.lr * hidden_deltas[i]  # bias

            # Print loss every 500 epochs
            if (epoch + 1) % 500 == 0:
                avg_loss = total_loss / len(training_data)
                print(f"    Epoch {epoch + 1:4d} / {self.epochs} | Loss: {avg_loss:.4f}")

        print("  [Binary Classifier] Training complete.\n")

    
    
    
    
    
    
    def predict(self, features):
        """
        Predicts whether a request is urgent or not.

        Parameters
        ----------
        features : list of 6 normalised floats

        Returns
        -------
        label       : int  — 1 (Urgent) or 0 (Not Urgent)
        probability : float — confidence score in (0,1)
        """
        _, probability = self.forward(features)
        label = 1 if probability >= 0.5 else 0
        return label, probability








# Section 4: Multiclass MLP (Low / Normal / High / Critical)

class MulticlassMLP:
    """
    A 3-layer MLP for 4-class priority level prediction.
    Architecture: 6 inputs → 10 hidden (ReLU) → 4 outputs (Softmax)
    Labels: 0=Low, 1=Normal, 2=High, 3=Critical

    Trained using gradient descent with cross-entropy loss and backpropagation.
    """

    PRIORITY_LABELS = {0: 'Low', 1: 'Normal', 2: 'High', 3: 'Critical'}

    def __init__(self, learning_rate=0.05, epochs=4000):
        """
        Initialises the MLP with random weights.

        Parameters
        ----------
        learning_rate : float - gradient step size
        epochs        : int   - training iterations
        """
        self.lr          = learning_rate
        self.epochs      = epochs
        self.input_size  = 6
        self.hidden_size = 10
        self.output_size = 4

        random.seed(99)                            # For reproducibility

        # Hidden layer: 10 neurons, each with 7 weights (6 inputs + 1 bias)
        self.w_hidden = [
            [random.uniform(-0.5, 0.5) for _ in range(self.input_size + 1)]
            for _ in range(self.hidden_size)
        ]

        # Output layer: 4 neurons, each with 11 weights (10 hidden + 1 bias)
        self.w_output = [
            [random.uniform(-0.5, 0.5) for _ in range(self.hidden_size + 1)]
            for _ in range(self.output_size)
        ]

    
    
    
    
    def forward(self, inputs):
        """
        Performs a forward pass through the multiclass MLP.

        Parameters
        ----------
        inputs : list of 6 normalised floats

        Returns
        -------
        hidden_outputs : list of 10 floats (ReLU activations)
        probabilities  : list of 4 floats (Softmax, sums to 1.0)
        raw_outputs    : list of 4 floats (pre-softmax scores)
        """
        # Hidden layer
        hidden_outputs = []
        for neuron_weights in self.w_hidden:
            z = dot_product(neuron_weights, inputs)
            hidden_outputs.append(relu(z))

        # Output layer (raw scores before softmax)
        raw_outputs = []
        for neuron_weights in self.w_output:
            z = dot_product(neuron_weights, hidden_outputs)
            raw_outputs.append(z)

        probabilities = softmax(raw_outputs)
        return hidden_outputs, probabilities, raw_outputs

    
    
    
    
    
    def train(self, training_data):
        """
        Trains the multiclass MLP using backpropagation with softmax + 
        cross-entropy loss.

        Parameters
        ----------
        training_data : list of ([features], label) tuples
                        label is 0, 1, 2, or 3
        """
        print("  [Multiclass MLP] Training started...")

        for epoch in range(self.epochs):
            total_loss = 0.0

            for features, label in training_data:
                # One-hot encode the target label
                target = [1.0 if i == label else 0.0
                          for i in range(self.output_size)]

                # Forward pass
                hidden_out, probs, _ = self.forward(features)

                # Cross-entropy loss
                loss = -sum(t * math.log(max(p, 1e-9))
                            for t, p in zip(target, probs))
                total_loss += loss

                # Backward pass
                # Softmax + cross-entropy gradient: (predicted - target)
                output_deltas = [probs[i] - target[i]
                                 for i in range(self.output_size)]

                # Hidden layer error signals
                hidden_deltas = []
                for j in range(self.hidden_size):
                    error = sum(self.w_output[k][j] * output_deltas[k]
                                for k in range(self.output_size))
                    z = dot_product(self.w_hidden[j], features)
                    hidden_deltas.append(error * relu_derivative(z))

                #Update output weights
                for k in range(self.output_size):
                    for j in range(self.hidden_size):
                        self.w_output[k][j] -= (self.lr *
                                                output_deltas[k] *
                                                hidden_out[j])
                    self.w_output[k][-1] -= self.lr * output_deltas[k]  # bias

                # Update hidden weights 
                for j in range(self.hidden_size):
                    for i in range(self.input_size):
                        self.w_hidden[j][i] -= (self.lr *
                                                hidden_deltas[j] *
                                                features[i])
                    self.w_hidden[j][-1] -= self.lr * hidden_deltas[j]  # bias

            if (epoch + 1) % 500 == 0:
                avg_loss = total_loss / len(training_data)
                print(f"    Epoch {epoch + 1:4d} / {self.epochs} | Loss: {avg_loss:.4f}")

        print("  [Multiclass MLP] Training complete.\n")

    
    
    
    
    
    
    def predict(self, features):
        """
        Predicts the priority level for a traffic request.

        Parameters
        ----------
        features : list of 6 normalised floats

        Returns
        -------
        label_index  : int    — 0=Low, 1=Normal, 2=High, 3=Critical
        label_name   : str    — human-readable priority level
        probabilities: list   — confidence scores for all 4 classes
        """
        _, probabilities, _ = self.forward(features)
        label_index = probabilities.index(max(probabilities))
        label_name  = self.PRIORITY_LABELS[label_index]
        return label_index, label_name, probabilities







# Section 5: ANN Priority Module (Public Interface)

class ANNPriorityModule:
    """
    The main ANN Priority Module for the Smart City Traffic & Emergency
    Response AI System.

    Exposes two public methods:
        predict_binary(raw_features)    -> urgency classification
        predict_priority(raw_features)  -> 4-level priority classification

    Both networks are trained automatically during __init__ using the
    built-in training datasets.
    """

    def __init__(self):
        """
        Instantiates and trains both neural networks.
        Call this once at system startup.
        """
        print("=" * 60)
        print(" ANN PRIORITY MODULE — Initialising")
        print("=" * 60)

        # Initialise and train both classifiers
        self.binary_clf    = BinaryClassifier(learning_rate=0.1, epochs=3000)
        self.multiclass_mlp = MulticlassMLP(learning_rate=0.05, epochs=4000)

        binary_data     = get_binary_training_data()
        multiclass_data = get_multiclass_training_data()

        self.binary_clf.train(binary_data)
        self.multiclass_mlp.train(multiclass_data)

        print("=" * 60)
        print(" ANN PRIORITY MODULE — Ready")
        print("=" * 60 + "\n")

    
    
    
    
    
    def predict_binary(self, raw_features):
        """
        Classifies a request as urgent or not urgent.

        Parameters
        ----------
        raw_features : dict with keys:
            vehicle_type     : 'emergency' | 'civilian'
            severity         : 'none' | 'low' | 'medium' | 'high'
            time_sensitivity : True | False
            traffic_density  : 'low' | 'medium' | 'high'
            distance         : float (km)
            priority_claim   : True | False

        Returns
        -------
        dict with:
            urgent      : bool
            label       : 'Urgent' | 'Not Urgent'
            confidence  : float (0.0 – 1.0)
        """
        features = normalize_features(raw_features)
        label, probability = self.binary_clf.predict(features)

        return {
            'urgent'    : bool(label),
            'label'     : 'Urgent' if label == 1 else 'Not Urgent',
            'confidence': round(probability, 4)
        }

    
    
    
    
    
    
    
    def predict_priority(self, raw_features):
        """
        Classifies a request into one of four priority levels.

        Parameters
        ----------
        raw_features : dict (same structure as predict_binary)

        Returns
        -------
        dict with:
            priority_index : int  — 0=Low, 1=Normal, 2=High, 3=Critical
            priority_level : str  — 'Low' | 'Normal' | 'High' | 'Critical'
            confidence     : float — probability of the predicted class
            all_scores     : dict  — probabilities for all four classes
        """
        features = normalize_features(raw_features)
        idx, name, probs = self.multiclass_mlp.predict(features)

        labels = MulticlassMLP.PRIORITY_LABELS
        return {
            'priority_index': idx,
            'priority_level': name,
            'confidence'    : round(probs[idx], 4),
            'all_scores'    : {labels[i]: round(probs[i], 4)
                               for i in range(4)}
        }

    
    
    
    
    
    
    
    
    
    def evaluate_accuracy(self):
        """
        Evaluates both classifiers on their own training data and prints
        a simple accuracy report. Used for verification/testing.
        """
        print("\n--- Accuracy Report ---")

        # Binary accuracy
        binary_data = get_binary_training_data()
        correct = 0
        for features, label in binary_data:
            pred, _ = self.binary_clf.predict(features)
            if pred == label:
                correct += 1
        print(f"Binary Classifier Accuracy  : "
              f"{correct}/{len(binary_data)} = "
              f"{100*correct/len(binary_data):.1f}%")

        # Multiclass accuracy
        mc_data = get_multiclass_training_data()
        correct = 0
        for features, label in mc_data:
            idx, _, _ = self.multiclass_mlp.predict(features)
            if idx == label:
                correct += 1
        print(f"Multiclass MLP Accuracy     : "
              f"{correct}/{len(mc_data)} = "
              f"{100*correct/len(mc_data):.1f}%")
        print("-" * 25 + "\n")



# Section 6: Demo / Test

def run_demo():
    """
    Demonstrates the ANN Priority Module with several test requests.
    Covers: ambulance (critical), fire truck (high), civilian (normal/low).
    """

    # Initialise module (trains both networks)
    ann = ANNPriorityModule()

    # Evaluate on training data
    ann.evaluate_accuracy()

    # Test cases
    test_cases = [
        {
            'label': "Ambulance to hospital — high severity, time sensitive",
            'features': {
                'vehicle_type'    : 'emergency',
                'severity'        : 'high',
                'time_sensitivity': True,
                'traffic_density' : 'high',
                'distance'        : 8.0,
                'priority_claim'  : True
            }
        },
        {
            'label': "Fire truck — medium severity, less urgent",
            'features': {
                'vehicle_type'    : 'emergency',
                'severity'        : 'medium',
                'time_sensitivity': True,
                'traffic_density' : 'medium',
                'distance'        : 5.0,
                'priority_claim'  : True
            }
        },
        {
            'label': "Civilian commuter — morning traffic, no urgency",
            'features': {
                'vehicle_type'    : 'civilian',
                'severity'        : 'none',
                'time_sensitivity': False,
                'traffic_density' : 'medium',
                'distance'        : 3.0,
                'priority_claim'  : False
            }
        },
        {
            'label': "Civilian — low traffic, short distance",
            'features': {
                'vehicle_type'    : 'civilian',
                'severity'        : 'low',
                'time_sensitivity': False,
                'traffic_density' : 'low',
                'distance'        : 1.5,
                'priority_claim'  : False
            }
        },
    ]

    print("=" * 60)
    print(" TEST PREDICTIONS")
    print("=" * 60)

    for i, case in enumerate(test_cases, 1):
        print(f"\nTest {i}: {case['label']}")
        print("-" * 50)

        binary_result   = ann.predict_binary(case['features'])
        priority_result = ann.predict_priority(case['features'])

        print(f"  Binary Urgency  : {binary_result['label']} "
              f"(confidence: {binary_result['confidence']:.4f})")
        print(f"  Priority Level  : {priority_result['priority_level']} "
              f"(confidence: {priority_result['confidence']:.4f})")
        print(f"  All Scores      : {priority_result['all_scores']}")

    print("\n" + "=" * 60)
    print(" ANN Priority Module demo complete.")
    print("=" * 60)



if __name__ == "__main__":
    run_demo()
