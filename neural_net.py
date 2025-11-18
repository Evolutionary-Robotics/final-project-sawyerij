import numpy as np

### Activation Functions ###

# Simple step function
def step(x):
    return x > 0

# More useful sigmoid function
def sigmoid(x):
    return 1/(1 + np.exp(-x))

def inv_sigmoid(x):
    return np.log(x / (1-x))


class Perceptron():
    def __init__(self, inputs, activation='sigmoid'):
        self.W = np.random.uniform(-1, 1, size=(inputs,))
        self.bias = np.random.uniform(-1, 1)
        self.activation = activation

    def forward(self, In):
        y = np.dot(In, self.W) + self.bias
        if self.activation == 'sigmoid':
            return 1.0 / (1.0 + np.exp(-y))
        if self.activation == 'tanh':
            return np.tanh(y)
        if self.activation == 'linear':
            return y
        raise ValueError("Unsupported activation")

class fnn():
    def __init__(self, units_per_layer):
        """ Create Feedforward Neural Network based on specifications
        units_per_layer: (list, len>=2) Number of neurons in each layer including input, hidden and output
        """
        self.units_per_layer = units_per_layer
        self.num_layers = len(units_per_layer)

        # lambdas for supported activation functions
        self.activation_funcs = {
            0: lambda x: 1 / (1 + np.exp(-x)),              # sigmoid
            1: lambda x: 2 / (1 + np.exp(-2 * x)) - 1,      # tanh
            2: lambda x: np.maximum(0, x),                  # relu
            3: lambda x: x,                                 # linear
            4: lambda x: np.exp(-x**2)                      # gaussian
        }

        self.weightrange = 10
        self.biasrange = 10

    def set_weights(self, params):
        """Set the weights, biases, and activation functions of the neural network."""
        self.weights = []
        self.biases = []
        self.activation = []

        start = 0

        # --- Weights ---
        for l in range(self.num_layers - 1):
            end = start + self.units_per_layer[l] * self.units_per_layer[l + 1]
            if end > len(params):
                raise ValueError(f"Not enough parameters for weights of layer {l}. Needed {end}, got {len(params)}.")
            w = params[start:end].reshape(self.units_per_layer[l], self.units_per_layer[l + 1]) * self.weightrange
            self.weights.append(w)
            start = end

        # --- Biases ---
        for l in range(self.num_layers - 1):
            end = start + self.units_per_layer[l + 1]
            if end > len(params):
                raise ValueError(f"Not enough parameters for biases of layer {l}. Needed {end}, got {len(params)}.")
            b = params[start:end].reshape(1, self.units_per_layer[l + 1]) * self.biasrange
            self.biases.append(b)
            start = end

        # --- Activation functions ---
        for l in range(self.num_layers - 1):
            actfunc = 0  # Replace with argmax logic later
            self.activation.append(self.activation_funcs[actfunc])

    def forward(self, inputs):
        """ Forward propagate the given inputs through the network """
        states = np.asarray(inputs)
        for l in np.arange(self.num_layers - 1):
            if states.ndim == 1:
                states = np.float64([states])
            states = self.activation[l](np.matmul(states, self.weights[l]) + self.biases[l])
        return states

class ctrnn():
    def __init__(self, size, inputsize, outputsize):
        self.Size = size                        # number of neurons in the network
        self.InputSize = inputsize
        self.OutputSize = outputsize
        self.Voltage = np.zeros(size)           # neuron activation vector
        self.TimeConstants = np.ones(size)       # time-constant vector
        self.Biases = np.zeros(size)              # bias vector
        self.Weights = np.zeros((size, size))     # weight matrix
        self.SensorWeights = np.zeros((inputsize, size))          # neuron output vector
        self.MotorWeights = np.zeros((size, outputsize))            # neuron output vector
        self.Output = np.zeros(size)            # neuron output vector
        self.Input = np.zeros(size)             # neuron output vector

    def randomizeParameters(self):
        self.Weights = np.random.uniform(-10, 10, size=(self.Size, self.Size))
        self.SensorWeights = np.random.uniform(-10, 10, size=(self.Size))
        self.MotorWeights = np.random.uniform(-10, 10, size=(self.Size))
        self.Biases = np.random.uniform(-10, 10, size=(self.Size))
        self.TimeConstants = np.random.uniform(0.1, 5.0, size=(self.Size))
        self.invTimeConstants = 1.0/self.TimeConstants

    def setParameters(self, genotype, WeightRange, BiasRange, TimeConstMin, TimeConstMax):
        k = 0
        for i in range(self.Size):
            for j in range(self.Size):                          # XXX
                self.Weights[i][j] = genotype[k]*WeightRange    # XXX
                k += 1
        for i in range(self.InputSize):
            for j in range(self.Size):
                self.SensorWeights[i][j] = genotype[k]*WeightRange
                k += 1
        for i in range(self.Size):
            for j in range(self.OutputSize):
                self.MotorWeights[i][j] = genotype[k]*WeightRange
                k += 1
        for i in range(self.Size):
            self.Biases[i] = genotype[k]*BiasRange
            k += 1
        for i in range(self.Size):
            self.TimeConstants[i] = ((genotype[k] + 1)/2)*(TimeConstMax-TimeConstMin) + TimeConstMin
            k += 1
        self.invTimeConstants = 1.0/self.TimeConstants

    def initializeState(self, v):
        self.Voltage = v
        self.Output = sigmoid(self.Voltage+self.Biases)

    def initializeOutput(self, o):
        self.Output = o
        self.Voltage = inv_sigmoid(o) - self.Biases

    def step(self, dt, i):
        self.Input = np.dot(self.SensorWeights.T, i)
        netinput = self.Input + np.dot(self.Weights.T, self.Output)
        self.Voltage += dt * (self.invTimeConstants*(-self.Voltage+netinput))
        self.Output = sigmoid(self.Voltage+self.Biases)

    def out(self):
        return sigmoid(np.dot(self.MotorWeights.T, self.Output))

    def save(self, filename):
        np.savez(filename, size=self.Size, weights=self.Weights, sensorweights=self.SensorWeights, motorweights=self.MotorWeights, biases=self.Biases, timeconstants=self.TimeConstants)

    def load(self, filename):
        params = np.load(filename)
        self.Size = params['size']
        self.Weights = params['weights']
        self.SensorWeights = params['sensorweights']
        self.MotorWeights = params['motorweights']
        self.Biases = params['biases']
        self.TimeConstants = params['timeconstants']
        self.invTimeConstants = 1.0/self.TimeConstants
