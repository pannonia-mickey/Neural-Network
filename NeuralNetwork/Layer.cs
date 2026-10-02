using System;

namespace NeuralNetwork
{
    public class Layer
    {
        public int NumberOfInputs { get { return _weights.Columns; } }
        public int NumberOfOutputs { get { return _weights.Rows; } }

        private Matrix _weights;
        private Matrix _bias;
        private Layer _next;

        private readonly ActivationType _activationType;
        private readonly IActivation _activation;
        private Matrix _inputCache;
        private Matrix _preActivationCache;
        private Matrix _outputCache;
        private Matrix _dWeights;
        private Matrix _dBias;
        private Matrix _dropoutMask;
        private IOptimizer _optimizer;

        public Layer(int numberOfInputs, ActivationType activationType, int numberOfOutputs)
        {
            if (numberOfInputs <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(numberOfInputs), numberOfInputs, "Number of inputs must be positive.");
            }
            if (numberOfOutputs <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(numberOfOutputs), numberOfOutputs, "Number of outputs must be positive.");
            }

            _weights = Matrix.Create(numberOfOutputs, numberOfInputs);
            _bias = Matrix.Create(numberOfOutputs, 1);
            _activationType = activationType;
            _activation = ActivationFactory.Get(activationType);
            _optimizer = OptimizerFactory.Get(OptimizerType.SGD, numberOfInputs, numberOfOutputs);
            _next = null;

            _dWeights = Matrix.Create(numberOfOutputs, numberOfInputs).Initialize(Initializer.Zero);
            _dBias = Matrix.Create(numberOfOutputs, 1).Initialize(Initializer.Zero);

            Initialize();
        }

        public Layer AddLayer(ActivationType activationType, int numberOfOutputs)
        {
            if (_next != null)
            {
                _next.AddLayer(activationType, numberOfOutputs);
            }
            else
            {
                _next = new Layer(NumberOfOutputs, activationType, numberOfOutputs);
            }

            return this;
        }

        // Used by Clone and the deserialization
        protected internal Layer(Matrix weights, Matrix bias, ActivationType activationType, IOptimizer optimizer, Layer next)
        {
            _weights = weights;
            _bias = bias;
            _activationType = activationType;
            _activation = ActivationFactory.Get(activationType);
            _optimizer = optimizer;
            _next = next;

            _dWeights = Matrix.Create(_weights.Rows, _weights.Columns).Initialize(Initializer.Zero);
            _dBias = Matrix.Create(_bias.Rows, _bias.Columns).Initialize(Initializer.Zero);
        }

        public Layer Clone()
        {
            Layer next = null;
            if (_next != null)
            {
                next = _next.Clone();
            }
            return new Layer(_weights.Clone(), _bias.Clone(), _activationType, _optimizer.Clone(), next);
        }

        private void Initialize()
        {
            if (_activation is SigmoidActivation || _activation is SoftmaxActivation || _activation is TanHActivation)
            {
                _weights.Initialize(() => Initializer.GrolotNormal(NumberOfInputs, NumberOfOutputs));
            }
            else
            {
                _weights.Initialize(() => Initializer.HeEtAlUniform(NumberOfInputs));
            }
            _bias.Initialize(Initializer.Zero);
        }

        public void SetOptimizer(OptimizerType optimizerType, double? learningRate = null)
        {
            _optimizer = OptimizerFactory.Get(optimizerType, NumberOfInputs, NumberOfOutputs, learningRate);
            if (_next != null)
            {
                _next.SetOptimizer(optimizerType, learningRate);
            }
        }

        public void ResetOptimizer()
        {
            _optimizer.Reset();
            if (_next != null)
            {
                _next.ResetOptimizer();
            }
        }

        // dropout is the probability of dropping a node (0 <= dropout < 1)
        public Matrix Forward(Matrix inputs, double dropout = 0.0)
        {
            if (dropout < 0.0 || dropout >= 1.0)
            {
                throw new ArgumentOutOfRangeException(nameof(dropout), dropout, "Dropout must be in the range [0, 1).");
            }

            _inputCache = inputs;
            _preActivationCache = Matrix.Dot(_weights, inputs) + _bias;
            _outputCache = _activation.Function(_preActivationCache);

            if (_next != null)
            {
                // Dropout some nodes only if the layer is not the output layer.
                // The output cache keeps the unmasked activations for the gradient.

                Matrix outputs = _outputCache;

                if (dropout > 0.0)
                {
                    // Inverted dropout: kept nodes are scaled so the expected output is unchanged
                    _dropoutMask = Matrix.Create(NumberOfOutputs, 1);
                    _dropoutMask.Initialize(() => RandomGen.NextDouble() < dropout ? 0.0 : (1.0 / (1.0 - dropout)));
                    outputs = _outputCache * _dropoutMask;
                }
                else
                {
                    _dropoutMask = null;
                }

                return _next.Forward(outputs, dropout);
            }

            return _outputCache;
        }

        internal IActivation OutputActivation
        {
            get { return _next != null ? _next.OutputActivation : _activation; }
        }

        // For the serialization
        internal ActivationType ActivationType { get { return _activationType; } }
        internal Matrix Weights { get { return _weights; } }
        internal Matrix Bias { get { return _bias; } }
        internal Layer Next { get { return _next; } }

        // For tests
        internal Matrix DropoutMask { get { return _dropoutMask; } }
        internal IOptimizer Optimizer { get { return _optimizer; } }

        // Number of outputs of the last layer
        internal int NetworkOutputs
        {
            get { return _next != null ? _next.NetworkOutputs : NumberOfOutputs; }
        }

        // If outputErrorIsPreActivation is true, the error passed to the output layer is
        // already dL/dz (e.g. the fused softmax + cross-entropy gradient), so the output
        // layer skips its activation derivative.
        public Matrix Backpropagate(Matrix outputError, bool outputErrorIsPreActivation = false)
        {
            if (_next != null)
            {
                outputError = _next.Backpropagate(outputError, outputErrorIsPreActivation);

                if (_dropoutMask != null)
                {
                    outputError *= _dropoutMask;
                }
            }

            Matrix deltas = (_next == null && outputErrorIsPreActivation)
                ? outputError
                : _activation.Backward(_preActivationCache, _outputCache, outputError);
            
            // Accumulate the gradients in place: dW += deltas * inputsT, dB += deltas
            _dWeights.AddDotTransposeB(deltas, _inputCache);
            _dBias.AddInPlace(deltas);

            // WT * deltas without allocating the transpose
            return Matrix.DotTransposeA(_weights, deltas);
        }

        public void Optimize(int batchSize)
        {
            // Update parameters using gradient
            _optimizer.OneStep(ref _weights, ref _bias, _dWeights / batchSize, _dBias / batchSize);

            _dWeights.Clear();
            _dBias.Clear();

            if (_next != null)
            {
                _next.Optimize(batchSize);
            }
        }
    }
}
