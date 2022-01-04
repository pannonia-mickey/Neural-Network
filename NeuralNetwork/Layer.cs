using System;

namespace NeuralNetwork
{
    [Serializable]
    public class Layer
    {
        public int NumberOfInputs { get { return _weights.Columns; } }
        public int NumberOfOutputs { get { return _weights.Rows; } }

        private Matrix _weights;
        private Matrix _bias;
        private Layer _next;

        [NonSerialized]
        private IActivation _activation;
        [NonSerialized]
        private Matrix _inputCache;
        [NonSerialized]
        private Matrix _outputCache;
        [NonSerialized]
        private Matrix _dWeights;
        [NonSerialized]
        private Matrix _dBias;
        [NonSerialized]
        private Matrix _dropoutMask;
        [NonSerialized]
        private IOptimizer _optimizer;

        public Layer(int numberOfInputs, ActivationType activationType, int numberOfOutputs)
        {
            _weights = Matrix.Create(numberOfOutputs, numberOfInputs);
            _bias = Matrix.Create(numberOfOutputs, 1);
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

        protected Layer(Matrix weights, Matrix bias, IActivation activation, IOptimizer optimizer, Layer next)
        {
            _weights = weights;
            _bias = bias;
            _activation = activation;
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
            return new Layer(_weights.Clone(), _bias.Clone(), _activation, _optimizer, next);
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

        public void SetOptimizer(OptimizerType optimizerType)
        {
            _optimizer = OptimizerFactory.Get(optimizerType, NumberOfInputs, NumberOfOutputs);
            if (_next != null)
            {
                _next.SetOptimizer(optimizerType);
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

        public Matrix Forward(Matrix inputs, double dropout = 0.0)
        {
            _inputCache = inputs;
            _outputCache = _activation.Function(Matrix.Dot(_weights, inputs) + _bias);

            if (_next != null)
            {
                // Dropout some nodes only if the layer is not the output layer

                if (dropout > 0.0)
                {
                    _dropoutMask = Matrix.Create(NumberOfOutputs, 1);
                    _dropoutMask.Initialize(() => RandomGen.NextDouble() > dropout ? 0.0 : (1.0 / dropout));
                    _outputCache *= _dropoutMask;
                }
                else
                {
                    _dropoutMask = null;
                }

                return _next.Forward(_outputCache, dropout);
            }

            return _outputCache;
        }

        public Matrix Backpropagate(Matrix outputError)
        {
            if (_next != null)
            {
                outputError = _next.Backpropagate(outputError);

                if (_dropoutMask != null)
                {
                    outputError *= _dropoutMask;
                }
            }

            Matrix deltas = outputError * _activation.Gradient(_outputCache);
            
            _dWeights += Matrix.Dot(deltas, _inputCache.Transpose());
            _dBias    += deltas;

            return Matrix.Dot(_weights.Transpose(), deltas);
        }

        public void Optimize(int batchSize)
        {
            // Update parameters using gradient
            _optimizer.OneStep(ref _weights, ref _bias, _dWeights / batchSize, _dBias / batchSize);

            _dWeights.Initialize(Initializer.Zero);
            _dBias.Initialize(Initializer.Zero);

            if (_next != null)
            {
                _next.Optimize(batchSize);
            }
        }
    }
}
