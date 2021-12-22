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

        // Bias initializer
        Func<double> Zero = () => 0.0;
        Func<double> Gaussian = () => RandomGen.NextGaussian();

        public Layer(int numberOfInputs, ActivationType activationType, int numberOfOutputs)
        {
            _weights = Matrix.Create(numberOfOutputs, numberOfInputs);
            _bias = Matrix.Create(numberOfOutputs, 1);
            _activation = ActivationFactory.Get(activationType);
            _optimizer = OptimizerFactory.Get(OptimizerType.SGD, numberOfInputs, numberOfOutputs);
            _next = null;

            _dWeights = Matrix.Create(numberOfOutputs, numberOfInputs).Initialize(Zero);
            _dBias = Matrix.Create(numberOfOutputs, 1).Initialize(Zero);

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

            _dWeights = Matrix.Create(_weights.Rows, _weights.Columns).Initialize(Zero);
            _dBias = Matrix.Create(_bias.Rows, _bias.Columns).Initialize(Zero);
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
            // LeCun uniform distribution
            Func<double> LeCunUniform = () => RandomGen.NextUniform(Math.Sqrt(3.0 / NumberOfInputs));
            // Glorot & Bengio normal distribution
            Func<double> GrolotNormal = () => RandomGen.NextGaussian(Math.Sqrt(2.0 / (NumberOfInputs + NumberOfOutputs)));
            // Glorot & Bengio uniform distribution
            Func<double> GrolotUniform = () => RandomGen.NextUniform(Math.Sqrt(6.0 / (NumberOfInputs + NumberOfOutputs)));
            // He et al. normal distribution
            Func<double> HeEtAlNormal = () => RandomGen.NextGaussian(Math.Sqrt(2.0 / NumberOfInputs));
            // He et al. normal distribution
            Func<double> HeEtAlUniform = () => RandomGen.NextUniform(Math.Sqrt(6.0 / NumberOfInputs));

            _weights.Initialize(GrolotNormal);
            _bias.Initialize(Zero);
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
            _optimizer.Init(NumberOfInputs, NumberOfOutputs, 0.75);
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
            _optimizer.UpdateWeights(ref _weights, ref _bias, _dWeights / batchSize, _dBias / batchSize);

            _dWeights.Initialize(Zero);
            _dBias.Initialize(Zero);

            if (_next != null)
            {
                _next.Optimize(batchSize);
            }
        }
    }
}
