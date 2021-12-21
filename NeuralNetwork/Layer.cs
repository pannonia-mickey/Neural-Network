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
        private IOptimizer _optimizer;

        public Layer(int numberOfInputs, ActivationType activationType, int numberOfOutputs)
        {
            _weights = Matrix.Create(numberOfOutputs, numberOfInputs);
            _bias = Matrix.Create(numberOfOutputs, 1);
            _activation = ActivationFactory.Get(activationType);
            _optimizer = OptimizerFactory.Get(OptimizerType.SGD, numberOfInputs, numberOfOutputs);
            _next = null;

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

            // Bias initializer
            Func<double> Zero = () => 0.0;
            Func<double> Gaussian = () => RandomGen.NextGaussian(1.0);

            _weights.Initialize(GrolotUniform);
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
            _optimizer.Init(NumberOfInputs, NumberOfOutputs);
            if (_next != null)
            {
                _next.ResetOptimizer();
            }
        }

        public Matrix Forward(Matrix inputs)
        {
            _inputCache = inputs;
            _outputCache = _activation.Function(Matrix.Dot(_weights, inputs) + _bias);

            if (_next != null)
            {
                return _next.Forward(_outputCache);
            }

            return _outputCache;
        }

        public Matrix Backpropagate(Matrix OutputError)
        {
            if (_next != null)
            {
                OutputError = _next.Backpropagate(OutputError);
            }

            Matrix dOutput = OutputError * _activation.Gradient(_outputCache);
            Matrix dInput = Matrix.Dot(_weights.Transpose(), dOutput);

            Matrix dWeight = Matrix.Dot(dOutput, _inputCache.Transpose());
            Matrix dBias = dOutput;

            // Update parameters using gradient
            _optimizer.UpdateWeights(ref _weights, ref _bias, dWeight, dBias);

            return dInput;
        }
    }
}
