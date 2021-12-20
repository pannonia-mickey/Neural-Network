using System;

namespace NeuralNetwork
{
    public enum OptimizerType
    {
        SGD,      // Stochastic Gradient Descent
        MOMENTUM,
        ADAGRAD,
        ADAM
    };

    public interface IOptimizer
    {
        void Init(int inputs, int outputs, double learningRate);
        void UpdateWeights(ref Matrix weights, ref Matrix bias, Matrix gradient, Matrix input);
    }

    public class OptimizerFactory
    {
        const double DEFAULT_LEARNING_RATE = 0.075;

        public static IOptimizer Get(OptimizerType optimizerType, int inputs, int outputs, double learningRate = DEFAULT_LEARNING_RATE)
        {
            IOptimizer optimizer = null;

            switch (optimizerType)
            {
                case OptimizerType.SGD:
                    optimizer = new SGD();
                    break;
                case OptimizerType.MOMENTUM:
                    optimizer = new Momentum();
                    break;
                case OptimizerType.ADAGRAD:
                    optimizer = new AdaGrad();
                    break;
                case OptimizerType.ADAM:
                    optimizer = new Adam();
                    break;
            }

            optimizer.Init(inputs, outputs, learningRate);

            return optimizer;
        }
    }

    internal abstract class OptimizerBase : IOptimizer
    {
        protected double _learningRate;

        public virtual void Init(int inputs, int outputs, double learningRate)
        {
            _learningRate = learningRate;
        }

        public abstract void UpdateWeights(ref Matrix weights, ref Matrix bias, Matrix gradient, Matrix input);
    }

    internal class SGD : OptimizerBase
    {
        public override void UpdateWeights(ref Matrix weights, ref Matrix bias, Matrix gradient, Matrix input)
        {
            var dWeight = (_learningRate / input.Rows) * Matrix.Dot(gradient, input.Transpose());
            var dBias = (_learningRate / input.Rows) * gradient;

            weights -= dWeight;
            bias -= dBias;
        }
    }

    internal class Momentum : OptimizerBase
    {
        const double MOMENTUM = 0.912;

        private Matrix _prevdWeight;
        private Matrix _prevdBias;

        public override void Init(int inputs, int outputs, double learningRate)
        {
            base.Init(inputs, outputs, learningRate);
            
            _prevdWeight = Matrix.Create(outputs, inputs).Initialize(() => 0.0); 
            _prevdBias = Matrix.Create(outputs, 1).Initialize(() => 0.0);
        }

        public override void UpdateWeights(ref Matrix weights, ref Matrix bias, Matrix gradient, Matrix input)
        {
            var dWeight = (_learningRate / input.Rows) * Matrix.Dot(gradient, input.Transpose());
            var dBias = (_learningRate / input.Rows) * gradient;

            _prevdWeight = MOMENTUM * _prevdWeight + dWeight;
            _prevdBias = MOMENTUM * _prevdBias + dBias;

            weights -= _prevdWeight;
            bias -= _prevdBias;
        }
    }

    internal class AdaGrad : OptimizerBase
    {
        const double EPSILON = 1e-8;

        private Matrix _mW;
        private Matrix _mB;

        public override void Init(int inputs, int outputs, double learningRate)
        {
            base.Init(inputs, outputs, learningRate);

            _mW = Matrix.Create(outputs, inputs).Initialize(() => 0.0);
            _mB = Matrix.Create(outputs, 1).Initialize(() => 0.0);
        }

        public override void UpdateWeights(ref Matrix weights, ref Matrix bias, Matrix gradient, Matrix input)
        {
            var dWeight = Matrix.Dot(gradient, input.Transpose());
            var dBias = gradient;

            var alpha = _learningRate / input.Rows;

            for (var x = 0; x < weights.Rows; x++)
            {
                for (var y = 0; y < weights.Columns; y++)
                {
                    _mW[x, y] += Math.Pow(dWeight[x, y], 2);

                    var diff = alpha * dWeight[x, y] / (Math.Sqrt(_mW[x, y]) + EPSILON);
                    weights[x, y] -= diff;
                }
            }

            for (var x = 0; x < bias.Rows; x++)
            {
                for (var y = 0; y < bias.Columns; y++)
                {
                    _mB[x, y] += Math.Pow(dBias[x, y], 2);

                    var diff = alpha * dBias[x, y] / (Math.Sqrt(_mB[x, y]) + EPSILON);
                    bias[x, y] -= diff;
                }
            }
        }
    }

    internal class Adam : OptimizerBase
    {
        const double BETA1 = 0.900; // The beta1 factor for the first moment vector
        const double BETA2 = 0.999; // The beta2 factor for the second moment vector
        const double EPSILON = 1e-8;

        private double[] _beta1t;
        private double[] _beta2t;
        private Matrix _mW;
        private Matrix _vW;
        private Matrix _mB;
        private Matrix _vB;

        public override void Init(int inputs, int outputs, double learningRate)
        {
            base.Init(inputs, outputs, learningRate);

            _mW = Matrix.Create(outputs, inputs).Initialize(() => 0.0);
            _vW = Matrix.Create(outputs, inputs).Initialize(() => 0.0);
            _mB = Matrix.Create(outputs, 1).Initialize(() => 0.0);
            _vB = Matrix.Create(outputs, 1).Initialize(() => 0.0);

            _beta1t = new double[outputs];
            _beta2t = new double[outputs];

            for ( int i = 0; i < outputs; i++)
            {
                _beta1t[i] = BETA1;
                _beta2t[i] = BETA2;
            }
        }

        public override void UpdateWeights(ref Matrix weights, ref Matrix bias, Matrix gradient, Matrix input)
        {
            for (int i = 0; i < gradient.Rows; i++)
            {
                // Alpha at timestep t
                var alpha = (_learningRate * Math.Sqrt(1.0 - _beta2t[i])) / ((1.0 - _beta1t[i]) * input.Rows);

                _beta1t[i] *= BETA1;
                _beta2t[i] *= BETA2;

                double g = gradient[i, 0];

                double m = (1.0 - BETA1) * g;
                double v = (1.0 - BETA2) * (g * g);

                _mW = BETA1 * _mW + m;
                _vW = BETA2 * _vW + v;

                for (var j = 0; j < weights.Columns; j++)
                {
                    weights[i, j] -= alpha * _mW[i, j] / (Math.Sqrt(_vW[i, j]) + EPSILON);
                }

                _mB = BETA1 * _mB + m;
                _vB = BETA2 * _vB + v;

                for (var j = 0; j < bias.Columns; j++)
                {
                    bias[i, j] -= alpha * _mB[i, j] / (Math.Sqrt(_vB[i, j]) + EPSILON);
                }
            }
        }
    }
}
