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
        void Reset();
        void OneStep(ref Matrix weights, ref Matrix bias, Matrix dWeights, Matrix dBias);
        // Deep copy including the optimizer state (e.g. moment estimates)
        IOptimizer Clone();
    }

    public class OptimizerFactory
    {
        const double DEFAULT_LEARNING_RATE = 0.075;
        const double DEFAULT_ADAM_LEARNING_RATE = 0.001; // Kingma & Ba, 2014

        public static double GetDefaultLearningRate(OptimizerType optimizerType)
        {
            return optimizerType == OptimizerType.ADAM ? DEFAULT_ADAM_LEARNING_RATE : DEFAULT_LEARNING_RATE;
        }

        // learningRate: null means the default learning rate of the optimizer
        public static IOptimizer Get(OptimizerType optimizerType, int inputs, int outputs, double? learningRate = null)
        {
            var rate = learningRate ?? GetDefaultLearningRate(optimizerType);
            if (!(rate > 0.0) || double.IsInfinity(rate))
            {
                throw new ArgumentOutOfRangeException(nameof(learningRate), rate, "Learning rate must be a positive finite number.");
            }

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
                default:
                    throw new ArgumentOutOfRangeException(nameof(optimizerType), optimizerType, "Unknown optimizer type.");
            }

            optimizer.Init(inputs, outputs, rate);
            optimizer.Reset();

            return optimizer;
        }
    }

    internal abstract class OptimizerBase : IOptimizer
    {
        protected double _learningRate;

        internal double LearningRate { get { return _learningRate; } }

        public virtual void Init(int inputs, int outputs, double learningRate)
        {
            _learningRate = learningRate;
        }

        public abstract void Reset();

        public abstract void OneStep(ref Matrix weights, ref Matrix bias, Matrix dWeights, Matrix dBias);

        // Copies the scalar fields, derived classes deep copy their matrices
        public virtual IOptimizer Clone()
        {
            return (IOptimizer)MemberwiseClone();
        }
    }

    internal class SGD : OptimizerBase
    {
        public override void Reset()
        {            
        }

        public override void OneStep(ref Matrix weights, ref Matrix bias, Matrix dWeights, Matrix dBias)
        {
            weights -= _learningRate * dWeights;
            bias -= _learningRate * dBias;
        }
    }

    internal class Momentum : OptimizerBase
    {
        const double MOMENTUM = 0.912;

        private Matrix _prevdWeight;
        private Matrix _prevdBias;

        public override void Init(int inputs, int outputs, double learningRate)
        {
            _prevdWeight = Matrix.Create(outputs, inputs);
            _prevdBias = Matrix.Create(outputs, 1);

            base.Init(inputs, outputs, learningRate);
        }

        public override void Reset()
        {
            _prevdWeight.Initialize(Initializer.Zero);
            _prevdBias.Initialize(Initializer.Zero);
        }

        public override IOptimizer Clone()
        {
            var clone = (Momentum)base.Clone();
            clone._prevdWeight = _prevdWeight.Clone();
            clone._prevdBias = _prevdBias.Clone();
            return clone;
        }

        public override void OneStep(ref Matrix weights, ref Matrix bias, Matrix dWeights, Matrix dBias)
        {
            _prevdWeight = MOMENTUM * _prevdWeight + _learningRate * dWeights;
            _prevdBias = MOMENTUM * _prevdBias + _learningRate * dBias;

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
            _mW = Matrix.Create(outputs, inputs);
            _mB = Matrix.Create(outputs, 1);

            base.Init(inputs, outputs, learningRate);
        }

        public override void Reset()
        {
            _mW.Initialize(Initializer.Zero);
            _mB.Initialize(Initializer.Zero);
        }

        public override IOptimizer Clone()
        {
            var clone = (AdaGrad)base.Clone();
            clone._mW = _mW.Clone();
            clone._mB = _mB.Clone();
            return clone;
        }

        public override void OneStep(ref Matrix weights, ref Matrix bias, Matrix dWeights, Matrix dBias)
        {
            for (var x = 0; x < weights.Rows; x++)
            {
                for (var y = 0; y < weights.Columns; y++)
                {
                    _mW[x, y] += Math.Pow(dWeights[x, y], 2);

                    var diff = _learningRate * dWeights[x, y] / (Math.Sqrt(_mW[x, y]) + EPSILON);
                    weights[x, y] -= diff;
                }
            }

            for (var x = 0; x < bias.Rows; x++)
            {
                for (var y = 0; y < bias.Columns; y++)
                {
                    _mB[x, y] += Math.Pow(dBias[x, y], 2);

                    var diff = _learningRate * dBias[x, y] / (Math.Sqrt(_mB[x, y]) + EPSILON);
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

        private double _beta1Power; // BETA1^t, used only for bias correction
        private double _beta2Power; // BETA2^t, used only for bias correction
        private Matrix _mW;
        private Matrix _vW;
        private Matrix _mB;
        private Matrix _vB;

        public override void Init(int inputs, int outputs, double learningRate)
        {
            _mW = Matrix.Create(outputs, inputs);
            _vW = Matrix.Create(outputs, inputs);
            _mB = Matrix.Create(outputs, 1);
            _vB = Matrix.Create(outputs, 1);

            base.Init(inputs, outputs, learningRate);
        }

        public override void Reset()
        {
            _mW.Initialize(Initializer.Zero);
            _vW.Initialize(Initializer.Zero);
            _mB.Initialize(Initializer.Zero);
            _vB.Initialize(Initializer.Zero);

            _beta1Power = 1.0;
            _beta2Power = 1.0;
        }

        public override IOptimizer Clone()
        {
            var clone = (Adam)base.Clone();
            clone._mW = _mW.Clone();
            clone._vW = _vW.Clone();
            clone._mB = _mB.Clone();
            clone._vB = _vB.Clone();
            return clone;
        }

        public override void OneStep(ref Matrix weights, ref Matrix bias, Matrix dWeights, Matrix dBias)
        {
            _beta1Power *= BETA1;
            _beta2Power *= BETA2;

            // Bias correction folded into the step size (Kingma & Ba, 2014, Section 2)
            var alpha = (_learningRate * Math.Sqrt(1.0 - _beta2Power)) / (1.0 - _beta1Power);

            // The moment estimates decay with the constant beta factors
            _mW = BETA1 * _mW + (1.0 - BETA1) * dWeights;
            _vW = BETA2 * _vW + (1.0 - BETA2) * dWeights * dWeights;

            weights -= alpha * _mW / (_vW.Loop(x => Math.Sqrt(x)) + EPSILON);

            _mB = BETA1 * _mB + (1.0 - BETA1) * dBias;
            _vB = BETA2 * _vB + (1.0 - BETA2) * dBias * dBias;

            bias -= alpha * _mB / (_vB.Loop(x => Math.Sqrt(x)) + EPSILON);
        }
    }
}
