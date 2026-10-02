using System;

namespace NeuralNetwork
{
    // Background: the optimizer turns the gradient g = dL/dw into a parameter update. The
    // gradient points to where the loss increases fastest, so every optimizer steps
    // against it; they differ in how the step is sized:
    // - SGD: a fixed fraction (the learning rate) of the gradient.
    // - Momentum: also keeps moving in the direction of the previous steps, like a ball
    //   rolling downhill, which dampens zig-zagging in narrow valleys of the loss surface.
    // - AdaGrad / Adam: an individual, adaptive step size for every parameter, based on
    //   the history of its own gradients.
    public enum OptimizerType
    {
        SGD,      // Stochastic Gradient Descent
        MOMENTUM,
        ADAGRAD,
        ADAM
    };

    // Every layer has its own optimizer instance, because the state (e.g. moment
    // estimates) has the same shape as the layer's parameters.
    public interface IOptimizer
    {
        // Allocates the state for an (outputs x inputs) weight matrix and an (outputs x 1) bias
        void Init(int inputs, int outputs, double learningRate);
        // Clears the state (e.g. moment estimates), the learning rate is kept
        void Reset();
        // Updates the parameters in place with the given (batch-averaged) gradients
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
            Update(weights.Data, dWeights.Data);
            Update(bias.Data, dBias.Data);
        }

        // In place, same arithmetic as w -= learningRate * g
        private void Update(double[] w, double[] g)
        {
            for (int i = 0; i < w.Length; i++)
            {
                w[i] -= g[i] * _learningRate;
            }
        }
    }

    // SGD with momentum: the step is an exponentially decaying sum of the past
    // gradients, which smooths the updates and speeds up along consistent directions
    internal class Momentum : OptimizerBase
    {
        const double MOMENTUM = 0.912;

        // The previous update steps (velocities), not the previous gradients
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
            Update(weights.Data, _prevdWeight.Data, dWeights.Data);
            Update(bias.Data, _prevdBias.Data, dBias.Data);
        }

        // In place, same arithmetic as v = MOMENTUM * v + learningRate * g; w -= v
        private void Update(double[] w, double[] v, double[] g)
        {
            for (int i = 0; i < w.Length; i++)
            {
                v[i] = v[i] * MOMENTUM + g[i] * _learningRate;
                w[i] -= v[i];
            }
        }
    }

    // Per-parameter learning rate: each step is divided by the root of the sum of all past
    // squared gradients, so frequently updated parameters take smaller and smaller steps.
    // Good for sparse features (rarely active inputs keep a large step size), but the sum
    // only grows, so the effective learning rate decays towards zero over a long training.
    internal class AdaGrad : OptimizerBase
    {
        const double EPSILON = 1e-8; // Avoids division by zero

        // Sums of the squared gradients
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

    // Adaptive Moment Estimation (Kingma & Ba, 2014): combines momentum (m, the running mean
    // of the gradients gives the direction) with a per-parameter step size (v, the running
    // mean of the squared gradients, scales the step by 1 / sqrt(v)). Unlike AdaGrad, v is
    // an exponentially decaying average, so the step size does not shrink to zero.
    // The step is roughly learningRate in magnitude regardless of the gradient's scale,
    // which is why Adam needs a smaller learning rate than SGD and works well with defaults.
    // m and v start at zero and are therefore biased towards zero in the first steps, the
    // bias correction (dividing by 1 - BETA^t) removes this.
    internal class Adam : OptimizerBase
    {
        const double BETA1 = 0.900; // The beta1 factor for the first moment vector
        const double BETA2 = 0.999; // The beta2 factor for the second moment vector
        const double EPSILON = 1e-8;

        private double _beta1Power; // BETA1^t, used only for bias correction
        private double _beta2Power; // BETA2^t, used only for bias correction
        // First (m: mean) and second (v: uncentered variance) moment estimates of the gradients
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

            Update(weights.Data, _mW.Data, _vW.Data, dWeights.Data, alpha);
            Update(bias.Data, _mB.Data, _vB.Data, dBias.Data, alpha);
        }

        // In place. The moment estimates decay with the constant beta factors:
        // m = BETA1 * m + (1 - BETA1) * g; v = BETA2 * v + (1 - BETA2) * g * g;
        // w -= alpha * m / (sqrt(v) + EPSILON)
        private static void Update(double[] w, double[] m, double[] v, double[] g, double alpha)
        {
            for (int i = 0; i < w.Length; i++)
            {
                m[i] = m[i] * BETA1 + g[i] * (1.0 - BETA1);
                v[i] = v[i] * BETA2 + g[i] * (1.0 - BETA2) * g[i];
                w[i] -= m[i] * alpha / (Math.Sqrt(v[i]) + EPSILON);
            }
        }
    }
}
