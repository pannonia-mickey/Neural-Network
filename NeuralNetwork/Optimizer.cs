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
        // Allocates the (zeroed) state for an (outputs x inputs) weight matrix and an (outputs x 1) bias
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
            Guard.PositiveFinite(rate, nameof(learningRate), "Learning rate must be a positive finite number.");

            IOptimizer optimizer = optimizerType switch
            {
                OptimizerType.SGD => new SGD(),
                OptimizerType.MOMENTUM => new Momentum(),
                OptimizerType.ADAGRAD => new AdaGrad(),
                OptimizerType.ADAM => new Adam(),
                _ => throw new ArgumentOutOfRangeException(nameof(optimizerType), optimizerType, "Unknown optimizer type."),
            };

            optimizer.Init(inputs, outputs, rate);

            return optimizer;
        }
    }

    // Holds the learning rate and the state matrices of an optimizer. Every state slot has
    // one matrix with the shape of the weights and one with the shape of the bias (e.g. Adam
    // has two slots, m and v), so allocating, clearing and deep copying the state is done
    // here once, and OneStep applies the same Update to the weights and to the bias.
    internal abstract class OptimizerBase : IOptimizer
    {
        protected double _learningRate;
        private readonly int _stateSlots;
        private Matrix[] _weightState;
        private Matrix[] _biasState;

        internal double LearningRate { get { return _learningRate; } }

        protected OptimizerBase(int stateSlots)
        {
            _stateSlots = stateSlots;
        }

        public void Init(int inputs, int outputs, double learningRate)
        {
            _learningRate = learningRate;
            _weightState = CreateState(outputs, inputs);
            _biasState = CreateState(outputs, 1);
            Reset();
        }

        private Matrix[] CreateState(int rows, int columns)
        {
            var state = new Matrix[_stateSlots];
            for (int i = 0; i < state.Length; i++)
            {
                state[i] = Matrix.Create(rows, columns);
            }
            return state;
        }

        public virtual void Reset()
        {
            foreach (var matrix in _weightState)
            {
                matrix.Clear();
            }
            foreach (var matrix in _biasState)
            {
                matrix.Clear();
            }
        }

        public virtual void OneStep(ref Matrix weights, ref Matrix bias, Matrix dWeights, Matrix dBias)
        {
            Update(weights.Data, dWeights.Data, _weightState);
            Update(bias.Data, dBias.Data, _biasState);
        }

        // Updates one parameter w in place with its gradient g. state holds the slots that
        // belong to this parameter, with the same shape as w.
        protected abstract void Update(double[] w, double[] g, Matrix[] state);

        // Copies the scalar fields and deep copies the state
        public IOptimizer Clone()
        {
            var clone = (OptimizerBase)MemberwiseClone();
            clone._weightState = Array.ConvertAll(_weightState, m => m.Clone());
            clone._biasState = Array.ConvertAll(_biasState, m => m.Clone());
            return clone;
        }
    }

    internal class SGD : OptimizerBase
    {
        public SGD() : base(stateSlots: 0)
        {
        }

        // In place, same arithmetic as w -= learningRate * g
        protected override void Update(double[] w, double[] g, Matrix[] state)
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

        // The only state slot holds the previous update steps (velocities), not the previous gradients
        public Momentum() : base(stateSlots: 1)
        {
        }

        // In place, same arithmetic as v = MOMENTUM * v + learningRate * g; w -= v
        protected override void Update(double[] w, double[] g, Matrix[] state)
        {
            var v = state[0].Data;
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

        // The only state slot holds the sums of the squared gradients
        public AdaGrad() : base(stateSlots: 1)
        {
        }

        // In place, same arithmetic as acc += g * g; w -= learningRate * g / (sqrt(acc) + EPSILON)
        protected override void Update(double[] w, double[] g, Matrix[] state)
        {
            var acc = state[0].Data;
            for (int i = 0; i < w.Length; i++)
            {
                acc[i] += g[i] * g[i];
                w[i] -= _learningRate * g[i] / (Math.Sqrt(acc[i]) + EPSILON);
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
        private double _alpha;      // Step size of the current OneStep

        // State slots: the first (m: mean) and second (v: uncentered variance) moment
        // estimates of the gradients
        public Adam() : base(stateSlots: 2)
        {
        }

        public override void Reset()
        {
            base.Reset();

            _beta1Power = 1.0;
            _beta2Power = 1.0;
        }

        public override void OneStep(ref Matrix weights, ref Matrix bias, Matrix dWeights, Matrix dBias)
        {
            _beta1Power *= BETA1;
            _beta2Power *= BETA2;

            // Bias correction folded into the step size (Kingma & Ba, 2014, Section 2)
            _alpha = (_learningRate * Math.Sqrt(1.0 - _beta2Power)) / (1.0 - _beta1Power);

            base.OneStep(ref weights, ref bias, dWeights, dBias);
        }

        // In place. The moment estimates decay with the constant beta factors:
        // m = BETA1 * m + (1 - BETA1) * g; v = BETA2 * v + (1 - BETA2) * g * g;
        // w -= alpha * m / (sqrt(v) + EPSILON)
        protected override void Update(double[] w, double[] g, Matrix[] state)
        {
            var m = state[0].Data;
            var v = state[1].Data;
            for (int i = 0; i < w.Length; i++)
            {
                m[i] = m[i] * BETA1 + g[i] * (1.0 - BETA1);
                v[i] = v[i] * BETA2 + g[i] * (1.0 - BETA2) * g[i];
                w[i] -= m[i] * _alpha / (Math.Sqrt(v[i]) + EPSILON);
            }
        }
    }
}
