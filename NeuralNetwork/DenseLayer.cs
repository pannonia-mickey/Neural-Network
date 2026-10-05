using System;

namespace NeuralNetwork
{
    // A fully connected layer.
    // The samples are column vectors: the layer computes a = f(W * x + b), where W is
    // (outputs x inputs), x is (inputs x 1) and b is (outputs x 1). A mini-batch of B
    // samples is processed at once as an (inputs x B) matrix X, one sample per column:
    // Z = W * X + b (b added to every column). Every column gives the same result as a
    // separate pass, but each weight is loaded from memory once for all B samples instead
    // of once per sample, which is what makes the matrix products fast.
    //
    // Background: each row i of W belongs to one node ("neuron") of the layer. The node
    // computes a weighted sum of all inputs plus its bias, z_i = sum_j W[i, j] * x_j + b_i,
    // and passes it through the activation function, a_i = f(z_i). "Fully connected"
    // (dense) means every node sees every input. W[i, j] is the strength of the connection
    // from input j to node i, the bias shifts the threshold where the node becomes active.
    // The weights and biases are the parameters the network learns.
    //
    // Training a layer has two passes:
    // - Forward: compute and cache x, z and a, the backward pass needs them.
    // - Backward (backpropagation): given dL/da, the derivative of the loss L with respect
    //   to this layer's output, apply the chain rule to get
    //     dL/dz = dL/da * f'(z)        ("deltas", the error of each node)
    //     dL/dW = dL/dz * xT           (each weight W[i, j] scales x_j into z_i)
    //     dL/db = dL/dz                (the bias is added to z directly)
    //     dL/dx = WT * dL/dz           (x_j feeds every node, so its errors are summed)
    //   dL/dx is the dL/da of the previous layer, so the error flows back through the
    //   network one layer at a time. The parameter gradients tell the optimizer in which
    //   direction to change W and b to reduce the loss.
    public class DenseLayer : ParametricLayer
    {
        public override int NumberOfInputs { get { return _weights.Columns; } }
        public override int NumberOfOutputs { get { return _weights.Rows; } }

        // Values of the last Forward call (x, z = W * x + b, a = f(z)), needed by Backpropagate
        private Matrix _inputCache;
        private Matrix _preActivationCache;
        private Matrix _outputCache;

        public DenseLayer(int numberOfInputs, ActivationType activationType, int numberOfOutputs)
            : this(CreateWeights(numberOfInputs, numberOfOutputs), Matrix.Create(numberOfOutputs, 1), activationType,
                   OptimizerFactory.Get(OptimizerType.SGD, numberOfInputs, numberOfOutputs), null)
        {
            InitializeParameters(numberOfInputs, numberOfOutputs);
        }

        // Checks the layer size before the constructor chain allocates anything
        private static Matrix CreateWeights(int numberOfInputs, int numberOfOutputs)
        {
            if (numberOfInputs <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(numberOfInputs), numberOfInputs, "Number of inputs must be positive.");
            }
            if (numberOfOutputs <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(numberOfOutputs), numberOfOutputs, "Number of outputs must be positive.");
            }

            return Matrix.Create(numberOfOutputs, numberOfInputs);
        }

        // Used by the public constructor, CloneCore and the deserialization
        internal DenseLayer(Matrix weights, Matrix bias, ActivationType activationType, IOptimizer optimizer, Layer next)
            : base(weights, bias, activationType, optimizer, next)
        {
        }

        private protected override Layer CloneCore()
        {
            return new DenseLayer(_weights.Clone(), _bias.Clone(), _activationType, _optimizer.Clone(), null);
        }

        // inputs: (NumberOfInputs x B), one sample per column
        private protected override Matrix ForwardCore(Matrix inputs, bool training)
        {
            _inputCache = inputs;
            _preActivationCache = Matrix.Dot(_weights, inputs);
            _preActivationCache.AddToEachColumn(_bias);
            _outputCache = _activation.Function(_preActivationCache);
            return _outputCache;
        }

        private protected override int? CachedSamples
        {
            get { return _inputCache?.Columns; }
        }

        // outputError is dL/da of this layer (one column per sample). If
        // outputErrorIsPreActivation is true it is already dL/dz (e.g. the fused softmax +
        // cross-entropy gradient), so the activation derivative is skipped.
        // Accumulates dW and db and returns dL/dx.
        private protected override Matrix BackwardCore(Matrix outputError, bool outputErrorIsPreActivation)
        {
            // deltas = dL/dz, the error with respect to this layer's pre-activation
            Matrix deltas = outputErrorIsPreActivation
                ? outputError
                : _activation.Backward(_preActivationCache, _outputCache, outputError);

            // Accumulate the gradients in place: dW += deltas * inputsT, dB += deltas
            // For one sample deltas * inputsT is an outer product: dL/dW[i, j] = deltas_i * x_j,
            // a weight changes the loss in proportion to its node's error and the input it
            // multiplies. For a mini-batch the same product sums these over the samples
            // (columns), and the bias gradient is the row sum of the deltas.
            _dWeights.AddDotTransposeB(deltas, _inputCache);
            _dBias.AddRowSums(deltas);

            // dL/dx = WT * deltas, without allocating the transpose
            // dL/dx_j = sum_i W[i, j] * deltas_i: input j reaches every node i through W[i, j]
            return Matrix.DotTransposeA(_weights, deltas);
        }

        private sealed class Cache
        {
            internal Matrix Input;
            internal Matrix PreActivation;
            internal Matrix Output;
        }

        private protected override object CaptureCache()
        {
            return new Cache { Input = _inputCache, PreActivation = _preActivationCache, Output = _outputCache };
        }

        private protected override void RestoreCache(object cache)
        {
            var captured = (Cache)cache;
            _inputCache = captured.Input;
            _preActivationCache = captured.PreActivation;
            _outputCache = captured.Output;
        }

        private protected override bool HasSameArchitectureAs(Layer other)
        {
            return other is DenseLayer dense
                && dense.NumberOfInputs == NumberOfInputs
                && dense.NumberOfOutputs == NumberOfOutputs
                && dense._activationType == _activationType;
        }
    }
}
