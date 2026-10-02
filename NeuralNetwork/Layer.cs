using System;
using System.Collections.Generic;

namespace NeuralNetwork
{
    // A fully connected layer. The layers form a singly linked list through _next, so the
    // first layer represents the whole network: Forward, Backpropagate, Optimize etc.
    // recurse into the following layers.
    // The samples are column vectors: the layer computes a = f(W * x + b), where W is
    // (outputs x inputs), x is (inputs x 1) and b is (outputs x 1).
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
    public class Layer
    {
        public int NumberOfInputs { get { return _weights.Columns; } }
        public int NumberOfOutputs { get { return _weights.Rows; } }

        private Matrix _weights;
        private Matrix _bias;
        private Layer _next; // null for the output layer

        private readonly ActivationType _activationType;
        private readonly IActivation _activation;

        // Values of the last Forward call (x, z = W * x + b, a = f(z)), needed by Backpropagate
        private Matrix _inputCache;
        private Matrix _preActivationCache;
        private Matrix _outputCache;

        // Gradients summed over the samples of the current mini-batch, cleared by Optimize
        private Matrix _dWeights;
        private Matrix _dBias;

        // Dropout mask of the last Forward call, null if no dropout was applied.
        // Dropout is a regularization technique against overfitting (memorizing the training
        // data instead of generalizing): during training every hidden node is switched off
        // with probability `dropout`, a new random subset for every sample. The network cannot
        // rely on any single node, so it learns redundant, more robust features. It is like
        // training many thinned networks that share their weights; inference (Forward without
        // dropout) uses the full network, which approximates averaging them.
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

        // Appends a new layer to the end of the chain. Its number of inputs is the number of
        // outputs of the current last layer. Returns the FIRST layer (this), so the calls
        // can be chained: new Layer(...).AddLayer(...).AddLayer(...)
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

        // Glorot initialization suits the saturating activations (sigmoid, tanh, softmax),
        // He initialization the ReLU-like ones, which zero out about half of their inputs.
        // Both keep the variance of the activations roughly constant across the layers.
        private void Initialize()
        {
            if (_activation is SigmoidActivation || _activation is SoftmaxActivation || _activation is TanHActivation)
            {
                _weights.Initialize(() => Initializer.GlorotNormal(NumberOfInputs, NumberOfOutputs));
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

        // Runs this and all following layers and returns the output of the last layer.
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
                    // Inverted dropout: kept nodes are scaled so the expected output is unchanged.
                    // A node survives with probability (1 - dropout), so E[a * mask] =
                    // (1 - dropout) * a / (1 - dropout) = a. Scaling during training means
                    // inference needs no correction.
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

        // outputError is the error of the NETWORK output (dL/da of the last layer). It is
        // passed down to the output layer first, then the recursion unwinds backwards
        // layer by layer. Accumulates the parameter gradients of every layer and returns
        // dL/dx, the error with respect to this layer's input.
        // If outputErrorIsPreActivation is true, the error passed to the output layer is
        // already dL/dz (e.g. the fused softmax + cross-entropy gradient), so the output
        // layer skips its activation derivative.
        public Matrix Backpropagate(Matrix outputError, bool outputErrorIsPreActivation = false)
        {
            if (_next != null)
            {
                // The next layer returns the error with respect to its input, i.e. this layer's output
                outputError = _next.Backpropagate(outputError, outputErrorIsPreActivation);

                // The forward pass multiplied the output by the mask, so the gradient is
                // multiplied by it as well (dropped nodes get no gradient)
                if (_dropoutMask != null)
                {
                    outputError *= _dropoutMask;
                }
            }

            // deltas = dL/dz, the error with respect to this layer's pre-activation
            Matrix deltas = (_next == null && outputErrorIsPreActivation)
                ? outputError
                : _activation.Backward(_preActivationCache, _outputCache, outputError);
            
            // Accumulate the gradients in place: dW += deltas * inputsT, dB += deltas
            // deltas * inputsT is an outer product: dL/dW[i, j] = deltas_i * x_j, a weight
            // changes the loss in proportion to its node's error and the input it multiplies
            _dWeights.AddDotTransposeB(deltas, _inputCache);
            _dBias.AddInPlace(deltas);

            // dL/dx = WT * deltas, without allocating the transpose
            // dL/dx_j = sum_i W[i, j] * deltas_i: input j reaches every node i through W[i, j]
            return Matrix.DotTransposeA(_weights, deltas);
        }

        // Updates the parameters of this and all following layers with the gradients
        // accumulated since the last call, then clears the accumulators
        // gradientClipValue: if positive, every element of the mean gradient is clipped to
        // [-gradientClipValue, gradientClipValue] against exploding gradients
        // batchSize is a double so that weighted training can pass the total sample weight.
        // It must be positive and finite: 0 would turn every parameter into NaN or Infinity,
        // a negative value would step uphill (gradient ascent).
        // Both arguments are checked before any layer changes, so an invalid call leaves the
        // parameters and the accumulated gradients untouched.
        public void Optimize(double batchSize, double gradientClipValue = 0.0)
        {
            // Written as a negated check so that NaN is rejected too
            if (!(batchSize > 0.0) || double.IsPositiveInfinity(batchSize))
            {
                throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Batch size must be positive and finite.");
            }
            CheckClipValue(gradientClipValue);

            OptimizeCore(batchSize, gradientClipValue);
        }

        internal static void CheckClipValue(double gradientClipValue)
        {
            // Written as a negated check so that NaN is rejected too
            if (!(gradientClipValue >= 0.0))
            {
                throw new ArgumentOutOfRangeException(nameof(gradientClipValue), gradientClipValue, "Gradient clip value must not be negative (0 turns clipping off).");
            }
        }

        // Clears the accumulated gradients of this and all following layers without
        // changing the parameters (e.g. after a mini-batch whose sample weights are all 0)
        internal void ClearGradients()
        {
            for (var layer = this; layer != null; layer = layer._next)
            {
                layer._dWeights.Clear();
                layer._dBias.Clear();
            }
        }

        private void OptimizeCore(double batchSize, double gradientClipValue)
        {
            // The accumulated gradients are sums, dividing by the batch size gives the mean.
            // The mean keeps the step size independent of the batch size, so the same
            // learning rate works for any batch size.
            // The accumulators are cleared right after the step, so they are turned into the
            // mean (and clipped) in place instead of allocating new matrices. The optimizers
            // only read the gradients during OneStep and never keep a reference to them.
            ToMean(_dWeights, batchSize, gradientClipValue);
            ToMean(_dBias, batchSize, gradientClipValue);

            _optimizer.OneStep(ref _weights, ref _bias, _dWeights, _dBias);

            _dWeights.Clear();
            _dBias.Clear();

            if (_next != null)
            {
                _next.OptimizeCore(batchSize, gradientClipValue);
            }
        }

        // In place: divides by batchSize and, if clipValue is positive, clips to
        // [-clipValue, clipValue], in one pass
        private static void ToMean(Matrix sum, double batchSize, double clipValue)
        {
            var data = sum.Data;
            if (clipValue > 0.0)
            {
                for (int i = 0; i < data.Length; i++)
                {
                    data[i] = Math.Clamp(data[i] / batchSize, -clipValue, clipValue);
                }
            }
            else
            {
                for (int i = 0; i < data.Length; i++)
                {
                    data[i] /= batchSize;
                }
            }
        }

        // Polyak averaging: moves the parameters of this and all following layers towards the
        // source by tau (0 < tau <= 1), w = tau * wSource + (1 - tau) * w. Used for slowly
        // tracking target networks; tau = 1 copies the source.
        // The whole architecture is checked before anything is changed, so a mismatch never
        // leaves the network half-updated.
        public void SoftUpdateFrom(Layer source, double tau)
        {
            if (source == null)
            {
                throw new ArgumentNullException(nameof(source));
            }
            // Written as a negated range check so that NaN is rejected too
            if (!(tau > 0.0 && tau <= 1.0))
            {
                throw new ArgumentOutOfRangeException(nameof(tau), tau, "tau must be in (0, 1].");
            }

            Layer target = this;
            Layer from = source;
            for (; target != null && from != null; target = target._next, from = from._next)
            {
                if (from.NumberOfInputs != target.NumberOfInputs || from.NumberOfOutputs != target.NumberOfOutputs || from._activationType != target._activationType)
                {
                    throw new ArgumentException("The source network has a different architecture.", nameof(source));
                }
            }
            if (target != null || from != null)
            {
                throw new ArgumentException("The source network has a different number of layers.", nameof(source));
            }

            for (target = this, from = source; target != null; target = target._next, from = from._next)
            {
                SoftUpdate(target._weights.Data, from._weights.Data, tau);
                SoftUpdate(target._bias.Data, from._bias.Data, tau);
            }
        }

        private static void SoftUpdate(double[] target, double[] source, double tau)
        {
            for (int i = 0; i < target.Length; i++)
            {
                target[i] = tau * source[i] + (1.0 - tau) * target[i];
            }
        }

        // Appends the parameters of this and all following layers: per layer the weights
        // row by row, then the bias
        public void GetWeightsFlattened(List<double> buffer)
        {
            if (buffer == null)
            {
                throw new ArgumentNullException(nameof(buffer));
            }

            buffer.Capacity = Math.Max(buffer.Capacity, buffer.Count + ParameterCount);
            for (Layer layer = this; layer != null; layer = layer._next)
            {
                buffer.AddRange(layer._weights.Data);
                buffer.AddRange(layer._bias.Data);
            }
        }

        // Same layout as GetWeightsFlattened, in an exactly sized array
        internal double[] GetWeightsFlattened()
        {
            var weights = new double[ParameterCount];
            int offset = 0;
            for (Layer layer = this; layer != null; layer = layer._next)
            {
                Array.Copy(layer._weights.Data, 0, weights, offset, layer._weights.Data.Length);
                offset += layer._weights.Data.Length;
                Array.Copy(layer._bias.Data, 0, weights, offset, layer._bias.Data.Length);
                offset += layer._bias.Data.Length;
            }
            return weights;
        }

        // Number of weights and biases in this and all following layers
        internal int ParameterCount
        {
            get { return _weights.Data.Length + _bias.Data.Length + (_next != null ? _next.ParameterCount : 0); }
        }

        // Inverse of GetWeightsFlattened, reads the parameters from weights[offset...] and
        // advances offset past them. The array may hold more values after them (e.g. several
        // networks one after the other), but it must hold at least ParameterCount from offset,
        // which is checked before anything is copied.
        public void SetWeightsFlattened(double[] weights, ref int offset)
        {
            if (weights == null)
            {
                throw new ArgumentNullException(nameof(weights));
            }
            if (offset < 0 || offset > weights.Length)
            {
                throw new ArgumentOutOfRangeException(nameof(offset), offset, "Offset is outside the array.");
            }
            int count = ParameterCount;
            if (weights.Length - offset < count)
            {
                throw new ArgumentException($"Expected at least {count} values from offset {offset}, got {weights.Length - offset}.", nameof(weights));
            }

            for (Layer layer = this; layer != null; layer = layer._next)
            {
                Array.Copy(weights, offset, layer._weights.Data, 0, layer._weights.Data.Length);
                offset += layer._weights.Data.Length;
                Array.Copy(weights, offset, layer._bias.Data, 0, layer._bias.Data.Length);
                offset += layer._bias.Data.Length;
            }
        }
    }
}
