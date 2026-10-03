using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;

namespace NeuralNetwork
{
    // A fully connected layer. The layers form a singly linked list through _next, so the
    // first layer represents the whole network: Forward, Backpropagate, Optimize etc.
    // recurse into the following layers.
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

        // Incremented whenever the parameters of this layer change (Optimize, SoftUpdateFrom,
        // SetWeightsFlattened). Forward records it next to the caches: activations computed
        // with other weights must not be backpropagated, dL/dx would mix two parameter
        // versions and the parameter gradients would belong to weights that no longer exist.
        private long _parameterVersion;
        private long _cacheVersion;

        // Gradients summed over the samples of the current mini-batch, cleared by Optimize
        private Matrix _dWeights;
        private Matrix _dBias;

        // Number of samples Backpropagate accumulated through this layer as the entry of the
        // chain since the gradients were last cleared. It lives next to the accumulators, so
        // every NeuralNetwork wrapping the same first layer sees the same count.
        private int _accumulatedSamples;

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
            : this(CreateWeights(numberOfInputs, numberOfOutputs), Matrix.Create(numberOfOutputs, 1), activationType,
                   OptimizerFactory.Get(OptimizerType.SGD, numberOfInputs, numberOfOutputs), null)
        {
            Initialize();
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

        // Used by the public constructor, Clone and the deserialization
        protected internal Layer(Matrix weights, Matrix bias, ActivationType activationType, IOptimizer optimizer, Layer next)
        {
            _weights = weights;
            _bias = bias;
            _activationType = activationType;
            _activation = ActivationFactory.Get(activationType);
            _optimizer = optimizer;
            _next = next;

            // Matrix.Create zero-fills, so the accumulators start empty
            _dWeights = Matrix.Create(_weights.Rows, _weights.Columns);
            _dBias = Matrix.Create(_bias.Rows, _bias.Columns);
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

        // The activation picks the weight distribution (see IActivation.InitialWeight),
        // the biases start at zero
        private void Initialize()
        {
            _weights.Initialize(() => _activation.InitialWeight(NumberOfInputs, NumberOfOutputs));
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
        // inputs: (NumberOfInputs x B), one sample per column.
        // dropout is the probability of dropping a node (0 <= dropout < 1)
        public Matrix Forward(Matrix inputs, double dropout = 0.0)
        {
            if (dropout < 0.0 || dropout >= 1.0)
            {
                throw new ArgumentOutOfRangeException(nameof(dropout), dropout, "Dropout must be in the range [0, 1).");
            }

            _inputCache = inputs;
            _preActivationCache = Matrix.Dot(_weights, inputs);
            _preActivationCache.AddToEachColumn(_bias);
            _outputCache = _activation.Function(_preActivationCache);
            _cacheVersion = _parameterVersion;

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
                    // Every sample (column) gets its own mask
                    _dropoutMask = Matrix.Create(NumberOfOutputs, inputs.Columns);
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

        // outputError is the error of the NETWORK output (dL/da of the last layer), one
        // column per sample of the last Forward call. It is
        // passed down to the output layer first, then the recursion unwinds backwards
        // layer by layer. Accumulates the parameter gradients of every layer, summed over
        // the samples, and returns dL/dx, the error with respect to this layer's input.
        // If outputErrorIsPreActivation is true, the error passed to the output layer is
        // already dL/dz (e.g. the fused softmax + cross-entropy gradient), so the output
        // layer skips its activation derivative.
        // Throws if there is no cached Forward call, or if the parameters changed since.
        public Matrix Backpropagate(Matrix outputError, bool outputErrorIsPreActivation = false)
        {
            if (outputError == null)
            {
                throw new ArgumentNullException(nameof(outputError));
            }

            CheckForwardCache(outputError.Columns, nameof(outputError));
            var inputError = BackpropagateCore(outputError, outputErrorIsPreActivation);
            _accumulatedSamples += outputError.Columns;
            return inputError;
        }

        internal int AccumulatedSamples { get { return _accumulatedSamples; } }

        // Checks the whole chain before any layer accumulates, so an invalid call leaves the
        // accumulated gradients untouched
        private void CheckForwardCache(int columns, string paramName)
        {
            for (var layer = this; layer != null; layer = layer._next)
            {
                if (layer._inputCache == null)
                {
                    throw new InvalidOperationException("Backpropagate needs a preceding Forward call.");
                }
                if (layer._cacheVersion != layer._parameterVersion)
                {
                    throw new InvalidOperationException("The parameters changed since the last Forward call, its cached activations are stale.");
                }
                if (layer._inputCache.Columns != columns)
                {
                    throw new ArgumentException($"Expected {layer._inputCache.Columns} columns (one per sample of the last Forward call), got {columns}.", paramName);
                }
            }
        }

        private Matrix BackpropagateCore(Matrix outputError, bool outputErrorIsPreActivation)
        {
            if (_next != null)
            {
                // The next layer returns the error with respect to its input, i.e. this layer's output
                outputError = _next.BackpropagateCore(outputError, outputErrorIsPreActivation);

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

        // The cached values of the last Forward call of this and all following layers, so
        // that several forward passes (e.g. the chunks of a large batch) can be
        // backpropagated later, even if other passes ran in between. Forward allocates new
        // cache matrices every time, so a captured cache is never overwritten.
        internal sealed class ForwardCache
        {
            internal readonly List<(Layer layer, Matrix input, Matrix preActivation, Matrix output, Matrix dropoutMask, long version)> Entries = new();
        }

        internal ForwardCache CaptureForwardCache()
        {
            var cache = new ForwardCache();
            for (var layer = this; layer != null; layer = layer._next)
            {
                cache.Entries.Add((layer, layer._inputCache, layer._preActivationCache, layer._outputCache, layer._dropoutMask, layer._cacheVersion));
            }
            return cache;
        }

        // Makes a captured cache the cache of the last Forward call again. Its parameter
        // version comes with it, so Backpropagate still rejects it if the weights changed.
        internal void RestoreForwardCache(ForwardCache cache)
        {
            var layer = this;
            foreach (var entry in cache.Entries)
            {
                if (layer != entry.layer)
                {
                    throw new ArgumentException("The cache belongs to another chain of layers.", nameof(cache));
                }
                layer = layer._next;
            }
            if (layer != null)
            {
                throw new ArgumentException("The cache belongs to another chain of layers.", nameof(cache));
            }

            foreach (var entry in cache.Entries)
            {
                entry.layer._inputCache = entry.input;
                entry.layer._preActivationCache = entry.preActivation;
                entry.layer._outputCache = entry.output;
                entry.layer._dropoutMask = entry.dropoutMask;
                entry.layer._cacheVersion = entry.version;
            }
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
            Guard.PositiveFinite(batchSize, nameof(batchSize), "Batch size must be positive and finite.");
            CheckClipValue(gradientClipValue);

            OptimizeCore(batchSize, gradientClipValue);
        }

        internal static void CheckClipValue(double gradientClipValue)
        {
            Guard.NonNegative(gradientClipValue, nameof(gradientClipValue), "Gradient clip value must not be negative (0 turns clipping off).");
        }

        // Clears the accumulated gradients of this and all following layers without
        // changing the parameters (e.g. after a mini-batch whose sample weights are all 0)
        internal void ClearGradients()
        {
            for (var layer = this; layer != null; layer = layer._next)
            {
                layer.ClearOwnGradients();
            }
        }

        private void ClearOwnGradients()
        {
            _dWeights.Clear();
            _dBias.Clear();
            _accumulatedSamples = 0;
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
            _parameterVersion++;

            ClearOwnGradients();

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
                // SIMD division gives the same result as the scalar one
                int i = 0;
                for (; i <= data.Length - Vector<double>.Count; i += Vector<double>.Count)
                {
                    (new Vector<double>(data, i) / batchSize).CopyTo(data, i);
                }
                for (; i < data.Length; i++)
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

            foreach (var (targetBlock, sourceBlock) in ParameterBlocks().Zip(source.ParameterBlocks()))
            {
                SoftUpdate(targetBlock, sourceBlock, tau);
            }
            MarkParametersChanged();
        }

        // For the changes that write the parameter blocks of the whole chain directly
        private void MarkParametersChanged()
        {
            for (var layer = this; layer != null; layer = layer._next)
            {
                layer._parameterVersion++;
            }
        }

        private static void SoftUpdate(double[] target, double[] source, double tau)
        {
            for (int i = 0; i < target.Length; i++)
            {
                target[i] = tau * source[i] + (1.0 - tau) * target[i];
            }
        }

        // The storage of the parameters of this and all following layers, in the flattened
        // layout: per layer the weights row by row, then the bias. The flattened weights and
        // SoftUpdateFrom all walk the parameters through this, so the layout is defined once.
        private IEnumerable<double[]> ParameterBlocks()
        {
            for (Layer layer = this; layer != null; layer = layer._next)
            {
                yield return layer._weights.Data;
                yield return layer._bias.Data;
            }
        }

        // Appends the parameters of this and all following layers (see ParameterBlocks)
        public void GetWeightsFlattened(List<double> buffer)
        {
            if (buffer == null)
            {
                throw new ArgumentNullException(nameof(buffer));
            }

            buffer.Capacity = Math.Max(buffer.Capacity, buffer.Count + ParameterCount);
            foreach (var block in ParameterBlocks())
            {
                buffer.AddRange(block);
            }
        }

        // Same layout as GetWeightsFlattened, in an exactly sized array
        internal double[] GetWeightsFlattened()
        {
            var weights = new double[ParameterCount];
            int offset = 0;
            foreach (var block in ParameterBlocks())
            {
                Array.Copy(block, 0, weights, offset, block.Length);
                offset += block.Length;
            }
            return weights;
        }

        // Number of weights and biases in this and all following layers
        internal int ParameterCount
        {
            get { return ParameterBlocks().Sum(block => block.Length); }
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

            foreach (var block in ParameterBlocks())
            {
                Array.Copy(weights, offset, block, 0, block.Length);
                offset += block.Length;
            }
            MarkParametersChanged();
        }
    }
}
