using System;
using System.Collections.Generic;
using System.Linq;

namespace NeuralNetwork
{
    // The base of all layer types. The layers form a singly linked list through _next, so
    // the first layer represents the whole network: Forward, Backpropagate, Optimize etc.
    // recurse into the following layers.
    // This class owns what is the same for every layer type: the chain, dropout between the
    // layers, the parameter versioning that guards the cached activations, the sample count
    // and everything that walks the parameters (Polyak averaging, flattened weights). A
    // concrete layer (see DenseLayer) implements only its own math through the
    // private protected hooks: ForwardCore, BackwardCore, its parameters and its cache.
    // Besides the parameters a layer can have statistics (BatchNormLayer): state that
    // inference needs, that Forward updates in training mode, and that has no gradient.
    //
    // A mini-batch is one matrix with one sample per column, every layer maps an
    // (NumberOfInputs x B) matrix to a (NumberOfOutputs x B) matrix.
    public abstract class Layer
    {
        public abstract int NumberOfInputs { get; }
        public abstract int NumberOfOutputs { get; }

        private Layer _next; // null for the output layer

        // Incremented whenever the parameters of this layer change (Optimize, SoftUpdateFrom,
        // SetWeightsFlattened). Forward records it next to the caches: activations computed
        // with other weights must not be backpropagated, dL/dx would mix two parameter
        // versions and the parameter gradients would belong to weights that no longer exist.
        private long _parameterVersion;
        private long _cacheVersion;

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

        // Only the layers of this assembly can derive from Layer, the hooks are not a public contract
        private protected Layer(Layer next)
        {
            _next = next;
        }

        // Appends a new dense layer to the end of the chain. Its number of inputs is the
        // number of outputs of the current last layer. Returns the FIRST layer (this), so
        // the calls can be chained: new DenseLayer(...).AddLayer(...).AddLayer(...)
        public Layer AddLayer(ActivationType activationType, int numberOfOutputs)
        {
            return AddLayer(new DenseLayer(Last.NumberOfOutputs, activationType, numberOfOutputs));
        }

        // Appends any layer (or an already linked chain of layers) to the end of the chain,
        // e.g. new Conv2DLayer(...).AddLayer(new MaxPool2DLayer(...)). Its number of inputs
        // must match the number of outputs of the current last layer. Returns the FIRST layer.
        public Layer AddLayer(Layer layer)
        {
            if (layer == null)
            {
                throw new ArgumentNullException(nameof(layer));
            }

            var last = Last;
            var problem = CheckFollows(last, layer);
            if (problem != null)
            {
                throw new ArgumentException(problem, nameof(layer));
            }
            // A layer that is already in this chain would turn the list into a cycle
            for (var added = layer; added != null; added = added._next)
            {
                for (var existing = this; existing != null; existing = existing._next)
                {
                    if (existing == added)
                    {
                        throw new ArgumentException("The layer is already part of the chain.", nameof(layer));
                    }
                }
            }

            last._next = layer;
            return this;
        }

        // Null if next can follow previous, otherwise the reason why not. The sizes must match,
        // and if both layers work on images, the shapes too: (3x4x4) and (4x4x3) have the same
        // size, but feeding one into the other would silently mix up channels and rows.
        // A layer without an image shape (dense) accepts anything of the right size.
        internal static string CheckFollows(Layer previous, Layer next)
        {
            if (next.NumberOfInputs != previous.NumberOfOutputs)
            {
                return $"The layer has {next.NumberOfInputs} inputs, but the previous layer has {previous.NumberOfOutputs} outputs.";
            }
            if (previous.OutputImage is ImageShape output && next.InputImage is ImageShape input && output != input)
            {
                return $"The layer expects {input.Channels}x{input.Height}x{input.Width} images, but the previous layer outputs {output.Channels}x{output.Height}x{output.Width}.";
            }
            return null;
        }

        // The image shape of the input and the output, null for a layer that works on plain vectors
        private protected virtual ImageShape? InputImage { get { return null; } }
        private protected virtual ImageShape? OutputImage { get { return null; } }

        private Layer Last
        {
            get
            {
                var last = this;
                while (last._next != null)
                {
                    last = last._next;
                }
                return last;
            }
        }

        public Layer Clone()
        {
            var clone = CloneCore();
            clone._next = _next?.Clone();
            return clone;
        }

        // A copy of this layer alone (parameters and optimizer state, no caches), not linked to a next layer
        private protected abstract Layer CloneCore();

        public void SetOptimizer(OptimizerType optimizerType, double? learningRate = null)
        {
            SetOptimizerCore(optimizerType, learningRate);
            if (_next != null)
            {
                _next.SetOptimizer(optimizerType, learningRate);
            }
        }

        private protected abstract void SetOptimizerCore(OptimizerType optimizerType, double? learningRate);

        public void ResetOptimizer()
        {
            ResetOptimizerCore();
            if (_next != null)
            {
                _next.ResetOptimizer();
            }
        }

        private protected abstract void ResetOptimizerCore();

        // Runs this and all following layers and returns the output of the last layer.
        // inputs: (NumberOfInputs x B), one sample per column.
        // dropout is the probability of dropping a node (0 <= dropout < 1)
        // training: the pass is part of training. Only the layers whose forward pass differs
        // between training and inference (BatchNormLayer) look at it; it is independent of
        // dropout, which the caller turns on separately.
        public Matrix Forward(Matrix inputs, double dropout = 0.0, bool training = false)
        {
            if (dropout < 0.0 || dropout >= 1.0)
            {
                throw new ArgumentOutOfRangeException(nameof(dropout), dropout, "Dropout must be in the range [0, 1).");
            }

            // ForwardCore caches what its backward pass needs and returns the unmasked output
            Matrix unmasked = ForwardCore(inputs, training);
            _cacheVersion = _parameterVersion;

            if (_next != null)
            {
                // Dropout some nodes only if the layer is not the output layer.
                // The cache keeps the unmasked activations for the gradient.

                Matrix outputs = unmasked;

                if (dropout > 0.0 && DropoutAfter)
                {
                    // Inverted dropout: kept nodes are scaled so the expected output is unchanged.
                    // A node survives with probability (1 - dropout), so E[a * mask] =
                    // (1 - dropout) * a / (1 - dropout) = a. Scaling during training means
                    // inference needs no correction.
                    // Every sample (column) gets its own mask
                    _dropoutMask = Matrix.Create(NumberOfOutputs, inputs.Columns);
                    _dropoutMask.Initialize(() => RandomGen.NextDouble() < dropout ? 0.0 : (1.0 / (1.0 - dropout)));
                    outputs = unmasked * _dropoutMask;
                }
                else
                {
                    _dropoutMask = null;
                }

                return _next.Forward(outputs, dropout, training);
            }

            return unmasked;
        }

        // Computes this layer alone: caches the values the backward pass needs and returns
        // the (NumberOfOutputs x B) output. training: see Forward.
        private protected abstract Matrix ForwardCore(Matrix inputs, bool training);

        // False for a layer whose output is its input unchanged (Flatten): the layer before
        // it has already dropped nodes, dropping again would drop twice as many as asked
        private protected virtual bool DropoutAfter { get { return true; } }

        // The number of samples (columns) of the cached Forward call, null before the first one
        private protected abstract int? CachedSamples { get; }

        // The activation of this layer, null if it has none. The output layer's activation
        // decides whether the loss can use a fused gradient.
        private protected abstract IActivation OwnActivation { get; }

        internal IActivation OutputActivation
        {
            get { return _next != null ? _next.OutputActivation : OwnActivation; }
        }

        // For the serialization and tests
        internal Layer Next { get { return _next; } }
        internal Matrix DropoutMask { get { return _dropoutMask; } }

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
                var cachedSamples = layer.CachedSamples;
                if (cachedSamples == null)
                {
                    throw new InvalidOperationException("Backpropagate needs a preceding Forward call.");
                }
                if (layer._cacheVersion != layer._parameterVersion)
                {
                    throw new InvalidOperationException("The parameters changed since the last Forward call, its cached activations are stale.");
                }
                if (cachedSamples != columns)
                {
                    throw new ArgumentException($"Expected {cachedSamples} columns (one per sample of the last Forward call), got {columns}.", paramName);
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

            return BackwardCore(outputError, _next == null && outputErrorIsPreActivation);
        }

        // Backward pass of this layer alone: accumulates the parameter gradients (summed
        // over the columns) and returns dL/dx. outputError is dL/da, or dL/dz if
        // outputErrorIsPreActivation is true (only the output layer receives that).
        private protected abstract Matrix BackwardCore(Matrix outputError, bool outputErrorIsPreActivation);

        // The cached values of the last Forward call of this and all following layers, so
        // that several forward passes (e.g. the chunks of a large batch) can be
        // backpropagated later, even if other passes ran in between. Forward allocates new
        // cache matrices every time, so a captured cache is never overwritten.
        internal sealed class ForwardCache
        {
            internal readonly List<(Layer layer, object cache, Matrix dropoutMask, long version)> Entries = new();
        }

        internal ForwardCache CaptureForwardCache()
        {
            var cache = new ForwardCache();
            for (var layer = this; layer != null; layer = layer._next)
            {
                cache.Entries.Add((layer, layer.CaptureCache(), layer._dropoutMask, layer._cacheVersion));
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
                entry.layer.RestoreCache(entry.cache);
                entry.layer._dropoutMask = entry.dropoutMask;
                entry.layer._cacheVersion = entry.version;
            }
        }

        // The values ForwardCore cached, as an opaque object for CaptureForwardCache
        private protected abstract object CaptureCache();

        // Makes the object returned by CaptureCache the cache of this layer again
        private protected abstract void RestoreCache(object cache);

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

            for (var layer = this; layer != null; layer = layer._next)
            {
                layer.OptimizeCore(batchSize, gradientClipValue);
                layer._parameterVersion++;
                layer.ClearAccumulators();
            }
        }

        // Steps the parameters of this layer alone with its accumulated gradients (sums over
        // the samples, divided by batchSize here). The caller clears the accumulators after it.
        private protected abstract void OptimizeCore(double batchSize, double gradientClipValue);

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
                layer.ClearAccumulators();
            }
        }

        private void ClearAccumulators()
        {
            ClearOwnGradients();
            _accumulatedSamples = 0;
        }

        private protected abstract void ClearOwnGradients();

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
                if (!target.HasSameArchitectureAs(from))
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
            // The statistics (batch normalization running averages) are part of what the
            // network computes at inference, so a target network must track them as well
            foreach (var (targetBlock, sourceBlock) in StatisticsBlocks().Zip(source.StatisticsBlocks()))
            {
                SoftUpdate(targetBlock, sourceBlock, tau);
            }
            MarkParametersChanged();
        }

        // The state of this and all following layers that inference uses but the optimizer
        // does not learn. It is averaged by SoftUpdateFrom, but it is not a parameter: it is
        // not in the flattened weights and has no gradient.
        private IEnumerable<double[]> StatisticsBlocks()
        {
            for (Layer layer = this; layer != null; layer = layer._next)
            {
                foreach (var block in layer.OwnStatisticsBlocks())
                {
                    yield return block;
                }
            }
        }

        // The live arrays of the statistics of this layer alone, none by default
        private protected virtual IEnumerable<double[]> OwnStatisticsBlocks()
        {
            return Enumerable.Empty<double[]>();
        }

        // True if the other layer has the same type, sizes and activation, i.e. its
        // parameter blocks have the same layout as this layer's
        private protected abstract bool HasSameArchitectureAs(Layer other);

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
        // layout: per layer its OwnParameterBlocks. The flattened weights and
        // SoftUpdateFrom all walk the parameters through this, so the layout is defined once.
        private IEnumerable<double[]> ParameterBlocks()
        {
            for (Layer layer = this; layer != null; layer = layer._next)
            {
                foreach (var block in layer.OwnParameterBlocks())
                {
                    yield return block;
                }
            }
        }

        // The parameter arrays of this layer alone (none for a layer without parameters).
        // The arrays are the live storage, not copies.
        private protected abstract IEnumerable<double[]> OwnParameterBlocks();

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
