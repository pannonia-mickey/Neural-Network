using System;
using System.Collections.Generic;
using System.Linq;

namespace NeuralNetwork
{
    // Turns an image into a plain vector, e.g. between the convolutional part of a network
    // and its dense layers. It has no parameters, no activation and does no work: an image is
    // already one column of the batch matrix, laid out channel by channel, row by row (see
    // ImageShape), which is exactly the vector a dense layer expects. So the forward pass
    // and the backward pass return the matrix they receive.
    //
    // What the layer does is mark the boundary: its input must be an image of the given
    // shape (the chain rejects a layer in front of it whose output has another shape, even
    // one with the same number of values), and its output has no shape, so whatever follows
    // accepts any vector of the right size.
    public class FlattenLayer : Layer
    {
        private readonly ImageShape _inputShape;

        public ImageShape InputShape { get { return _inputShape; } }

        public override int NumberOfInputs { get { return _inputShape.Size; } }
        public override int NumberOfOutputs { get { return _inputShape.Size; } }
        private protected override ImageShape? InputImage { get { return _inputShape; } }

        // The output is the input unchanged, and the layer in front has already dropped
        // nodes from it: another mask would drop twice as many as the caller asked for
        private protected override bool DropoutAfter { get { return false; } }

        private int? _samplesCache;

        public FlattenLayer(ImageShape inputShape)
            : this(inputShape, null)
        {
        }

        // Used by the public constructor, CloneCore and the deserialization
        internal FlattenLayer(ImageShape inputShape, Layer next)
            : base(next)
        {
            inputShape.Validate(nameof(inputShape));
            _inputShape = inputShape;
        }

        private protected override Layer CloneCore()
        {
            return new FlattenLayer(_inputShape, null);
        }

        private protected override Matrix ForwardCore(Matrix inputs, bool training)
        {
            if (inputs.Rows != NumberOfInputs)
            {
                throw new ArgumentException($"Expected {NumberOfInputs} rows ({_inputShape.Channels}x{_inputShape.Height}x{_inputShape.Width} per sample), got {inputs.Rows}.", nameof(inputs));
            }

            _samplesCache = inputs.Columns;
            return inputs;
        }

        private protected override int? CachedSamples { get { return _samplesCache; } }

        private protected override IActivation OwnActivation { get { return null; } }

        // outputErrorIsPreActivation changes nothing: there is no activation to skip
        private protected override Matrix BackwardCore(Matrix outputError, bool outputErrorIsPreActivation)
        {
            if (outputError.Rows != NumberOfOutputs)
            {
                throw new ArgumentException($"Expected {NumberOfOutputs} rows, got {outputError.Rows}.", nameof(outputError));
            }

            return outputError;
        }

        private protected override object CaptureCache()
        {
            return _samplesCache;
        }

        private protected override void RestoreCache(object cache)
        {
            _samplesCache = (int?)cache;
        }

        // There is nothing to learn: no optimizer, no gradients, no parameters
        private protected override void SetOptimizerCore(OptimizerType optimizerType, double? learningRate) { }
        private protected override void ResetOptimizerCore() { }
        private protected override void OptimizeCore(double batchSize, double gradientClipValue) { }
        private protected override void ClearOwnGradients() { }

        private protected override IEnumerable<double[]> OwnParameterBlocks()
        {
            return Enumerable.Empty<double[]>();
        }

        private protected override bool HasSameArchitectureAs(Layer other)
        {
            return other is FlattenLayer flatten && flatten._inputShape == _inputShape;
        }
    }
}
