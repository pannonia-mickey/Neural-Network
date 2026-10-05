using System;
using System.Collections.Generic;
using System.Linq;

namespace NeuralNetwork
{
    // A max pooling layer: it shrinks every channel of an image by keeping the largest value
    // of each poolSize x poolSize window. It has no parameters and no activation.
    //
    // Background: after a convolution, a large value means "the feature was found here".
    // Taking the maximum of a window keeps that information but makes it independent of the
    // exact position inside the window (a small shift of the pattern does not change the
    // output), and the smaller image means less computation and fewer weights in the layers
    // that follow. The windows move by `stride` pixels (by default poolSize, so they do not
    // overlap), and every channel is pooled separately: size = (in - poolSize) / stride + 1.
    //
    // Backward: only the largest value of a window influenced the output, so dL/dx is the
    // error of the output at the position of the maximum and zero everywhere else. A pixel
    // that is the maximum of several overlapping windows receives the sum of their errors.
    // The forward pass remembers which input element won in every window; if several are
    // equal, the first one wins. A NaN anywhere in a window makes its output NaN.
    public class MaxPool2DLayer : Layer
    {
        private readonly ImageShape _inputShape;
        private readonly ImageShape _outputShape;
        private readonly int _poolSize;
        private readonly int _stride;

        public ImageShape InputShape { get { return _inputShape; } }
        public ImageShape OutputShape { get { return _outputShape; } }
        public int PoolSize { get { return _poolSize; } }
        public int Stride { get { return _stride; } }

        public override int NumberOfInputs { get { return _inputShape.Size; } }
        public override int NumberOfOutputs { get { return _outputShape.Size; } }
        private protected override ImageShape? InputImage { get { return _inputShape; } }
        private protected override ImageShape? OutputImage { get { return _outputShape; } }

        // For every output value (row of the output matrix, column = sample) the row of the
        // input matrix that held the maximum, from the last Forward call
        private int[] _winnerCache;
        private int? _samplesCache;

        // stride: null means poolSize
        public MaxPool2DLayer(ImageShape inputShape, int poolSize, int? stride = null)
            : this(inputShape, poolSize, stride ?? poolSize, null)
        {
        }

        // Used by the public constructor, CloneCore and the deserialization
        internal MaxPool2DLayer(ImageShape inputShape, int poolSize, int stride, Layer next)
            : base(next)
        {
            inputShape.Validate(nameof(inputShape));
            if (poolSize <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(poolSize), poolSize, "Pool size must be positive.");
            }
            if (stride <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(stride), stride, "Stride must be positive.");
            }
            if (poolSize > inputShape.Height || poolSize > inputShape.Width)
            {
                throw new ArgumentException("The pool window is larger than the input.", nameof(poolSize));
            }

            _inputShape = inputShape;
            _poolSize = poolSize;
            _stride = stride;
            _outputShape = new ImageShape(inputShape.Channels,
                                          (inputShape.Height - poolSize) / stride + 1,
                                          (inputShape.Width - poolSize) / stride + 1);
        }

        private protected override Layer CloneCore()
        {
            return new MaxPool2DLayer(_inputShape, _poolSize, _stride, null);
        }

        // inputs: (NumberOfInputs x B), one image per column
        private protected override Matrix ForwardCore(Matrix inputs)
        {
            if (inputs.Rows != NumberOfInputs)
            {
                throw new ArgumentException($"Expected {NumberOfInputs} rows ({_inputShape.Channels}x{_inputShape.Height}x{_inputShape.Width} per sample), got {inputs.Rows}.", nameof(inputs));
            }

            int samples = inputs.Columns;
            var outputs = Matrix.Create(NumberOfOutputs, samples);
            var winners = new int[outputs.Data.Length];
            var source = inputs.Data;
            var target = outputs.Data;
            int channelOutputs = _outputShape.Height * _outputShape.Width;

            // The channels are independent: each writes only its own output rows. For a
            // fixed window element the B samples are contiguous in the input row, so the
            // comparison runs over them in a tight loop.
            ParallelWork.For(_inputShape.Channels, (long)NumberOfInputs * samples, channel =>
            {
                for (int oy = 0; oy < _outputShape.Height; oy++)
                {
                    for (int ox = 0; ox < _outputShape.Width; ox++)
                    {
                        int outputBase = (channel * channelOutputs + oy * _outputShape.Width + ox) * samples;
                        bool first = true;
                        for (int py = 0; py < _poolSize; py++)
                        {
                            for (int px = 0; px < _poolSize; px++)
                            {
                                int inputRow = (channel * _inputShape.Height + oy * _stride + py) * _inputShape.Width + ox * _stride + px;
                                int inputBase = inputRow * samples;
                                for (int j = 0; j < samples; j++)
                                {
                                    double value = source[inputBase + j];
                                    // A NaN in the window makes the output NaN, wherever it is
                                    if (first || value > target[outputBase + j] || double.IsNaN(value))
                                    {
                                        target[outputBase + j] = value;
                                        winners[outputBase + j] = inputRow;
                                    }
                                }
                                first = false;
                            }
                        }
                    }
                }
            });

            _winnerCache = winners;
            _samplesCache = samples;
            return outputs;
        }

        private protected override int? CachedSamples { get { return _samplesCache; } }

        // A pooling layer has no activation, so no fused output gradient applies to it
        private protected override IActivation OwnActivation { get { return null; } }

        // Every output error goes to the input element that was the maximum of its window.
        // outputErrorIsPreActivation changes nothing: there is no activation to skip.
        private protected override Matrix BackwardCore(Matrix outputError, bool outputErrorIsPreActivation)
        {
            if (outputError.Rows != NumberOfOutputs)
            {
                throw new ArgumentException($"Expected {NumberOfOutputs} rows ({_outputShape.Channels}x{_outputShape.Height}x{_outputShape.Width} per sample), got {outputError.Rows}.", nameof(outputError));
            }

            int samples = outputError.Columns;
            var inputError = Matrix.Create(NumberOfInputs, samples);
            var source = outputError.Data;
            var target = inputError.Data;
            var winners = _winnerCache;
            int channelOutputs = _outputShape.Height * _outputShape.Width;

            // The windows of one channel only touch the pixels of that channel, so the
            // channels can run in parallel; within a channel overlapping windows add up
            ParallelWork.For(_inputShape.Channels, (long)NumberOfOutputs * samples, channel =>
            {
                for (int row = channel * channelOutputs; row < (channel + 1) * channelOutputs; row++)
                {
                    for (int j = 0; j < samples; j++)
                    {
                        int i = row * samples + j;
                        target[winners[i] * samples + j] += source[i];
                    }
                }
            });

            return inputError;
        }

        private sealed class Cache
        {
            internal int[] Winners;
            internal int? Samples;
        }

        private protected override object CaptureCache()
        {
            return new Cache { Winners = _winnerCache, Samples = _samplesCache };
        }

        private protected override void RestoreCache(object cache)
        {
            var captured = (Cache)cache;
            _winnerCache = captured.Winners;
            _samplesCache = captured.Samples;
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
            return other is MaxPool2DLayer pool
                && pool._inputShape == _inputShape
                && pool._poolSize == _poolSize
                && pool._stride == _stride;
        }
    }
}
