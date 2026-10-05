using System;

namespace NeuralNetwork
{
    // An average pooling layer: it shrinks every channel of an image by replacing each
    // poolSize x poolSize window with the mean of its values. It has no parameters and no
    // activation (see Pool2DLayer for the window arithmetic).
    //
    // Background: where max pooling keeps only the strongest response of a window, the mean
    // keeps a smoothed summary of all of it. The two behave differently in training too:
    // - Forward: out = (sum of the window) / poolSize^2.
    // - Backward: every element of the window contributed to the output with the same
    //   weight 1 / poolSize^2, so dL/dx is the output error divided by poolSize^2 at every
    //   position of the window (max pooling gives the whole error to one position and zero
    //   to the others). A pixel that lies in several overlapping windows receives the sum of
    //   their shares.
    // Averaging over the whole image (poolSize = image size) is "global average pooling": it
    // turns every channel into one value and is a common replacement for flatten + dense
    // layers at the end of a convolutional network.
    public class AvgPool2DLayer : Pool2DLayer
    {
        // The backward pass needs only the number of samples, not the values
        private int? _samplesCache;

        // stride: null means poolSize
        public AvgPool2DLayer(ImageShape inputShape, int poolSize, int? stride = null)
            : this(inputShape, poolSize, stride ?? poolSize, null)
        {
        }

        // Used by the public constructor, CloneCore and the deserialization
        internal AvgPool2DLayer(ImageShape inputShape, int poolSize, int stride, Layer next)
            : base(inputShape, poolSize, stride, next)
        {
        }

        private protected override Layer CloneCore()
        {
            return new AvgPool2DLayer(_inputShape, _poolSize, _stride, null);
        }

        // inputs: (NumberOfInputs x B), one image per column
        private protected override Matrix ForwardCore(Matrix inputs, bool training)
        {
            if (inputs.Rows != NumberOfInputs)
            {
                throw new ArgumentException($"Expected {NumberOfInputs} rows ({_inputShape.Channels}x{_inputShape.Height}x{_inputShape.Width} per sample), got {inputs.Rows}.", nameof(inputs));
            }

            int samples = inputs.Columns;
            var outputs = Matrix.Create(NumberOfOutputs, samples);
            var source = inputs.Data;
            var target = outputs.Data;
            int channelOutputs = _outputShape.Height * _outputShape.Width;
            double scale = 1.0 / ((double)_poolSize * _poolSize);

            // The channels are independent: each writes only its own output rows. For a
            // fixed window element the B samples are contiguous in the input row, so the
            // window is summed one element at a time over all samples.
            ParallelWork.For(_inputShape.Channels, (long)NumberOfInputs * samples, channel =>
            {
                for (int oy = 0; oy < _outputShape.Height; oy++)
                {
                    for (int ox = 0; ox < _outputShape.Width; ox++)
                    {
                        int outputBase = (channel * channelOutputs + oy * _outputShape.Width + ox) * samples;
                        for (int py = 0; py < _poolSize; py++)
                        {
                            for (int px = 0; px < _poolSize; px++)
                            {
                                int inputRow = (channel * _inputShape.Height + oy * _stride + py) * _inputShape.Width + ox * _stride + px;
                                int inputBase = inputRow * samples;
                                for (int j = 0; j < samples; j++)
                                {
                                    target[outputBase + j] += source[inputBase + j];
                                }
                            }
                        }
                        for (int j = 0; j < samples; j++)
                        {
                            target[outputBase + j] *= scale;
                        }
                    }
                }
            });

            _samplesCache = samples;
            return outputs;
        }

        private protected override int? CachedSamples { get { return _samplesCache; } }

        // Every element of a window gets 1 / poolSize^2 of the error of its output.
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
            int channelOutputs = _outputShape.Height * _outputShape.Width;
            double scale = 1.0 / ((double)_poolSize * _poolSize);

            // The windows of one channel only touch the pixels of that channel, so the
            // channels can run in parallel; within a channel overlapping windows add up
            ParallelWork.For(_inputShape.Channels, (long)NumberOfInputs * samples, channel =>
            {
                for (int oy = 0; oy < _outputShape.Height; oy++)
                {
                    for (int ox = 0; ox < _outputShape.Width; ox++)
                    {
                        int outputBase = (channel * channelOutputs + oy * _outputShape.Width + ox) * samples;
                        for (int py = 0; py < _poolSize; py++)
                        {
                            for (int px = 0; px < _poolSize; px++)
                            {
                                int inputRow = (channel * _inputShape.Height + oy * _stride + py) * _inputShape.Width + ox * _stride + px;
                                int inputBase = inputRow * samples;
                                for (int j = 0; j < samples; j++)
                                {
                                    target[inputBase + j] += source[outputBase + j] * scale;
                                }
                            }
                        }
                    }
                }
            });

            return inputError;
        }

        private protected override object CaptureCache()
        {
            return _samplesCache;
        }

        private protected override void RestoreCache(object cache)
        {
            _samplesCache = (int?)cache;
        }
    }
}
