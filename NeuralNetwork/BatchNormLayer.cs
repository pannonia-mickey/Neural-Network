using System;
using System.Collections.Generic;

namespace NeuralNetwork
{
    // A batch normalization layer: a = f(gamma * xhat + beta), where xhat is the input
    // normalized to mean 0 and variance 1 per feature (or per channel for an image).
    // The learnable parameters are the scale gamma (the weights, features x 1) and the shift
    // beta (the bias, features x 1), so the optimizers, clipping, averaging and the flattened
    // weights treat it like any other ParametricLayer. It has an activation like the other
    // parametric layers, which is how `convolution (LINEAR) -> batch norm (RELU)` is built.
    //
    // Two forms, one implementation:
    // - BatchNormLayer(features, activation) normalizes a vector: every feature (row) over
    //   the samples (columns) of the batch. It accepts any input of that size.
    // - BatchNormLayer(imageShape, activation) normalizes an image: every CHANNEL over the
    //   samples AND all of its positions, so one mean and one variance per channel (the
    //   kernel of a convolution is shared by the positions, so are the statistics). It
    //   keeps the image shape, so an image layer can follow and must match it.
    // A vector layer is the special case of an image with one position per channel.
    //
    // Background: while the earlier layers learn, the distribution of the inputs of a layer
    // keeps shifting and scaling under it, which forces small learning rates and a careful
    // initialization. Normalizing every feature of the batch to mean 0 and variance 1,
    //   xhat = (x - mean) / sqrt(variance + epsilon),
    // keeps the inputs of the next layer in a stable range. Forcing every feature to mean 0
    // and variance 1 would limit what the layer can express (a sigmoid fed only with such
    // values stays almost linear), so gamma and beta let the network undo it where that is
    // better: gamma = sqrt(variance) and beta = mean restore the original values. They
    // start at gamma = 1 and beta = 0. epsilon keeps the division finite for a constant
    // feature. A bias in the layer before is useless: the mean subtraction removes it, beta
    // takes its place.
    //
    // Training and inference differ. In a training pass (Forward with training = true) the
    // statistics are those of the batch in front of the layer, and every sample's output
    // depends on all the others in the batch. Inference must not: a single input has no
    // meaningful batch, and its output must not depend on what else is evaluated with it. So
    // training also keeps running averages of the batch means and variances,
    //   running = (1 - MOMENTUM) * running + MOMENTUM * batch,
    // and inference normalizes with those. They start at mean 0 and variance 1 (the
    // identity), so a layer that has not been trained yet passes its input through. The
    // running statistics are not parameters: no gradient, not in the flattened weights; but
    // a clone, the JSON and SoftUpdateFrom carry them, since the inference output needs them.
    // The variance everywhere is the biased one (divided by N, not N - 1).
    // A training pass over one value per feature (one sample of a vector, which also is the
    // last mini-batch when the batch size does not divide the training set) has no batch
    // statistics: the variance would be 0 and xhat = 0, the output just beta, and the
    // running averages would be pulled towards a single sample. So such a pass behaves like
    // inference: it normalizes with the running statistics, leaves them unchanged and
    // backpropagates through them as constants. NeuralNetwork splits a mini-batch into
    // chunks of about equal size, so this only happens to a whole mini-batch of one sample,
    // and the statistics are otherwise those of a chunk (a "ghost batch").
    //
    // Backward, per feature with N values (samples * positions), d = dL/dz, g = gamma and
    // inv = 1 / sqrt(variance + epsilon):
    //   dL/dgamma = sum(d * xhat)       dL/dbeta = sum(d)
    // Training: mean and variance are themselves functions of x, so every input also
    // influences the others through them. The chain rule through both gives
    //   dL/dx = g * inv * (d - mean(d) - xhat * mean(d * xhat))
    // (the gradient with its mean and its component along xhat removed: shifting or scaling
    // all the inputs of a feature together changes nothing, so the gradient has none).
    // Inference: the statistics are constants, so dL/dx = g * inv * d.
    public class BatchNormLayer : ParametricLayer
    {
        // The weight of the current batch in the running averages (PyTorch's convention)
        const double MOMENTUM = 0.1;
        const double EPSILON = 1e-5;

        private readonly ImageShape _shape;
        private readonly bool _isImage;
        // Number of values one feature (channel) has per sample
        private readonly int _positions;

        // Inference statistics, one value per feature (channel)
        private readonly double[] _runningMean;
        private readonly double[] _runningVariance;

        // (features x 1 x 1) for the vector form. Only the image form (IsImage) constrains
        // the layers around it to this shape, the vector form fits anything of its size.
        public ImageShape InputShape { get { return _shape; } }
        public bool IsImage { get { return _isImage; } }

        public override int NumberOfInputs { get { return _shape.Size; } }
        public override int NumberOfOutputs { get { return _shape.Size; } }
        private protected override ImageShape? InputImage { get { return _isImage ? _shape : null; } }
        private protected override ImageShape? OutputImage { get { return _isImage ? _shape : null; } }

        // For the serialization and tests
        internal double[] RunningMean { get { return _runningMean; } }
        internal double[] RunningVariance { get { return _runningVariance; } }

        // Values of the last Forward call: xhat, z, a = f(z), 1 / sqrt(variance + epsilon) per
        // feature and whether the batch statistics were used. A captured cache keeps its own
        // inverse deviations, so the running statistics changing later does not matter.
        private Matrix _normalizedCache;
        private Matrix _preActivationCache;
        private Matrix _outputCache;
        private double[] _inverseDeviationCache;
        private bool _trainingCache;

        // Normalizes a vector of `features` values over the batch
        public BatchNormLayer(int features, ActivationType activationType)
            : this(VectorShape(features), false, activationType)
        {
        }

        // Normalizes every channel of an image over the batch and the pixels
        public BatchNormLayer(ImageShape inputShape, ActivationType activationType)
            : this(inputShape, true, activationType)
        {
        }

        private BatchNormLayer(ImageShape shape, bool isImage, ActivationType activationType)
            : this(shape, isImage, Ones(shape), Matrix.Create(shape.Channels, 1), new double[shape.Channels],
                   Filled(shape.Channels, 1.0), activationType, OptimizerFactory.Get(OptimizerType.SGD, 1, shape.Channels), null)
        {
        }

        private static ImageShape VectorShape(int features)
        {
            if (features <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(features), features, "Number of features must be positive.");
            }
            return new ImageShape(features, 1, 1);
        }

        // gamma starts at 1. Checks the shape before the constructor chain allocates anything.
        private static Matrix Ones(ImageShape shape)
        {
            shape.Validate(nameof(shape));
            return Matrix.Create(shape.Channels, 1).Initialize(() => 1.0);
        }

        private static double[] Filled(int length, double value)
        {
            var array = new double[length];
            Array.Fill(array, value);
            return array;
        }

        // Used by the private constructor, CloneCore and the deserialization, which validate
        // the shape of the parameters and of the statistics here
        internal BatchNormLayer(ImageShape shape, bool isImage, Matrix scale, Matrix shift, double[] runningMean,
                                double[] runningVariance, ActivationType activationType, IOptimizer optimizer, Layer next)
            : base(scale, shift, activationType, optimizer, next)
        {
            shape.Validate(nameof(shape));
            if (!isImage && (shape.Height != 1 || shape.Width != 1))
            {
                throw new ArgumentException("A vector has one position per feature.", nameof(shape));
            }
            if (scale.Rows != shape.Channels || scale.Columns != 1)
            {
                throw new ArgumentException($"Expected {shape.Channels} scale values, got {scale.Rows}x{scale.Columns}.", nameof(scale));
            }
            if (shift.Rows != shape.Channels || shift.Columns != 1)
            {
                throw new ArgumentException($"Expected {shape.Channels} shift values, got {shift.Rows}x{shift.Columns}.", nameof(shift));
            }
            if (runningMean.Length != shape.Channels || runningVariance.Length != shape.Channels)
            {
                throw new ArgumentException($"Expected {shape.Channels} running means and variances, got {runningMean.Length} and {runningVariance.Length}.", nameof(runningMean));
            }

            _shape = shape;
            _isImage = isImage;
            _positions = shape.Height * shape.Width;
            _runningMean = runningMean;
            _runningVariance = runningVariance;
        }

        private protected override Layer CloneCore()
        {
            return new BatchNormLayer(_shape, _isImage, _weights.Clone(), _bias.Clone(), (double[])_runningMean.Clone(),
                                      (double[])_runningVariance.Clone(), _activationType, _optimizer.Clone(), null);
        }

        // inputs: (NumberOfInputs x B), one sample per column.
        // A feature (channel) is a contiguous block of the row-major storage: its rows
        // (positions of them) times the B samples, so its statistics are one pass over a span.
        private protected override Matrix ForwardCore(Matrix inputs, bool training)
        {
            if (inputs.Rows != NumberOfInputs)
            {
                throw new ArgumentException($"Expected {NumberOfInputs} rows, got {inputs.Rows}.", nameof(inputs));
            }

            int samples = inputs.Columns;
            int count = _positions * samples; // values per feature
            // With a single value per feature there is nothing to take statistics of
            bool batchStatistics = training && count > 1;
            var normalized = Matrix.Create(NumberOfOutputs, samples);
            var z = Matrix.Create(NumberOfOutputs, samples);
            var inverseDeviation = new double[_shape.Channels];
            var source = inputs.Data;
            var xhat = normalized.Data;
            var target = z.Data;

            // The features are independent: each reads and writes only its own block and its
            // own entries of the statistics
            ParallelWork.For(_shape.Channels, (long)NumberOfInputs * samples, channel =>
            {
                int from = channel * count;
                int to = from + count;
                double mean, variance;

                if (batchStatistics)
                {
                    double sum = 0.0;
                    for (int i = from; i < to; i++)
                    {
                        sum += source[i];
                    }
                    mean = sum / count;

                    // Two passes: the one-pass E[x^2] - mean^2 loses precision when the
                    // mean is large compared to the spread
                    double squares = 0.0;
                    for (int i = from; i < to; i++)
                    {
                        double deviation = source[i] - mean;
                        squares += deviation * deviation;
                    }
                    variance = squares / count;

                    _runningMean[channel] = (1.0 - MOMENTUM) * _runningMean[channel] + MOMENTUM * mean;
                    _runningVariance[channel] = (1.0 - MOMENTUM) * _runningVariance[channel] + MOMENTUM * variance;
                }
                else
                {
                    mean = _runningMean[channel];
                    variance = _runningVariance[channel];
                }

                double inverse = 1.0 / Math.Sqrt(variance + EPSILON);
                inverseDeviation[channel] = inverse;
                double scale = _weights.Data[channel];
                double shift = _bias.Data[channel];
                for (int i = from; i < to; i++)
                {
                    double value = (source[i] - mean) * inverse;
                    xhat[i] = value;
                    target[i] = scale * value + shift;
                }
            });

            _normalizedCache = normalized;
            _preActivationCache = z;
            _inverseDeviationCache = inverseDeviation;
            _trainingCache = batchStatistics;
            _outputCache = _activation.Function(z);
            return _outputCache;
        }

        private protected override int? CachedSamples
        {
            get { return _preActivationCache?.Columns; }
        }

        // outputError is dL/da of this layer (one column per sample). If
        // outputErrorIsPreActivation is true it is already dL/dz, so the activation
        // derivative is skipped. Accumulates dgamma and dbeta and returns dL/dx.
        private protected override Matrix BackwardCore(Matrix outputError, bool outputErrorIsPreActivation)
        {
            Matrix deltas = outputErrorIsPreActivation
                ? outputError
                : _activation.Backward(_preActivationCache, _outputCache, outputError);

            int samples = outputError.Columns;
            int count = _positions * samples;
            var inputError = Matrix.Create(NumberOfInputs, samples);
            var d = deltas.Data;
            var xhat = _normalizedCache.Data;
            var target = inputError.Data;
            var inverseDeviation = _inverseDeviationCache;
            bool batchStatistics = _trainingCache;

            // Every feature touches only its block and its own entry of the accumulators
            ParallelWork.For(_shape.Channels, (long)NumberOfInputs * samples, channel =>
            {
                int from = channel * count;
                int to = from + count;

                double sumDelta = 0.0;
                double sumDeltaXhat = 0.0;
                for (int i = from; i < to; i++)
                {
                    sumDelta += d[i];
                    sumDeltaXhat += d[i] * xhat[i];
                }
                _dBias.Data[channel] += sumDelta;
                _dWeights.Data[channel] += sumDeltaXhat;

                double factor = _weights.Data[channel] * inverseDeviation[channel];
                if (batchStatistics)
                {
                    double meanDelta = sumDelta / count;
                    double meanDeltaXhat = sumDeltaXhat / count;
                    for (int i = from; i < to; i++)
                    {
                        target[i] = factor * (d[i] - meanDelta - xhat[i] * meanDeltaXhat);
                    }
                }
                else
                {
                    for (int i = from; i < to; i++)
                    {
                        target[i] = factor * d[i];
                    }
                }
            });

            return inputError;
        }

        private sealed class Cache
        {
            internal Matrix Normalized;
            internal Matrix PreActivation;
            internal Matrix Output;
            internal double[] InverseDeviation;
            internal bool Training;
        }

        private protected override object CaptureCache()
        {
            return new Cache
            {
                Normalized = _normalizedCache,
                PreActivation = _preActivationCache,
                Output = _outputCache,
                InverseDeviation = _inverseDeviationCache,
                Training = _trainingCache,
            };
        }

        private protected override void RestoreCache(object cache)
        {
            var captured = (Cache)cache;
            _normalizedCache = captured.Normalized;
            _preActivationCache = captured.PreActivation;
            _outputCache = captured.Output;
            _inverseDeviationCache = captured.InverseDeviation;
            _trainingCache = captured.Training;
        }

        private protected override IEnumerable<double[]> OwnStatisticsBlocks()
        {
            yield return _runningMean;
            yield return _runningVariance;
        }

        private protected override bool HasSameArchitectureAs(Layer other)
        {
            return other is BatchNormLayer norm
                && norm._shape == _shape
                && norm._isImage == _isImage
                && norm._activationType == _activationType;
        }
    }
}
