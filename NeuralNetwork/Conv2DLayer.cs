using System;

namespace NeuralNetwork
{
    // A 2D convolution layer. The input and the output are images (see ImageShape), each
    // sample is one column of the batch matrix, laid out channel by channel, row by row.
    //
    // Background: a dense layer connects every input to every node, which for an image
    // ignores that neighbouring pixels belong together and that a pattern (an edge, a
    // corner) means the same thing wherever it appears. A convolution layer slides a small
    // kernel (kernelSize x kernelSize pixels across all input channels) over the image. At
    // every position the output channel i is the weighted sum of the patch under the kernel
    // plus its bias, a = f(K_i . patch + b_i): one dense node whose weights are SHARED by
    // all positions. Sharing keeps the number of parameters small (outputChannels *
    // inputChannels * kernelSize^2 instead of one weight per pixel pair) and makes the layer
    // detect the same feature everywhere. Every output value only sees a kernelSize x
    // kernelSize patch of its input (its receptive field), deeper layers see larger areas.
    // - stride: how many pixels the kernel moves between two positions.
    // - padding: zeros added around the image, so the kernel can also be centred on the
    //   border pixels and the output does not shrink: size = (in + 2 * padding - kernel) /
    //   stride + 1 (rounded down).
    //
    // Computation (im2col): the patches are copied into the columns of a matrix, one column
    // per (position, sample), one row per kernel element (channel, ky, kx). The kernels are
    // the rows of the weight matrix W (outputChannels x patch size), so all positions of all
    // samples are one matrix product W * columns, which the fast Matrix.Dot kernel computes.
    // The columns are ordered position-major, sample-minor, which makes the product
    // (outputChannels x positions * B) the same elements, in the same order, as the layer
    // output (outputChannels * positions x B), so no copying is needed to reshape it.
    //
    // Backward: with deltas = dL/dz laid out like the product (the same reshape),
    //   dL/dW = deltas * columnsT         (every position adds its patch, W is shared)
    //   dL/db = row sums of deltas        (the bias is shared by all positions as well)
    //   dL/dcolumns = WT * deltas         (the error of every patch element)
    // and col2im adds every patch element's error back onto the input pixel it was copied
    // from. Pixels that lie in several overlapping patches receive the sum of their errors,
    // which is the chain rule applied to "copy": the derivative of a copy is a sum.
    public class Conv2DLayer : ParametricLayer
    {
        private readonly ImageShape _inputShape;
        private readonly ImageShape _outputShape;
        private readonly int _kernelSize;
        private readonly int _stride;
        private readonly int _padding;

        // Number of values in one patch (the columns of W) and number of positions
        private readonly int _patchSize;
        private readonly int _positions;

        public ImageShape InputShape { get { return _inputShape; } }
        public ImageShape OutputShape { get { return _outputShape; } }
        public int KernelSize { get { return _kernelSize; } }
        public int Stride { get { return _stride; } }
        public int Padding { get { return _padding; } }

        public override int NumberOfInputs { get { return _inputShape.Size; } }
        public override int NumberOfOutputs { get { return _outputShape.Size; } }
        private protected override ImageShape? InputImage { get { return _inputShape; } }
        private protected override ImageShape? OutputImage { get { return _outputShape; } }

        // Values of the last Forward call: the patch matrix, z and a = f(z)
        private Matrix _columnsCache;
        private Matrix _preActivationCache;
        private Matrix _outputCache;

        public Conv2DLayer(ImageShape inputShape, int outputChannels, int kernelSize, ActivationType activationType, int stride = 1, int padding = 0)
            : this(inputShape, kernelSize, stride, padding, CreateWeights(inputShape, outputChannels, kernelSize, stride, padding),
                   Matrix.Create(outputChannels, 1), activationType,
                   OptimizerFactory.Get(OptimizerType.SGD, inputShape.Channels * kernelSize * kernelSize, outputChannels), null)
        {
            // A weight reads one patch element and feeds one output value per kernel position
            InitializeParameters(_patchSize, outputChannels * kernelSize * kernelSize);
        }

        // Checks the arguments before the constructor chain allocates anything
        private static Matrix CreateWeights(ImageShape inputShape, int outputChannels, int kernelSize, int stride, int padding)
        {
            ComputeOutputShape(inputShape, outputChannels, kernelSize, stride, padding);
            if ((long)outputChannels * inputShape.Channels * kernelSize * kernelSize > int.MaxValue)
            {
                throw new ArgumentOutOfRangeException(nameof(kernelSize), "The weights do not fit in one matrix.");
            }

            return Matrix.Create(outputChannels, inputShape.Channels * kernelSize * kernelSize);
        }

        private static ImageShape ComputeOutputShape(ImageShape inputShape, int outputChannels, int kernelSize, int stride, int padding)
        {
            inputShape.Validate(nameof(inputShape));
            if (outputChannels <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(outputChannels), outputChannels, "Number of output channels must be positive.");
            }
            if (kernelSize <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(kernelSize), kernelSize, "Kernel size must be positive.");
            }
            if (stride <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(stride), stride, "Stride must be positive.");
            }
            if (padding < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(padding), padding, "Padding must not be negative.");
            }
            // A kernel that only covers padding would see nothing but zeros. The limit also
            // keeps every index computation far from int overflow, however large the input.
            if (padding >= kernelSize)
            {
                throw new ArgumentOutOfRangeException(nameof(padding), padding, "Padding must be smaller than the kernel size.");
            }
            if ((long)inputShape.Channels * kernelSize * kernelSize > int.MaxValue)
            {
                throw new ArgumentOutOfRangeException(nameof(kernelSize), kernelSize, "A patch (inputChannels * kernelSize^2 values) must fit in one matrix column.");
            }

            long height = (long)inputShape.Height + 2L * padding - kernelSize;
            long width = (long)inputShape.Width + 2L * padding - kernelSize;
            if (height < 0 || width < 0)
            {
                throw new ArgumentException("The kernel is larger than the padded input.", nameof(kernelSize));
            }

            long outputHeight = height / stride + 1;
            long outputWidth = width / stride + 1;
            ImageShape.CheckSize(outputChannels, outputHeight, outputWidth, nameof(outputChannels));
            return new ImageShape(outputChannels, (int)outputHeight, (int)outputWidth);
        }

        // Used by the public constructor, CloneCore and the deserialization, which
        // validate the shape of the parameters here
        internal Conv2DLayer(ImageShape inputShape, int kernelSize, int stride, int padding, Matrix weights, Matrix bias,
                             ActivationType activationType, IOptimizer optimizer, Layer next)
            : base(weights, bias, activationType, optimizer, next)
        {
            _inputShape = inputShape;
            _kernelSize = kernelSize;
            _stride = stride;
            _padding = padding;
            _outputShape = ComputeOutputShape(inputShape, weights.Rows, kernelSize, stride, padding);
            _patchSize = inputShape.Channels * kernelSize * kernelSize;
            _positions = _outputShape.Height * _outputShape.Width;

            if (weights.Columns != _patchSize)
            {
                throw new ArgumentException($"Expected {_patchSize} weights per output channel (inputChannels * kernelSize^2), got {weights.Columns}.", nameof(weights));
            }
            if (bias.Rows != weights.Rows || bias.Columns != 1)
            {
                throw new ArgumentException($"Expected {weights.Rows} bias values, got {bias.Rows}x{bias.Columns}.", nameof(bias));
            }
        }

        private protected override Layer CloneCore()
        {
            return new Conv2DLayer(_inputShape, _kernelSize, _stride, _padding, _weights.Clone(), _bias.Clone(),
                                   _activationType, _optimizer.Clone(), null);
        }

        // inputs: (NumberOfInputs x B), one image per column
        private protected override Matrix ForwardCore(Matrix inputs, bool training)
        {
            if (inputs.Rows != NumberOfInputs)
            {
                throw new ArgumentException($"Expected {NumberOfInputs} rows ({_inputShape.Channels}x{_inputShape.Height}x{_inputShape.Width} per sample), got {inputs.Rows}.", nameof(inputs));
            }

            int samples = inputs.Columns;
            var columns = Im2Col(inputs);

            // (outputChannels x positions * B): the kernel of every channel at every position
            var z = Matrix.Dot(_weights, columns);
            int width = _positions * samples;
            var data = z.Data;
            for (int channel = 0; channel < _outputShape.Channels; channel++)
            {
                double bias = _bias.Data[channel];
                for (int i = channel * width; i < (channel + 1) * width; i++)
                {
                    data[i] += bias;
                }
            }

            _columnsCache = columns;
            _preActivationCache = z.Reshape(NumberOfOutputs, samples);
            _outputCache = _activation.Function(_preActivationCache);
            return _outputCache;
        }

        private protected override int? CachedSamples
        {
            get { return _preActivationCache?.Columns; }
        }

        // The patch matrix: (patchSize x positions * B), column (position * B + sample) holds
        // the patch of that sample at that position, padding stays zero
        private Matrix Im2Col(Matrix inputs)
        {
            int samples = inputs.Columns;
            int width = _positions * samples;
            var columns = Matrix.Create(_patchSize, width);
            var source = inputs.Data;
            var target = columns.Data;

            // Every row of the patch matrix is one kernel element and writes only its own
            // row. For a fixed element and position the B samples are contiguous in the
            // input row and in the patch row, so they are copied in one piece.
            ParallelWork.For(_patchSize, (long)_patchSize * width, row =>
            {
                ForEachInBounds(row, (position, inputRow) =>
                {
                    source.AsSpan(inputRow * samples, samples).CopyTo(target.AsSpan(row * width + position * samples, samples));
                });
            });

            return columns;
        }

        // The inverse of Im2Col for the gradient: adds the error of every patch element to
        // the input pixel it was copied from
        private Matrix Col2Im(Matrix columns, int samples)
        {
            int width = _positions * samples;
            var inputError = Matrix.Create(NumberOfInputs, samples);
            var source = columns.Data;
            var target = inputError.Data;
            int elements = _kernelSize * _kernelSize;

            // The patch rows of one input channel only touch the pixels of that channel, so
            // the channels can run in parallel without two threads adding to the same pixel
            ParallelWork.For(_inputShape.Channels, (long)_patchSize * width, channel =>
            {
                for (int row = channel * elements; row < (channel + 1) * elements; row++)
                {
                    ForEachInBounds(row, (position, inputRow) =>
                    {
                        var from = source.AsSpan(row * width + position * samples, samples);
                        var to = target.AsSpan(inputRow * samples, samples);
                        for (int j = 0; j < samples; j++)
                        {
                            to[j] += from[j];
                        }
                    });
                }
            });

            return inputError;
        }

        // For one kernel element (row of the patch matrix) calls action(position, inputRow)
        // for every output position where the element lies inside the image: position is
        // the index of the position, inputRow the row of the input matrix it reads
        private void ForEachInBounds(int row, Action<int, int> action)
        {
            int channel = row / (_kernelSize * _kernelSize);
            int ky = row / _kernelSize % _kernelSize;
            int kx = row % _kernelSize;

            for (int oy = 0; oy < _outputShape.Height; oy++)
            {
                int y = oy * _stride - _padding + ky;
                if (y < 0 || y >= _inputShape.Height)
                {
                    continue;
                }
                for (int ox = 0; ox < _outputShape.Width; ox++)
                {
                    int x = ox * _stride - _padding + kx;
                    if (x < 0 || x >= _inputShape.Width)
                    {
                        continue;
                    }
                    action(oy * _outputShape.Width + ox, (channel * _inputShape.Height + y) * _inputShape.Width + x);
                }
            }
        }

        private protected override Matrix BackwardCore(Matrix outputError, bool outputErrorIsPreActivation)
        {
            int samples = outputError.Columns;

            // deltas = dL/dz, laid out like the product W * columns (see the class comment)
            Matrix deltas = outputErrorIsPreActivation
                ? outputError
                : _activation.Backward(_preActivationCache, _outputCache, outputError);
            var channelDeltas = deltas.Reshape(_outputShape.Channels, _positions * samples);

            // dW += deltas * columnsT. The patch matrix is the largest matrix of the layer, and
            // AddDotTransposeB would copy it to transpose it. Taking the product the other way
            // round, columns * deltasT = dWT, only transposes the small deltas.
            _dWeights.AddTransposed(Matrix.Dot(_columnsCache, channelDeltas.Transpose()));
            _dBias.AddRowSums(channelDeltas);

            return Col2Im(Matrix.DotTransposeA(_weights, channelDeltas), samples);
        }

        private sealed class Cache
        {
            internal Matrix Columns;
            internal Matrix PreActivation;
            internal Matrix Output;
        }

        private protected override object CaptureCache()
        {
            return new Cache { Columns = _columnsCache, PreActivation = _preActivationCache, Output = _outputCache };
        }

        private protected override void RestoreCache(object cache)
        {
            var captured = (Cache)cache;
            _columnsCache = captured.Columns;
            _preActivationCache = captured.PreActivation;
            _outputCache = captured.Output;
        }

        private protected override bool HasSameArchitectureAs(Layer other)
        {
            return other is Conv2DLayer conv
                && conv._inputShape == _inputShape
                && conv.NumberOfOutputs == NumberOfOutputs
                && conv._kernelSize == _kernelSize
                && conv._stride == _stride
                && conv._padding == _padding
                && conv._activationType == _activationType;
        }
    }
}
