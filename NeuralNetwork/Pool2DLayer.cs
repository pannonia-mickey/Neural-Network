using System;
using System.Collections.Generic;
using System.Linq;

namespace NeuralNetwork
{
    // What the pooling layers share: they slide a poolSize x poolSize window over every
    // channel of an image separately, moving by `stride` pixels, and replace each window by
    // one value (the maximum, the average). So the output has the same number of channels
    // and size = (in - poolSize) / stride + 1 rows and columns. A pooling layer has no
    // parameters and no activation, there is nothing to learn: the optimizer hooks do nothing.
    // The constructor is private protected, only this assembly can add pooling types.
    public abstract class Pool2DLayer : Layer
    {
        private protected readonly ImageShape _inputShape;
        private protected readonly ImageShape _outputShape;
        private protected readonly int _poolSize;
        private protected readonly int _stride;

        public ImageShape InputShape { get { return _inputShape; } }
        public ImageShape OutputShape { get { return _outputShape; } }
        public int PoolSize { get { return _poolSize; } }
        public int Stride { get { return _stride; } }

        public override int NumberOfInputs { get { return _inputShape.Size; } }
        public override int NumberOfOutputs { get { return _outputShape.Size; } }
        private protected override ImageShape? InputImage { get { return _inputShape; } }
        private protected override ImageShape? OutputImage { get { return _outputShape; } }

        // Used by the public constructors, CloneCore and the deserialization of the subclasses
        private protected Pool2DLayer(ImageShape inputShape, int poolSize, int stride, Layer next)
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

        // A pooling layer has no activation, so no fused output gradient applies to it
        private protected override IActivation OwnActivation { get { return null; } }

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
            return other.GetType() == GetType()
                && other is Pool2DLayer pool
                && pool._inputShape == _inputShape
                && pool._poolSize == _poolSize
                && pool._stride == _stride;
        }
    }
}
