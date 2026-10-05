using System;
using System.Collections.Generic;
using System.Numerics;

namespace NeuralNetwork
{
    // A layer with learnable parameters: a weight matrix W (outputs x K) and a bias b
    // (outputs x 1), one activation, and the machinery that trains them: gradient
    // accumulators, the per-layer optimizer, averaging, clipping and the parameter layout.
    // What the layer computes with them is left to the subclass: a dense layer multiplies W
    // with the inputs, a convolution multiplies W with the patches of the image.
    // The row i of W (and b[i]) always belongs to output node (or channel) i, so the
    // optimizers, the flattened weights and the serialization treat every subclass the same.
    public abstract class ParametricLayer : Layer
    {
        // The accumulators have the shape of the parameters. Backward adds to them, Optimize
        // turns them into the mean gradient, steps the optimizer and clears them.
        private protected Matrix _weights;
        private protected Matrix _bias;
        private protected Matrix _dWeights;
        private protected Matrix _dBias;

        private protected readonly ActivationType _activationType;
        private protected readonly IActivation _activation;
        private protected IOptimizer _optimizer;

        // Used by the public constructors, CloneCore and the deserialization of the subclasses
        private protected ParametricLayer(Matrix weights, Matrix bias, ActivationType activationType, IOptimizer optimizer, Layer next)
            : base(next)
        {
            _weights = weights;
            _bias = bias;
            _activationType = activationType;
            _activation = ActivationFactory.Get(activationType);
            _optimizer = optimizer;

            // Matrix.Create zero-fills, so the accumulators start empty
            _dWeights = Matrix.Create(_weights.Rows, _weights.Columns);
            _dBias = Matrix.Create(_bias.Rows, _bias.Columns);
        }

        // The activation picks the weight distribution (see IActivation.InitialWeight),
        // the biases start at zero.
        // fanIn and fanOut are the number of values a weight reads from and feeds into: the
        // inputs and outputs of a dense node, but for a convolution the size of the patch and
        // the number of outputs one patch position produces.
        private protected void InitializeParameters(int fanIn, int fanOut)
        {
            _weights.Initialize(() => _activation.InitialWeight(fanIn, fanOut));
            _bias.Initialize(Initializer.Zero);
        }

        private protected override void SetOptimizerCore(OptimizerType optimizerType, double? learningRate)
        {
            _optimizer = OptimizerFactory.Get(optimizerType, _weights.Columns, _weights.Rows, learningRate);
        }

        private protected override void ResetOptimizerCore()
        {
            _optimizer.Reset();
        }

        private protected override IActivation OwnActivation { get { return _activation; } }

        // For the serialization and tests
        internal ActivationType ActivationType { get { return _activationType; } }
        internal Matrix Weights { get { return _weights; } }
        internal Matrix Bias { get { return _bias; } }
        internal IOptimizer Optimizer { get { return _optimizer; } }

        private protected override void ClearOwnGradients()
        {
            _dWeights.Clear();
            _dBias.Clear();
        }

        private protected override void OptimizeCore(double batchSize, double gradientClipValue)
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

        // The storage of the parameters, in the flattened layout: the weights row by row,
        // then the bias
        private protected override IEnumerable<double[]> OwnParameterBlocks()
        {
            yield return _weights.Data;
            yield return _bias.Data;
        }
    }
}
