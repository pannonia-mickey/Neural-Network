using NN = NeuralNetwork.NeuralNetwork;

namespace NeuralNetwork.Tests
{
    // A mini-batch goes through the layers as one matrix, one sample per column. Every
    // column must give the same result as a separate pass with that sample alone.
    public class BatchTests
    {
        const double Tolerance = 1e-12;

        static List<(double[] input, double[] target)> Samples(int count, int inputs, int outputs, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ =>
            {
                var input = Enumerable.Range(0, inputs).Select(_ => random.NextDouble() * 2 - 1).ToArray();
                var target = new double[outputs];
                target[random.Next(outputs)] = 1.0;
                return (input, target);
            }).ToList();
        }

        static void AssertClose(double[] expected, double[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.Equal(expected[i], actual[i], Tolerance * Math.Max(1.0, Math.Abs(expected[i])));
            }
        }

        static Matrix Gradient(LossType lossType, bool fused, Matrix outputs, Matrix targets)
        {
            var lossFunction = LossFunctionFactory.Get(lossType);
            return fused ? NN.FusedOutputGradient(lossFunction, outputs, targets) : lossFunction.Gradient(outputs, targets);
        }

        [Theory]
        [InlineData(ActivationType.SOFTMAX, LossType.MULTICLASS_CROSS_ENTROPY, true)]
        [InlineData(ActivationType.SOFTMAX, LossType.MSE, false)]
        [InlineData(ActivationType.SIGMOID, LossType.BINARY_CROSS_ENTROPY, true)]
        [InlineData(ActivationType.LINEAR, LossType.HUBER, false)]
        public void BatchMatchesSeparateSamples(ActivationType outputActivation, LossType lossType, bool fused)
        {
            RandomGen.SetSeed(1);
            var separate = new DenseLayer(3, ActivationType.TANH, 6).AddLayer(ActivationType.GELU, 5).AddLayer(outputActivation, 3);
            separate.SetOptimizer(OptimizerType.SGD, 0.1);
            var batched = separate.Clone();
            var samples = Samples(7, 3, 3, 2);

            var separateOutputs = new List<double[]>();
            var separateInputErrors = new List<double[]>();
            foreach (var (input, target) in samples)
            {
                var output = separate.Forward(Matrix.ConvertToMatrix(input));
                separateOutputs.Add(output.ConvertToArray());
                var dError = Gradient(lossType, fused, output, Matrix.ConvertToMatrix(target));
                separateInputErrors.Add(separate.Backpropagate(dError, fused).ConvertToArray());
            }
            separate.Optimize(samples.Count);

            var inputs = Matrix.FromColumns(3, samples.Count, j => samples[j].input);
            var targets = Matrix.FromColumns(3, samples.Count, j => samples[j].target);
            var outputs = batched.Forward(inputs);
            var inputErrors = batched.Backpropagate(Gradient(lossType, fused, outputs, targets), fused);
            batched.Optimize(samples.Count);

            for (int j = 0; j < samples.Count; j++)
            {
                AssertClose(separateOutputs[j], outputs.Column(j));
                AssertClose(separateInputErrors[j], inputErrors.Column(j));
            }
            AssertClose(separate.GetWeightsFlattened(), batched.GetWeightsFlattened());
        }

        [Fact]
        public void EverySampleGetsItsOwnDropoutMask()
        {
            RandomGen.SetSeed(3);
            var layer = new DenseLayer(1, ActivationType.LINEAR, 50).AddLayer(ActivationType.LINEAR, 1);

            layer.Forward(Matrix.FromColumns(1, 4, _ => new[] { 1.0 }), 0.5);

            Assert.Equal(4, layer.DropoutMask.Columns);
            var columns = Enumerable.Range(0, 4).Select(j => layer.DropoutMask.Column(j)).ToList();
            Assert.Contains(columns.Skip(1), c => !c.SequenceEqual(columns[0]));
        }

        // More samples than one chunk, so the mini-batch is split; the step must be the same
        // as accumulating every sample separately
        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void TrainingMatchesPerSampleAccumulation(bool weighted)
        {
            RandomGen.SetSeed(4);
            var network = new NN(new DenseLayer(4, ActivationType.RELU, 8).AddLayer(ActivationType.SOFTMAX, 3),
                                 LossType.MULTICLASS_CROSS_ENTROPY, OptimizerType.SGD, 0.1);
            var reference = network.Clone().FirstLayer;
            var samples = Samples(150, 4, 3, 5);
            var weights = samples.Select((_, i) => 0.5 + i % 3).ToArray();

            if (weighted)
            {
                network.TrainWeighted(samples.Select((s, i) => (s.input, s.target, weights[i])).ToList(), 1);
            }
            else
            {
                network.Train(samples, 1);
            }

            for (int i = 0; i < samples.Count; i++)
            {
                var output = reference.Forward(Matrix.ConvertToMatrix(samples[i].input));
                var dError = Gradient(LossType.MULTICLASS_CROSS_ENTROPY, true, output, Matrix.ConvertToMatrix(samples[i].target));
                if (weighted)
                {
                    dError = dError * weights[i];
                }
                reference.Backpropagate(dError, true);
            }
            reference.Optimize(weighted ? weights.Sum() : samples.Count);

            AssertClose(reference.GetWeightsFlattened(), network.GetWeightsFlattened());
        }
    }
}
