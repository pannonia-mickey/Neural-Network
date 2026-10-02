using NN = NeuralNetwork.NeuralNetwork;

namespace NeuralNetwork.Tests
{
    public class TrainingTests
    {
        static bool Classifies(NN network, List<(double[] input, double[] target)> data)
        {
            return data.All(d =>
            {
                var output = network.Forward(d.input);
                return Array.IndexOf(output, output.Max()) == Array.IndexOf(d.target, d.target.Max());
            });
        }

        // Two concentric rings, not linearly separable
        static List<(double[] input, double[] target)> Rings(int count, int seed)
        {
            var random = new Random(seed);
            var data = new List<(double[], double[])>();
            for (int i = 0; i < count; i++)
            {
                bool outer = i % 2 == 0;
                double radius = (outer ? 2.0 : 1.0) + (random.NextDouble() - 0.5) * 0.4;
                double angle = random.NextDouble() * 2 * Math.PI;
                data.Add((new[] { radius * Math.Cos(angle), radius * Math.Sin(angle) },
                          outer ? new[] { 1.0, 0.0 } : new[] { 0.0, 1.0 }));
            }
            return data;
        }

        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        [InlineData(3)]
        [InlineData(4)]
        [InlineData(5)]
        public void LearnsXor(int seed)
        {
            RandomGen.SetSeed(seed);
            var network = TestHelpers.CreateXorNetwork();

            var cost = network.Train(TestHelpers.XorOneHot, 1000);

            Assert.True(cost < 0.01, $"cost {cost}");
            Assert.True(Classifies(network, TestHelpers.XorOneHot));
        }

        [Fact]
        public void LearnsXorWithSigmoidAndBinaryCrossEntropy()
        {
            RandomGen.SetSeed(1);
            var network = new NN(new Layer(2, ActivationType.LEAKY_RELU, 8).AddLayer(ActivationType.SIGMOID, 1),
                                 LossType.BINARY_CROSS_ENTROPY, OptimizerType.ADAM, 0.01);
            var data = TestHelpers.XorOneHot.Select(d => (d.input, new[] { d.target[0] })).ToList();

            var cost = network.Train(data, 1000);

            Assert.True(cost > 0.0 && cost < 0.01, $"cost {cost}");
            Assert.All(data, d => Assert.Equal(d.Item2[0], Math.Round(network.Forward(d.input)[0])));
        }

        [Theory]
        [InlineData(0)]
        [InlineData(64)]
        [InlineData(30)]
        [InlineData(1)]
        public void LearnsRingsWithMiniBatches(int batchSize)
        {
            RandomGen.SetSeed(5);
            var network = new NN(new Layer(2, ActivationType.LEAKY_RELU, 16)
                                     .AddLayer(ActivationType.LEAKY_RELU, 16)
                                     .AddLayer(ActivationType.SOFTMAX, 2),
                                 LossType.MULTICLASS_CROSS_ENTROPY, OptimizerType.ADAM, 0.01);

            network.Train(Rings(200, 1), 100, batchSize: batchSize);

            Assert.True(Classifies(network, Rings(200, 2)));
        }

        [Fact]
        public void LastTrainingEpochsCountsTheEpochsRun()
        {
            var network = TestHelpers.CreateXorNetwork();

            network.Train(TestHelpers.XorOneHot, 7);
            Assert.Equal(7, network.LastTrainingEpochs);

            network.Train(TestHelpers.XorOneHot, 0);
            Assert.Equal(0, network.LastTrainingEpochs);
        }

        [Fact]
        public void TrainingStopsEarlyWhenTheCostConverges()
        {
            var network = new NN(new Layer(2, ActivationType.LINEAR, 2), LossType.MSE, OptimizerType.SGD);
            var input = new double[] { 0.5, -0.5 };
            // The target is the current output, so the gradient is zero and the cost does not change
            var data = new List<(double[], double[])> { (input, network.Forward(input)) };

            var cost = network.Train(data, 100);

            Assert.Equal(0.0, cost);
            Assert.Equal(2, network.LastTrainingEpochs);
        }

        [Fact]
        public void TrainingDoesNotReorderTheData()
        {
            var data = Rings(50, 1);
            var copy = data.ToList();

            TestHelpers.CreateXorNetwork().Train(data, 3, batchSize: 8);

            Assert.Equal(copy, data);
        }

        [Fact]
        public void SameSeedGivesSameResult()
        {
            var data = Rings(50, 1);

            double[][] Run()
            {
                RandomGen.SetSeed(11);
                var network = TestHelpers.CreateXorNetwork();
                network.Train(data, 20, dropout: 0.2, batchSize: 8);
                return TestHelpers.Outputs(network, data);
            }

            Assert.True(TestHelpers.SameOutputs(Run(), Run()));
        }
    }
}
