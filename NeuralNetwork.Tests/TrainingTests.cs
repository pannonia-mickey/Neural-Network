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
            var network = new NN(new DenseLayer(2, ActivationType.LEAKY_RELU, 8).AddLayer(ActivationType.SIGMOID, 1),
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
            var network = new NN(new DenseLayer(2, ActivationType.LEAKY_RELU, 16)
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
            var network = new NN(new DenseLayer(2, ActivationType.LINEAR, 2), LossType.MSE, OptimizerType.SGD);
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

        const double SgdLearningRate = 0.1;

        // Single linear layer with fixed parameters, trained with plain SGD on MSE
        static NN LinearSgdNetwork()
        {
            var network = new NN(new DenseLayer(2, ActivationType.LINEAR, 1), LossType.MSE, OptimizerType.SGD, SgdLearningRate);
            network.FirstLayer.AsDense().Weights[0, 0] = 0.5;
            network.FirstLayer.AsDense().Weights[0, 1] = -0.3;
            network.FirstLayer.AsDense().Bias[0, 0] = 0.1;
            return network;
        }

        static double[] Parameters(NN network)
        {
            var layer = network.FirstLayer.AsDense();
            return new[] { layer.Weights[0, 0], layer.Weights[0, 1], layer.Bias[0, 0] };
        }

        // One SGD step on the mean MSE gradient of the batch, parameters are { w0, w1, b }
        static double[] ReferenceStep(double[] p, IEnumerable<(double[] input, double[] target)> batch)
        {
            var gradient = new double[3];
            var count = 0;
            foreach (var (x, y) in batch)
            {
                var error = p[0] * x[0] + p[1] * x[1] + p[2] - y[0];
                gradient[0] += error * x[0];
                gradient[1] += error * x[1];
                gradient[2] += error;
                count++;
            }
            return p.Select((v, i) => v - SgdLearningRate * gradient[i] / count).ToArray();
        }

        static bool Close(double[] a, double[] b)
        {
            return a.Zip(b).All(p => Math.Abs(p.First - p.Second) < 1e-12);
        }

        static IEnumerable<int[]> Permutations(int[] items)
        {
            if (items.Length <= 1)
            {
                yield return items;
                yield break;
            }
            foreach (var first in items)
            {
                foreach (var rest in Permutations(items.Where(i => i != first).ToArray()))
                {
                    yield return rest.Prepend(first).ToArray();
                }
            }
        }

        // The parameters are updated after every mini-batch, and the last smaller
        // mini-batch is averaged over its own size
        [Fact]
        public void MiniBatchesUpdateAfterEveryBatch()
        {
            // Identical samples, so the shuffled order does not matter
            var sample = (input: new double[] { 1, 2 }, target: new double[] { 0.7 });
            var data = new List<(double[] input, double[] target)> { sample, sample, sample };
            var network = LinearSgdNetwork();
            var expected = ReferenceStep(ReferenceStep(Parameters(network), data.Take(2)), data.Skip(2));

            network.Train(data, 1, batchSize: 2);

            Assert.True(Close(expected, Parameters(network)), $"expected [{string.Join(", ", expected)}], got [{string.Join(", ", Parameters(network))}]");
        }

        // Every epoch visits the samples in a new uniformly random order
        [Theory]
        [InlineData(3, 1, 600)]
        [InlineData(2, 2, 400)]
        public void MiniBatchOrderIsUniformlyRandomInEveryEpoch(int samples, int epochs, int runs)
        {
            var data = new List<(double[] input, double[] target)>
            {
                (new double[] { 1, 2 }, new double[] { 0.7 }),
                (new double[] { -1, 0.5 }, new double[] { 0.2 }),
                (new double[] { 0.3, -1.5 }, new double[] { -0.4 }),
            }.Take(samples).ToList();

            // The expected parameters for every sequence of per-epoch orders
            var outcomes = new List<double[]> { Parameters(LinearSgdNetwork()) };
            for (var epoch = 0; epoch < epochs; epoch++)
            {
                outcomes = outcomes.SelectMany(p => Permutations(Enumerable.Range(0, samples).ToArray())
                    .Select(order => order.Aggregate(p, (q, i) => ReferenceStep(q, new[] { data[i] })))).ToList();
            }

            var counts = new int[outcomes.Count];
            for (var seed = 0; seed < runs; seed++)
            {
                RandomGen.SetSeed(seed);
                var network = LinearSgdNetwork();
                network.Train(data, epochs, batchSize: 1);

                var index = outcomes.FindIndex(p => Close(p, Parameters(network)));
                Assert.True(index >= 0, "the parameters do not match any sample order");
                counts[index]++;
            }

            // Each order is expected runs / outcomes.Count times
            var expectedCount = runs / (double)outcomes.Count;
            Assert.All(counts, c => Assert.InRange(c, 0.6 * expectedCount, 1.4 * expectedCount));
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
