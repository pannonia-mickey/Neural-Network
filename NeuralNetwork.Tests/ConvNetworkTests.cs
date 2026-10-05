using System.Text.Json.Nodes;
using NN = NeuralNetwork.NeuralNetwork;

namespace NeuralNetwork.Tests
{
    // Convolution and pooling layers inside a network: training, the chain operations that
    // walk the layers (clone, averaging, flattened weights, the low-level API) and the JSON
    public class ConvNetworkTests
    {
        // (2x4x4) -> convolution 3 channels, padding 1 -> (3x4x4) -> pooling -> (3x2x2) -> dense 2
        internal static Layer ConvStack()
        {
            return new Conv2DLayer(new ImageShape(2, 4, 4), 3, 3, ActivationType.TANH, padding: 1)
                .AddLayer(new MaxPool2DLayer(new ImageShape(3, 4, 4), 2))
                .AddLayer(ActivationType.LINEAR, 2);
        }

        static NN CreateNetwork(OptimizerType optimizer = OptimizerType.SGD, double? learningRate = null)
        {
            return new NN(ConvStack(), LossType.MSE, optimizer, learningRate);
        }

        static List<double[]> RandomInputs(int count, int size, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count)
                .Select(_ => Enumerable.Range(0, size).Select(__ => random.NextDouble() * 2.0 - 1.0).ToArray())
                .ToList();
        }

        // A vertical or a horizontal bar on a noisy 6x6 image
        internal static List<(double[] input, double[] target)> BarImages(int count, int seed)
        {
            var random = new Random(seed);
            var data = new List<(double[], double[])>();
            for (int n = 0; n < count; n++)
            {
                bool vertical = n % 2 == 0;
                int position = random.Next(6);
                var image = new double[36];
                for (int y = 0; y < 6; y++)
                {
                    for (int x = 0; x < 6; x++)
                    {
                        bool onBar = vertical ? x == position : y == position;
                        image[y * 6 + x] = (onBar ? 1.0 : 0.0) + 0.2 * (random.NextDouble() - 0.5);
                    }
                }
                data.Add((image, vertical ? new double[] { 1, 0 } : new double[] { 0, 1 }));
            }
            return data;
        }

        [Fact]
        public void LearnsToTellBarsApart()
        {
            RandomGen.SetSeed(21);
            var network = new NN(
                new Conv2DLayer(new ImageShape(1, 6, 6), 4, 3, ActivationType.RELU)
                    .AddLayer(new MaxPool2DLayer(new ImageShape(4, 4, 4), 2))
                    .AddLayer(ActivationType.SOFTMAX, 2),
                LossType.MULTICLASS_CROSS_ENTROPY, OptimizerType.ADAM, 0.01);
            var training = BarImages(80, 1);
            var test = BarImages(40, 2);

            network.Train(training, 1);
            double before = Cost(network, training);
            network.Train(training, 60, batchSize: 16);
            double after = Cost(network, training);

            Assert.True(after < before / 5, $"cost {before} -> {after}");
            Assert.True(Accuracy(network, test) >= 0.95, $"accuracy {Accuracy(network, test)}");
        }

        static double Cost(NN network, List<(double[] input, double[] target)> data)
        {
            return data.Average(d => TestHelpers.ReferenceLoss(LossType.MULTICLASS_CROSS_ENTROPY, network.Forward(d.input), d.target));
        }

        static double Accuracy(NN network, List<(double[] input, double[] target)> data)
        {
            int correct = data.Count(d =>
            {
                var output = network.Forward(d.input);
                return Array.IndexOf(output, output.Max()) == Array.IndexOf(d.target, d.target.Max());
            });
            return (double)correct / data.Count;
        }

        [Fact]
        public void CloneIsAnIndependentCopy()
        {
            RandomGen.SetSeed(22);
            var original = CreateNetwork();
            var clone = original.Clone();
            var inputs = RandomInputs(3, 32, 1);

            Assert.True(TestHelpers.SameOutputs(inputs.Select(original.Forward).ToArray(), inputs.Select(clone.Forward).ToArray()));

            original.Train(inputs.Select(i => (i, new double[] { 1, -1 })).ToList(), 5);

            Assert.False(TestHelpers.SameOutputs(inputs.Select(original.Forward).ToArray(), inputs.Select(clone.Forward).ToArray()));
        }

        [Fact]
        public void FlattenedWeightsRoundTrip()
        {
            RandomGen.SetSeed(23);
            var source = CreateNetwork();
            var target = CreateNetwork();
            var inputs = RandomInputs(3, 32, 2);

            var weights = source.GetWeightsFlattened();
            // convolution 3 * (2 * 3 * 3) + 3, dense 2 * 12 + 2; the pooling layer has none
            Assert.Equal(3 * 18 + 3 + 2 * 12 + 2, weights.Length);
            int offset = 0;
            target.SetWeightsFlattened(weights, ref offset);

            Assert.Equal(weights.Length, offset);
            Assert.True(TestHelpers.SameOutputs(inputs.Select(source.Forward).ToArray(), inputs.Select(target.Forward).ToArray()));
        }

        [Fact]
        public void SoftUpdateMovesTheParametersTowardsTheSource()
        {
            RandomGen.SetSeed(24);
            var source = CreateNetwork();
            var target = CreateNetwork();
            var before = target.GetWeightsFlattened();
            var sourceWeights = source.GetWeightsFlattened();

            target.SoftUpdateFrom(source, 0.25);

            var after = target.GetWeightsFlattened();
            for (int i = 0; i < after.Length; i++)
            {
                Assert.Equal(0.25 * sourceWeights[i] + 0.75 * before[i], after[i], 1e-12);
            }
        }

        [Fact]
        public void SoftUpdateRejectsADifferentConvolution()
        {
            var target = CreateNetwork();

            var otherKernel = new NN(
                new Conv2DLayer(new ImageShape(2, 4, 4), 3, 1, ActivationType.TANH)
                    .AddLayer(new MaxPool2DLayer(new ImageShape(3, 4, 4), 2))
                    .AddLayer(ActivationType.LINEAR, 2),
                LossType.MSE, OptimizerType.SGD);
            var otherType = new NN(new DenseLayer(32, ActivationType.TANH, 12).AddLayer(ActivationType.LINEAR, 2), LossType.MSE, OptimizerType.SGD);

            Assert.Throws<ArgumentException>(() => target.SoftUpdateFrom(otherKernel, 0.5));
            Assert.Throws<ArgumentException>(() => target.SoftUpdateFrom(otherType, 0.5));
        }

        // More samples than one chunk go through the layers in several passes, whose caches
        // (patch matrices, pooling winners) are restored for the backward pass later
        [Fact]
        public void LowLevelApiMatchesTrainOnGradientsAcrossChunks()
        {
            RandomGen.SetSeed(25);
            var stepwise = CreateNetwork();
            var combined = stepwise.Clone();
            var random = new Random(10);
            var inputs = RandomInputs(150, 32, 3);
            var gradients = inputs.Select(_ => new double[] { random.NextDouble() - 0.5, random.NextDouble() - 0.5 }).ToList();

            stepwise.ForwardTraining(inputs);
            stepwise.Backpropagate(gradients);
            stepwise.ApplyGradients();
            combined.TrainOnGradients(inputs.Zip(gradients, (i, g) => (i, g)).ToList());

            var a = stepwise.GetWeightsFlattened();
            var b = combined.GetWeightsFlattened();
            for (int i = 0; i < a.Length; i++)
            {
                Assert.Equal(a[i], b[i], 1e-12);
            }
        }

        [Fact]
        public void TrainsWithDropoutBetweenTheImageLayers()
        {
            RandomGen.SetSeed(26);
            var network = CreateNetwork(OptimizerType.ADAM, 0.01);
            var data = RandomInputs(20, 32, 4).Select(i => (i, new double[] { 1, -1 })).ToList();

            double cost = network.Train(data, 5, dropout: 0.3, batchSize: 8, gradientClipValue: 1.0);

            Assert.True(double.IsFinite(cost));
            Assert.All(network.GetWeightsFlattened(), w => Assert.True(double.IsFinite(w)));
        }

        [Fact]
        public void AddLayerValidatesTheChain()
        {
            var first = new Conv2DLayer(new ImageShape(1, 4, 4), 2, 3, ActivationType.RELU); // 2 x 2 x 2 = 8 outputs

            Assert.Throws<ArgumentNullException>(() => first.AddLayer((Layer)null));
            Assert.Throws<ArgumentException>(() => first.AddLayer(new DenseLayer(9, ActivationType.RELU, 2)));
            Assert.Throws<ArgumentException>(() => first.AddLayer(new MaxPool2DLayer(new ImageShape(2, 4, 4), 2)));

            // Same size as the 2x2x2 output, but the channels and the rows would be mixed up
            var mixedUp = Assert.Throws<ArgumentException>(() => first.AddLayer(new MaxPool2DLayer(new ImageShape(1, 4, 2), 2)));
            Assert.Contains("expects 1x4x2", mixedUp.Message);

            var chain = first.AddLayer(new MaxPool2DLayer(new ImageShape(2, 2, 2), 2)); // 2 x 1 x 1 = 2 outputs
            Assert.Same(first, chain);
            Assert.Equal(2, chain.NetworkOutputs);
            // Adding a layer that is already linked would make the chain a cycle
            Assert.Throws<ArgumentException>(() => chain.AddLayer(first));
        }

        // The caches of the image layers go stale like the dense ones when the weights change
        [Fact]
        public void BackpropagateRejectsCachesFromBeforeAnOptimizeStep()
        {
            RandomGen.SetSeed(31);
            var layer = ConvStack();
            layer.Forward(Matrix.ConvertToMatrix(RandomInputs(1, 32, 8)[0]));
            layer.Backpropagate(Matrix.Create(2, 1));
            layer.Optimize(1);

            Assert.Throws<InvalidOperationException>(() => layer.Backpropagate(Matrix.Create(2, 1)));
        }

        // The pooling layer is the output layer: no activation, so no fused output gradient
        [Fact]
        public void PoolingAsTheOutputLayerTrains()
        {
            RandomGen.SetSeed(27);
            var network = new NN(
                new Conv2DLayer(new ImageShape(1, 3, 3), 2, 3, ActivationType.LINEAR, padding: 1)
                    .AddLayer(new MaxPool2DLayer(new ImageShape(2, 3, 3), 3)),
                LossType.MULTICLASS_CROSS_ENTROPY, OptimizerType.SGD);

            var cost = network.Train(new List<(double[], double[])> { (new double[9], new double[] { 1, 0 }) }, 1);

            Assert.True(double.IsFinite(cost));
        }

        // Serialization

        [Fact]
        public void JsonRoundTripKeepsTheLayersAndTheOutputs()
        {
            RandomGen.SetSeed(28);
            var original = new NN(
                new Conv2DLayer(new ImageShape(2, 5, 6), 3, 3, ActivationType.GELU, stride: 2, padding: 1)
                    .AddLayer(new MaxPool2DLayer(new ImageShape(3, 3, 3), 2, 1))
                    .AddLayer(ActivationType.SOFTMAX, 2),
                LossType.MULTICLASS_CROSS_ENTROPY, OptimizerType.ADAM, 0.02);
            var inputs = RandomInputs(3, 60, 5);

            var json = original.ToJson();
            var loaded = NN.FromJson(json);

            Assert.Contains("\"FormatVersion\": 3", json);
            Assert.Contains("\"CONV2D\"", json);
            Assert.Contains("\"MAXPOOL2D\"", json);
            Assert.True(TestHelpers.SameOutputs(inputs.Select(original.Forward).ToArray(), inputs.Select(loaded.Forward).ToArray()));

            var conv = Assert.IsType<Conv2DLayer>(loaded.FirstLayer);
            Assert.Equal(new ImageShape(2, 5, 6), conv.InputShape);
            Assert.Equal((3, 2, 1, ActivationType.GELU), (conv.KernelSize, conv.Stride, conv.Padding, conv.ActivationType));
            Assert.Equal(0.02, ((OptimizerBase)conv.Optimizer).LearningRate);
            var pool = Assert.IsType<MaxPool2DLayer>(conv.Next);
            Assert.Equal((2, 1), (pool.PoolSize, pool.Stride));
            Assert.IsType<DenseLayer>(pool.Next);
        }

        [Fact]
        public void LoadedConvolutionNetworkContinuesTraining()
        {
            RandomGen.SetSeed(29);
            var original = CreateNetwork(OptimizerType.SGD, 0.05);
            var loaded = NN.FromJson(original.ToJson());
            var data = RandomInputs(6, 32, 6).Select(i => (i, new double[] { 1, -1 })).ToList();

            original.Train(data, 20);
            loaded.Train(data, 20);

            Assert.True(TestHelpers.SameOutputs(data.Select(d => original.Forward(d.Item1)).ToArray(),
                                                data.Select(d => loaded.Forward(d.Item1)).ToArray()));
        }

        // Networks of dense layers only keep the old format: readable by older builds
        [Fact]
        public void DenseNetworksStayInTheirOldFormat()
        {
            var json = TestHelpers.CreateXorNetwork().ToJson();

            Assert.Contains("\"FormatVersion\": 1", json);
            Assert.DoesNotContain("\"Type\"", json);
        }

        [Fact]
        public void FilesWithoutLayerTypesAreDense()
        {
            var model = JsonNode.Parse(TestHelpers.CreateXorNetwork().ToJson()).AsObject();
            model["FormatVersion"] = 3;

            var loaded = NN.FromJson(model.ToJsonString());

            Assert.IsType<DenseLayer>(loaded.FirstLayer);
        }

        public static IEnumerable<object[]> InvalidModels()
        {
            static object[] Case(string name, Action<JsonObject> change) => new object[] { name, change };

            yield return Case("convolution in version 2", m => m["FormatVersion"] = 2);
            yield return Case("unknown layer type", m => m["Layers"][0]["Type"] = "RECURRENT");
            yield return Case("numeric layer type", m => m["Layers"][0]["Type"] = 1);
            yield return Case("missing kernel size", m => m["Layers"][0].AsObject().Remove("KernelSize"));
            yield return Case("missing padding", m => m["Layers"][0].AsObject().Remove("Padding"));
            yield return Case("missing pool size", m => m["Layers"][1].AsObject().Remove("PoolSize"));
            yield return Case("missing pooling height", m => m["Layers"][1].AsObject().Remove("Height"));
            yield return Case("missing convolution activation", m => m["Layers"][0].AsObject().Remove("Activation"));
            yield return Case("negative padding", m => m["Layers"][0]["Padding"] = -1);
            yield return Case("zero stride", m => m["Layers"][0]["Stride"] = 0);
            yield return Case("kernel larger than the image", m => m["Layers"][0]["KernelSize"] = 9);
            yield return Case("pool window larger than the image", m => m["Layers"][1]["PoolSize"] = 5);
            // Every weight row loses one value, so the matrix is still rectangular
            yield return Case("weights do not fit the kernel", m =>
            {
                foreach (var row in m["Layers"][0]["Weights"].AsArray())
                {
                    row.AsArray().RemoveAt(0);
                }
            });
            yield return Case("input shape does not fit the next layer", m => m["Layers"][0]["Height"] = 3);
            yield return Case("pooling shape does not fit the dense layer", m => m["Layers"][1]["Channels"] = 1);
            // 6x2x4 has the size of the 3x4x4 convolution output (and pools to the 12 values the
            // dense layer expects), so only the shape comparison can reject it
            yield return Case("pooling shape is a permutation of the convolution output", m =>
            {
                m["Layers"][1]["Channels"] = 6;
                m["Layers"][1]["Height"] = 2;
                m["Layers"][1]["Width"] = 4;
            });
            yield return Case("padding not smaller than the kernel", m => m["Layers"][0]["Padding"] = 3);
        }

        [Theory]
        [MemberData(nameof(InvalidModels))]
        public void InvalidModelThrows(string name, Action<JsonObject> change)
        {
            RandomGen.SetSeed(30);
            var model = JsonNode.Parse(CreateNetwork().ToJson()).AsObject();
            change(model);

            var exception = Assert.Throws<InvalidDataException>(() => NN.FromJson(model.ToJsonString()));
            Assert.False(string.IsNullOrEmpty(exception.Message), name);
        }
    }
}
