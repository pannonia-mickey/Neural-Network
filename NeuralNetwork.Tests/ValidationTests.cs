namespace NeuralNetwork.Tests
{
    public class ValidationTests
    {
        static readonly List<(double[] input, double[] target)> OneSample = new() { (new double[] { 0, 1 }, new double[] { 1, 0 }) };

        [Fact]
        public void UnknownEnumValuesThrow()
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => ActivationFactory.Get((ActivationType)99));
            Assert.Throws<ArgumentOutOfRangeException>(() => LossFunctionFactory.Get((LossType)99));
            Assert.Throws<ArgumentOutOfRangeException>(() => OptimizerFactory.Get((OptimizerType)99, 2, 2));
        }

        [Fact]
        public void NonPositiveLayerSizesThrow()
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new Layer(0, ActivationType.RELU, 2));
            Assert.Throws<ArgumentOutOfRangeException>(() => new Layer(2, ActivationType.RELU, -1));
            Assert.Throws<ArgumentOutOfRangeException>(() => new Layer(2, ActivationType.RELU, 2).AddLayer(ActivationType.RELU, 0));
        }

        [Fact]
        public void MatrixSizeMismatchThrows()
        {
            Assert.Throws<ArgumentException>(() => Matrix.Create(2, 1) + Matrix.Create(3, 1));
            Assert.Throws<ArgumentException>(() => Matrix.Create(2, 1) - Matrix.Create(2, 2));
            Assert.Throws<ArgumentException>(() => Matrix.Create(2, 1) * Matrix.Create(1, 2));
            Assert.Throws<ArgumentException>(() => Matrix.Create(2, 1) / Matrix.Create(1, 1));
            Assert.Throws<ArgumentException>(() => Matrix.Dot(Matrix.Create(2, 3), Matrix.Create(2, 1)));
        }

        [Fact]
        public void ForwardChecksTheInput()
        {
            var network = TestHelpers.CreateXorNetwork();

            Assert.Throws<ArgumentException>(() => network.Forward(new double[] { 1, 2, 3 }));
            Assert.Throws<ArgumentNullException>(() => network.Forward(null));
        }

        [Fact]
        public void TrainChecksTheArguments()
        {
            var network = TestHelpers.CreateXorNetwork();

            Assert.Throws<ArgumentNullException>(() => network.Train(null, 1));
            Assert.Throws<ArgumentException>(() => network.Train(new List<(double[], double[])>(), 1));
            Assert.Throws<ArgumentOutOfRangeException>(() => network.Train(OneSample, -1));
            Assert.Throws<ArgumentOutOfRangeException>(() => network.Train(OneSample, 1, batchSize: -1));
        }

        [Fact]
        public void TrainChecksTheSamples()
        {
            var network = TestHelpers.CreateXorNetwork();

            var wrongInput = new List<(double[], double[])> { (new double[] { 1 }, new double[] { 1, 0 }) };
            var wrongTarget = new List<(double[], double[])> { (new double[] { 0, 1 }, new double[] { 1, 0, 0 }) };
            var nullTarget = new List<(double[], double[])> { (new double[] { 0, 1 }, null) };

            Assert.Contains("trainingData[0].input", Assert.Throws<ArgumentException>(() => network.Train(wrongInput, 1)).ParamName);
            Assert.Contains("trainingData[0].target", Assert.Throws<ArgumentException>(() => network.Train(wrongTarget, 1)).ParamName);
            Assert.Throws<ArgumentNullException>(() => network.Train(nullTarget, 1));
        }

        [Fact]
        public void TrainWithZeroEpochsDoesNothing()
        {
            var network = TestHelpers.CreateXorNetwork();
            var before = network.Forward(new double[] { 0, 1 });

            Assert.Equal(0.0, network.Train(OneSample, 0));
            Assert.Equal(before, network.Forward(new double[] { 0, 1 }));
        }
    }
}
