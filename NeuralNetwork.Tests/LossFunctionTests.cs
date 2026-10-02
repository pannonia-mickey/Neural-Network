namespace NeuralNetwork.Tests
{
    public class LossFunctionTests
    {
        // The loss functions return the sum over the outputs
        [Fact]
        public void BinaryCrossEntropyIsPositive()
        {
            var loss = LossFunctionFactory.Get(LossType.BINARY_CROSS_ENTROPY);

            Assert.Equal(-(Math.Log(0.8) + Math.Log(0.7)), loss.Function(new[] { 0.8, 0.3 }, new[] { 1.0, 0.0 }), 1e-12);
            Assert.Equal(Math.Log(2), loss.Function(new[] { 0.5 }, new[] { 1.0 }), 1e-12);
        }

        [Fact]
        public void MulticlassCrossEntropyMatchesReference()
        {
            var loss = LossFunctionFactory.Get(LossType.MULTICLASS_CROSS_ENTROPY);

            Assert.Equal(-Math.Log(0.7), loss.Function(new[] { 0.2, 0.7, 0.1 }, new[] { 0.0, 1.0, 0.0 }), 1e-12);
        }

        // Gradient must be the derivative of Function with respect to every output
        [Theory]
        [InlineData(LossType.MSE)]
        [InlineData(LossType.HUBER)]
        [InlineData(LossType.BINARY_CROSS_ENTROPY)]
        [InlineData(LossType.MULTICLASS_CROSS_ENTROPY)]
        public void GradientIsTheDerivativeOfTheCost(LossType lossType)
        {
            var loss = LossFunctionFactory.Get(lossType);
            var output = new[] { 0.2, 0.7, 0.1 };
            // For the regression losses the errors are -0.3, 1.7 and -1.9, so Huber is tested
            // in both its quadratic and its linear part
            var target = lossType is LossType.MSE or LossType.HUBER ? new[] { 0.5, -1.0, 2.0 } : new[] { 0.0, 1.0, 0.0 };

            var gradient = loss.Gradient(Matrix.ConvertToMatrix(output), Matrix.ConvertToMatrix(target)).ConvertToArray();

            for (int i = 0; i < output.Length; i++)
            {
                const double h = 1e-6;
                var plus = (double[])output.Clone();
                var minus = (double[])output.Clone();
                plus[i] += h;
                minus[i] -= h;
                var numeric = (loss.Function(plus, target) - loss.Function(minus, target)) / (2 * h);

                Assert.Equal(numeric, gradient[i], 1e-6);
            }
        }

        [Theory]
        [InlineData(LossType.MSE)]
        [InlineData(LossType.HUBER)]
        [InlineData(LossType.BINARY_CROSS_ENTROPY)]
        [InlineData(LossType.MULTICLASS_CROSS_ENTROPY)]
        public void CostMatchesReference(LossType lossType)
        {
            var output = new[] { 0.2, 0.7, 0.1 };
            var target = new[] { 0.0, 1.0, 0.0 };

            Assert.Equal(TestHelpers.ReferenceLoss(lossType, output, target),
                         LossFunctionFactory.Get(lossType).Function(output, target), 1e-12);
        }

        // Huber with delta = 1: 0.5 * e^2 for |e| <= 1, |e| - 0.5 above. At the boundary both
        // pieces give 0.5 and the gradient is +-1 from both sides, so the loss is smooth there.
        [Theory]
        [InlineData(0.5, 0.125, 0.5)]
        [InlineData(-0.5, 0.125, -0.5)]
        [InlineData(1.0, 0.5, 1.0)]
        [InlineData(-1.0, 0.5, -1.0)]
        [InlineData(3.0, 2.5, 1.0)]
        [InlineData(-3.0, 2.5, -1.0)]
        public void HuberIsQuadraticThenLinear(double error, double expectedLoss, double expectedGradient)
        {
            var loss = LossFunctionFactory.Get(LossType.HUBER);
            var output = new[] { 2.0 + error };
            var target = new[] { 2.0 };

            Assert.Equal(expectedLoss, loss.Function(output, target), 1e-12);
            Assert.Equal(expectedGradient, loss.Gradient(Matrix.ConvertToMatrix(output), Matrix.ConvertToMatrix(target))[0, 0], 1e-12);
        }

        [Theory]
        [InlineData(LossType.BINARY_CROSS_ENTROPY, 1.0, 1.0)]
        [InlineData(LossType.BINARY_CROSS_ENTROPY, 0.0, 1.0)]
        [InlineData(LossType.BINARY_CROSS_ENTROPY, 1.0, 0.0)]
        [InlineData(LossType.BINARY_CROSS_ENTROPY, 0.0, 0.0)]
        [InlineData(LossType.MULTICLASS_CROSS_ENTROPY, 0.0, 0.0)]
        [InlineData(LossType.MULTICLASS_CROSS_ENTROPY, 0.0, 1.0)]
        [InlineData(LossType.MULTICLASS_CROSS_ENTROPY, 1.0, 1.0)]
        public void SaturatedOutputsGiveFiniteLossAndGradient(LossType lossType, double output, double target)
        {
            var loss = LossFunctionFactory.Get(lossType);
            var outputs = new[] { output };
            var targets = new[] { target };

            var value = loss.Function(outputs, targets);
            var gradient = loss.Gradient(Matrix.ConvertToMatrix(outputs), Matrix.ConvertToMatrix(targets)).ConvertToArray();

            Assert.True(double.IsFinite(value));
            Assert.True(value >= 0.0);
            Assert.All(gradient, g => Assert.True(double.IsFinite(g)));
        }
    }
}
