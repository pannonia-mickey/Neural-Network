namespace NeuralNetwork.Tests
{
    public class ActivationTests
    {
        [Fact]
        public void GeluMatchesTanhApproximation()
        {
            var z = new[] { -3.0, -1.0, 0.0, 1.0, 3.0 };
            var expected = new[] { -0.00363739, -0.15880801, 0.0, 0.84119199, 2.99636261 };

            var actual = ActivationFactory.Get(ActivationType.GELU).Function(Matrix.ConvertToMatrix(z)).ConvertToArray();

            for (int i = 0; i < z.Length; i++)
            {
                Assert.Equal(expected[i], actual[i], 1e-7);
            }
        }

        [Fact]
        public void SoftmaxOutputsSumToOne()
        {
            var output = ActivationFactory.Get(ActivationType.SOFTMAX)
                .Function(Matrix.ConvertToMatrix(new[] { 1000.0, 999.0, -5.0 })).ConvertToArray();

            Assert.Equal(1.0, output.Sum(), 1e-12);
            Assert.All(output, v => Assert.True(double.IsFinite(v)));
        }
    }
}
