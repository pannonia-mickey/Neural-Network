namespace NeuralNetwork.Tests
{
    public class MatrixTests
    {
        static Matrix Random(int rows, int cols, int seed)
        {
            var random = new Random(seed);
            return Matrix.Create(rows, cols).Initialize(() => random.NextDouble() * 2 - 1);
        }

        static void AssertSame(Matrix expected, Matrix actual)
        {
            Assert.Equal(expected.Rows, actual.Rows);
            Assert.Equal(expected.Columns, actual.Columns);
            for (int i = 0; i < expected.Rows; i++)
            {
                for (int j = 0; j < expected.Columns; j++)
                {
                    // Same summation order, so the results must be bitwise identical
                    Assert.Equal(expected[i, j], actual[i, j]);
                }
            }
        }

        // Small sizes run sequentially, large sizes in parallel
        [Theory]
        [InlineData(3, 4, 1)]
        [InlineData(5, 7, 3)]
        [InlineData(300, 400, 1)]
        [InlineData(64, 300, 5)]
        public void DotTransposeAMatchesTransposeAndDot(int rows, int cols, int bColumns)
        {
            var a = Random(rows, cols, 1);
            var b = Random(rows, bColumns, 2);

            AssertSame(Matrix.Dot(a.Transpose(), b), Matrix.DotTransposeA(a, b));
        }

        [Theory]
        [InlineData(3, 4, 1)]
        [InlineData(5, 7, 3)]
        [InlineData(300, 400, 1)]
        public void AddDotTransposeBMatchesDotAndAdd(int rows, int cols, int length)
        {
            var target = Random(rows, cols, 1);
            var a = Random(rows, length, 2);
            var b = Random(cols, length, 3);
            var expected = target + Matrix.Dot(a, b.Transpose());

            target.AddDotTransposeB(a, b);

            AssertSame(expected, target);
        }

        [Fact]
        public void DotMatchesNaiveProduct()
        {
            var a = Random(300, 250, 1);
            var b = Random(250, 2, 2);

            var product = Matrix.Dot(a, b);

            for (int i = 0; i < a.Rows; i++)
            {
                for (int j = 0; j < b.Columns; j++)
                {
                    double sum = 0.0;
                    for (int k = 0; k < a.Columns; k++)
                    {
                        sum += a[i, k] * b[k, j];
                    }
                    Assert.Equal(sum, product[i, j]);
                }
            }
        }

        [Fact]
        public void AddInPlaceAndClear()
        {
            var a = Random(4, 3, 1);
            var b = Random(4, 3, 2);
            var expected = a + b;

            a.AddInPlace(b);
            AssertSame(expected, a);

            a.Clear();
            AssertSame(Matrix.Create(4, 3), a);
        }

        [Fact]
        public void InPlaceOperationsCheckTheSizes()
        {
            Assert.Throws<ArgumentException>(() => Matrix.DotTransposeA(Matrix.Create(3, 2), Matrix.Create(2, 1)));
            Assert.Throws<ArgumentException>(() => Matrix.Create(3, 2).AddDotTransposeB(Matrix.Create(3, 1), Matrix.Create(3, 1)));
            Assert.Throws<ArgumentException>(() => Matrix.Create(3, 2).AddInPlace(Matrix.Create(2, 3)));
        }

        [Fact]
        public void CreateFromArrayAndTransposeKeepTheLayout()
        {
            var m = Matrix.Create(new double[,] { { 1, 2, 3 }, { 4, 5, 6 } });
            var t = m.Transpose();

            Assert.Equal(6, m[1, 2]);
            Assert.Equal(3, t.Rows);
            Assert.Equal(2, t.Columns);
            Assert.Equal(6, t[2, 1]);
            Assert.Equal(new double[] { 1, 4 }, m.ConvertToArray());
        }
    }
}
