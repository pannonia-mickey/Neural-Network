using System;
using System.Diagnostics;
using System.Threading.Tasks;

namespace NeuralNetwork
{
    [Serializable]
    public class Matrix
    {
        public int Rows { get { return _matrix.GetLength(0); } }
        public int Columns { get { return _matrix.GetLength(1); } }

        public double this[int x, int y]
        {
            get { return _matrix[x, y]; }
            set { _matrix[x, y] = value; }
        }
        
        private readonly double[,] _matrix;

        private Matrix(int rows, int cols)
        {
            _matrix = new double[rows, cols];
        }

        private Matrix(double[,] array)
        {
            _matrix = array;
        }

        public static Matrix Create(int rows, int cols)
        {
            return new Matrix(rows, cols);
        }

        public static Matrix Create(double[,] array)
        {
            return new Matrix(array);
        }

        public Matrix Clone()
        {
            var m = new double[Rows, Columns];

            for (var x = 0; x < Rows; x++)
            {
                for (var y = 0; y < Columns; y++)
                {
                    m[x, y] = _matrix[x, y];
                }
            }

            return Create(m);
        }

        public static Matrix ConvertToMatrix(double[] input)
        {
            var m = new double[input.Length, 1];

            for (var x = 0; x < input.Length; x++)
            {
                m[x, 0] = input[x];
            }

            return Create(m);
        }

        public double[] ConvertToArray()
        {
            double[] output = new double[Rows];

            for (var x = 0; x < output.Length; x++)
            {
                output[x] = _matrix[x, 0];
            }

            return output;
        }

        public Matrix Initialize(Func<double> elementInitializer)
        {
            for (var x = 0; x < Rows; x++)
            {
                for (var y = 0; y < Columns; y++)
                {
                    _matrix[x, y] = elementInitializer();
                }
            }
            return this;
        }

        /* Addition */

        public static Matrix operator +(Matrix a, Matrix b)
        {
            var m = new double[a.Rows, a.Columns];

            Parallel.For(0, a.Rows, x =>
            {
                for (var y = 0; y < a.Columns; y++)
                {
                    m[x, y] = a[x, y] + b[x, y];
                }
            });

            return Create(m);
        }

        public static Matrix operator +(Matrix a, double b)
        {
            var m = new double[a.Rows, a.Columns];

            Parallel.For(0, a.Rows, x =>
            {
                for (var y = 0; y < a.Columns; y++)
                {
                    m[x, y] = a[x, y] + b;
                }
            });

            return Create(m);
        }

        public static Matrix operator +(double a, Matrix b)
        {
            var m = new double[b.Rows, b.Columns];

            Parallel.For(0, b.Rows, x =>
            {
                for (var y = 0; y < b.Columns; y++)
                {
                    m[x, y] = a + b[x, y];
                }
            });

            return Create(m);
        }

        /* Substraction */

        public static Matrix operator -(Matrix a, Matrix b)
        {
            var m = new double[a.Rows, a.Columns];

            Parallel.For(0, a.Rows, x =>
            {
                for (var y = 0; y < a.Columns; y++)
                {
                    m[x, y] = a[x, y] - b[x, y];
                }
            });

            return Create(m);
        }

        public static Matrix operator -(double a, Matrix b)
        {
            var m = new double[b.Rows, b.Columns];

            Parallel.For(0, b.Rows, x =>
            {
                for (var y = 0; y < b.Columns; y++)
                {
                    m[x, y] = a - b[x, y];
                }
            });

            return Create(m);
        }

        public static Matrix operator -(Matrix a, double b)
        {
            var m = new double[a.Rows, a.Columns];

            Parallel.For(0, a.Rows, x =>
            {
                for (var y = 0; y < a.Columns; y++)
                {
                    m[x, y] = a[x, y] - b;
                }
            });

            return Create(m);
        }

        /* Multiplication */

        public static Matrix operator *(Matrix a, Matrix b)
        {
            var m = new double[a.Rows, b.Columns];

            if (a.Rows == b.Rows && a.Columns == b.Columns)
            {
                /* If two matrixes have the same size, operations are often by default applied element-wise.
                 * This is not matrix multiplication but is rather called the Hadamard product or simply 
                 * the element-wise product. */

                Parallel.For(0, a.Rows, i =>
                {
                    for (var j = 0; j < a.Columns; j++)
                    {
                        m[i, j] = a[i, j] * b[i, j];
                    }
                });

                return Create(m);
            }
                        
            return Dot(a, b);
        }

        public static Matrix Dot(Matrix a, Matrix b)
        {
            var m = new double[a.Rows, b.Columns];

            Debug.Assert(a.Columns == b.Rows);

            var length = a.Columns;

            Parallel.For(0, a.Rows, i =>
            {
                for (var j = 0; j < b.Columns; j++)
                {
                    var temp = 0.0;

                    for (var k = 0; k < length; k++)
                    {
                        temp += a[i, k] * b[k, j];
                    }

                    m[i, j] = temp;
                }
            });

            return Create(m);
        }

        public static Matrix operator *(double scalar, Matrix b)
        {
            var m = new double[b.Rows, b.Columns];

            Parallel.For(0, b.Rows, x =>
            {
                for (var y = 0; y < b.Columns; y++)
                {
                    m[x, y] = b[x, y] * scalar;
                }
            });

            return Create(m);
        }

        public static Matrix operator *(Matrix a, double scalar)
        {
            var m = new double[a.Rows, a.Columns];

            Parallel.For(0, a.Rows, x =>
            {
                for (var y = 0; y < a.Columns; y++)
                {
                    m[x, y] = a[x, y] * scalar;
                }
            });

            return Create(m);
        }

        /* Transpose */

        public Matrix Transpose()
        {
            var m = new double[Columns, Rows]; //rows --> cols, cols --> rows

            Parallel.For(0, Rows, row =>
            {
                for (var col = 0; col < Columns; col++)
                {
                    m[col, row] = _matrix[row, col];
                }
            });

            return Create(m);
        }
    }
}
