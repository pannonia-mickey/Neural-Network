using System;
using System.Threading.Tasks;

namespace NeuralNetwork
{
    [Serializable]
    public class Matrix
    {
        public int Rows { private set; get; }
        public int Columns { private set; get; }

        public double this[int x, int y]
        {
            get { return _matrix[x, y]; }
            set { _matrix[x, y] = value; }
        }

        private readonly double[,] _matrix;

        private Matrix(int rows, int cols)
        {
            Rows = rows;
            Columns = cols;
            _matrix = new double[rows, cols];
        }

        private Matrix(double[,] array)
        {
            Rows = array.GetLength(0);
            Columns = array.GetLength(1);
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
            double[,] m = new double[Rows, Columns];

            for (int x = 0; x < Rows; x++)
            {
                for (int y = 0; y < Columns; y++)
                {
                    m[x, y] = _matrix[x, y];
                }
            }

            return Create(m);
        }

        public static Matrix ConvertToMatrix(double[] input)
        {
            double[,] m = new double[input.Length, 1];

            for (int x = 0; x < input.Length; x++)
            {
                m[x, 0] = input[x];
            }

            return Create(m);
        }

        public double[] ConvertToArray()
        {
            double[] output = new double[Rows];

            for (int x = 0; x < output.Length; x++)
            {
                output[x] = _matrix[x, 0];
            }

            return output;
        }

        public Matrix Initialize(Func<double> elementInitializer)
        {
            for (int x = 0; x < Rows; x++)
            {
                for (int y = 0; y < Columns; y++)
                {
                    _matrix[x, y] = elementInitializer();
                }
            }
            return this;
        }

        private static void CheckSameSize(Matrix a, Matrix b)
        {
            if (a.Rows != b.Rows || a.Columns != b.Columns)
            {
                throw new ArgumentException($"Matrix sizes do not match: {a.Rows}x{a.Columns} and {b.Rows}x{b.Columns}.");
            }
        }

        /* Addition */

        public static Matrix operator +(Matrix a, Matrix b)
        {
            CheckSameSize(a, b);

            double[,] m = new double[a.Rows, a.Columns];

            for (int x = 0; x < a.Rows; x++)
            {
                for (int y = 0; y < a.Columns; y++)
                {
                    m[x, y] = a[x, y] + b[x, y];
                }
            }

            return Create(m);
        }

        public static Matrix operator +(Matrix a, double b)
        {
            double[,] m = new double[a.Rows, a.Columns];

            for (int x = 0; x < a.Rows; x++)
            {
                for (int y = 0; y < a.Columns; y++)
                {
                    m[x, y] = a[x, y] + b;
                }
            }

            return Create(m);
        }

        public static Matrix operator +(double a, Matrix b)
        {
            double[,] m = new double[b.Rows, b.Columns];

            for (int x = 0; x < b.Rows; x++)
            {
                for (int y = 0; y < b.Columns; y++)
                {
                    m[x, y] = a + b[x, y];
                }
            }

            return Create(m);
        }

        /* Substraction */

        public static Matrix operator -(Matrix a, Matrix b)
        {
            CheckSameSize(a, b);

            double[,] m = new double[a.Rows, a.Columns];

            for (int x = 0; x < a.Rows; x++)
            {
                for (int y = 0; y < a.Columns; y++)
                {
                    m[x, y] = a[x, y] - b[x, y];
                }
            }

            return Create(m);
        }

        public static Matrix operator -(double a, Matrix b)
        {
            double[,] m = new double[b.Rows, b.Columns];

            for (int x = 0; x < b.Rows; x++)
            {
                for (int y = 0; y < b.Columns; y++)
                {
                    m[x, y] = a - b[x, y];
                }
            }

            return Create(m);
        }

        public static Matrix operator -(Matrix a, double b)
        {
            double[,] m = new double[a.Rows, a.Columns];

            for (int x = 0; x < a.Rows; x++)
            {
                for (int y = 0; y < a.Columns; y++)
                {
                    m[x, y] = a[x, y] - b;
                }
            }

            return Create(m);
        }

        /* Multiplication */

        public static Matrix operator *(Matrix a, Matrix b)
        {
            CheckSameSize(a, b);
                
            double[,] m = new double[a.Rows, b.Columns];

            /* If two matrixes have the same size, operations are often by default applied element-wise.
             * This is not matrix multiplication but is rather called the Hadamard product or simply 
             * the element-wise product. */

            for (int i = 0; i < a.Rows; i++)
            {
                for (int j = 0; j < a.Columns; j++)
                {
                    m[i, j] = a[i, j] * b[i, j];
                }
            }

            return Create(m);
        }

        public static Matrix Dot(Matrix a, Matrix b)
        {
            double[,] m = new double[a.Rows, b.Columns];

            if (a.Columns != b.Rows)
            {
                throw new ArgumentException($"Matrix sizes do not match for the dot product: {a.Rows}x{a.Columns} and {b.Rows}x{b.Columns}.");
            }

            int length = a.Columns;

            Parallel.For(0, a.Rows, i =>
            {
                for (int j = 0; j < b.Columns; j++)
                {
                    double temp = 0.0;

                    for (int k = 0; k < length; k++)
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
            double[,] m = new double[b.Rows, b.Columns];

            for (int x = 0; x < b.Rows; x++)
            {
                for (int y = 0; y < b.Columns; y++)
                {
                    m[x, y] = b[x, y] * scalar;
                }
            }

            return Create(m);
        }

        public static Matrix operator *(Matrix a, double scalar)
        {
            double[,] m = new double[a.Rows, a.Columns];

            for (int x = 0; x < a.Rows; x++)
            {
                for (int y = 0; y < a.Columns; y++)
                {
                    m[x, y] = a[x, y] * scalar;
                }
            }

            return Create(m);
        }

        /* Division */

        public static Matrix operator /(Matrix a, Matrix b)
        {
            CheckSameSize(a, b);

            double[,] m = new double[a.Rows, b.Columns];

            for (int i = 0; i < a.Rows; i++)
            {
                for (int j = 0; j < a.Columns; j++)
                {
                    m[i, j] = a[i, j] / b[i, j];
                }
            }

            return Create(m);
        }

        public static Matrix operator /(Matrix a, double scalar)
        {
            double[,] m = new double[a.Rows, a.Columns];

            for (int x = 0; x < a.Rows; x++)
            {
                for (int y = 0; y < a.Columns; y++)
                {
                    m[x, y] = a[x, y] / scalar;
                }
            }

            return Create(m);
        }

        /* Transpose */

        public Matrix Transpose()
        {
            double[,] m = new double[Columns, Rows]; //rows --> cols, cols --> rows

            for (int row = 0; row < Rows; row++)
            {
                for (int col = 0; col < Columns; col++)
                {
                    m[col, row] = _matrix[row, col];
                }
            }

            return Create(m);
        }

        /* Loop */

        public Matrix Loop(Func<double, double> func)
        {
            double[,] m = new double[Rows, Columns];

            for (int row = 0; row < Rows; row++)
            {
                for (int col = 0; col < Columns; col++)
                {
                    m[row, col] = func(_matrix[row, col]);
                }
            }

            return Create(m);
        }

        public double Max()
        {
            double maxValue = double.MinValue;

            for (int x = 0; x < Rows; x++)
            {
                for (int y = 0; y < Columns; y++)
                {
                    if (maxValue < _matrix[x, y])
                    {
                        maxValue = _matrix[x, y];
                    }
                }
            }

            return maxValue;
        }

        public double Sum()
        {
            double result = 0.0;

            for (int x = 0; x < Rows; x++)
            {
                for (int y = 0; y < Columns; y++)
                {
                    result += _matrix[x, y];
                }
            }

            return result;
        }
    }
}
