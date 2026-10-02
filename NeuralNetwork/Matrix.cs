using System;
using System.Threading.Tasks;

namespace NeuralNetwork
{
    // Background: two kinds of products are used in the network, do not confuse them:
    // - Dot (matrix multiplication): combines inputs with weights, W * x in the forward pass,
    //   WT * deltas and deltas * xT in the backward pass.
    // - operator * on two matrices (element-wise / Hadamard product): applies per-node
    //   factors, e.g. dL/da * f'(z) in the chain rule or the dropout mask.
    // The transposed variants exist because backpropagation runs the same connections in
    // the opposite direction, which is exactly multiplying by the transposed weight matrix.
    public class Matrix
    {
        // Below this number of multiply-adds the overhead of Parallel.For outweighs its benefit
        const int PARALLEL_THRESHOLD = 1 << 16;

        public int Rows { private set; get; }
        public int Columns { private set; get; }

        // x is the row, y is the column index
        public double this[int x, int y]
        {
            get { return _matrix[x * Columns + y]; }
            set { _matrix[x * Columns + y] = value; }
        }

        // Row-major storage: element (row, col) is at index row * Columns + col
        private readonly double[] _matrix;

        private Matrix(int rows, int cols)
        {
            Rows = rows;
            Columns = cols;
            _matrix = new double[rows * cols];
        }

        public static Matrix Create(int rows, int cols)
        {
            return new Matrix(rows, cols);
        }

        public static Matrix Create(double[,] array)
        {
            var m = new Matrix(array.GetLength(0), array.GetLength(1));

            for (int x = 0; x < m.Rows; x++)
            {
                for (int y = 0; y < m.Columns; y++)
                {
                    m._matrix[x * m.Columns + y] = array[x, y];
                }
            }

            return m;
        }

        public Matrix Clone()
        {
            var m = new Matrix(Rows, Columns);
            Array.Copy(_matrix, m._matrix, _matrix.Length);
            return m;
        }

        // Creates a column vector (input.Length x 1)
        public static Matrix ConvertToMatrix(double[] input)
        {
            var m = new Matrix(input.Length, 1);
            Array.Copy(input, m._matrix, input.Length);
            return m;
        }

        // Returns the first column
        public double[] ConvertToArray()
        {
            double[] output = new double[Rows];

            for (int x = 0; x < output.Length; x++)
            {
                output[x] = _matrix[x * Columns];
            }

            return output;
        }

        public Matrix Initialize(Func<double> elementInitializer)
        {
            for (int i = 0; i < _matrix.Length; i++)
            {
                _matrix[i] = elementInitializer();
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

            var m = new Matrix(a.Rows, a.Columns);

            for (int i = 0; i < m._matrix.Length; i++)
            {
                m._matrix[i] = a._matrix[i] + b._matrix[i];
            }

            return m;
        }

        public static Matrix operator +(Matrix a, double b)
        {
            var m = new Matrix(a.Rows, a.Columns);

            for (int i = 0; i < m._matrix.Length; i++)
            {
                m._matrix[i] = a._matrix[i] + b;
            }

            return m;
        }

        public static Matrix operator +(double a, Matrix b)
        {
            var m = new Matrix(b.Rows, b.Columns);

            for (int i = 0; i < m._matrix.Length; i++)
            {
                m._matrix[i] = a + b._matrix[i];
            }

            return m;
        }

        /* Subtraction */

        public static Matrix operator -(Matrix a, Matrix b)
        {
            CheckSameSize(a, b);

            var m = new Matrix(a.Rows, a.Columns);

            for (int i = 0; i < m._matrix.Length; i++)
            {
                m._matrix[i] = a._matrix[i] - b._matrix[i];
            }

            return m;
        }

        public static Matrix operator -(double a, Matrix b)
        {
            var m = new Matrix(b.Rows, b.Columns);

            for (int i = 0; i < m._matrix.Length; i++)
            {
                m._matrix[i] = a - b._matrix[i];
            }

            return m;
        }

        public static Matrix operator -(Matrix a, double b)
        {
            var m = new Matrix(a.Rows, a.Columns);

            for (int i = 0; i < m._matrix.Length; i++)
            {
                m._matrix[i] = a._matrix[i] - b;
            }

            return m;
        }

        /* Multiplication */

        public static Matrix operator *(Matrix a, Matrix b)
        {
            CheckSameSize(a, b);

            /* If two matrices have the same size, operations are often by default applied element-wise.
             * This is not matrix multiplication but is rather called the Hadamard product or simply
             * the element-wise product. */

            var m = new Matrix(a.Rows, a.Columns);

            for (int i = 0; i < m._matrix.Length; i++)
            {
                m._matrix[i] = a._matrix[i] * b._matrix[i];
            }

            return m;
        }

        public static Matrix Dot(Matrix a, Matrix b)
        {
            if (a.Columns != b.Rows)
            {
                throw new ArgumentException($"Matrix sizes do not match for the dot product: {a.Rows}x{a.Columns} and {b.Rows}x{b.Columns}.");
            }

            var m = new Matrix(a.Rows, b.Columns);
            int length = a.Columns;
            int columns = b.Columns;
            var left = a._matrix;
            var right = b._matrix;
            var result = m._matrix;

            // Computes row i of the result: m[i, j] = sum_k a[i, k] * b[k, j]
            void Row(int i)
            {
                int rowStart = i * length;
                for (int j = 0; j < columns; j++)
                {
                    double temp = 0.0;

                    for (int k = 0; k < length; k++)
                    {
                        temp += left[rowStart + k] * right[k * columns + j];
                    }

                    result[i * columns + j] = temp;
                }
            }

            RunRows(a.Rows, (long)a.Rows * length * columns, Row);

            return m;
        }

        // aT * b without allocating the transpose of a
        internal static Matrix DotTransposeA(Matrix a, Matrix b)
        {
            if (a.Rows != b.Rows)
            {
                throw new ArgumentException($"Matrix sizes do not match for the transposed dot product: {a.Rows}x{a.Columns} and {b.Rows}x{b.Columns}.");
            }

            var m = new Matrix(a.Columns, b.Columns);
            int length = a.Rows;
            int aColumns = a.Columns;
            int columns = b.Columns;
            var left = a._matrix;
            var right = b._matrix;
            var result = m._matrix;

            // m[i, j] = sum_k aT[i, k] * b[k, j] = sum_k a[k, i] * b[k, j]
            void Row(int i)
            {
                for (int j = 0; j < columns; j++)
                {
                    double temp = 0.0;

                    for (int k = 0; k < length; k++)
                    {
                        temp += left[k * aColumns + i] * right[k * columns + j];
                    }

                    result[i * columns + j] = temp;
                }
            }

            RunRows(m.Rows, (long)m.Rows * length * columns, Row);

            return m;
        }

        // this += a * bT in place (e.g. the weight gradient deltas * inputsT)
        internal void AddDotTransposeB(Matrix a, Matrix b)
        {
            if (a.Columns != b.Columns || Rows != a.Rows || Columns != b.Rows)
            {
                throw new ArgumentException($"Matrix sizes do not match: {Rows}x{Columns} += {a.Rows}x{a.Columns} * ({b.Rows}x{b.Columns})T.");
            }

            int length = a.Columns;
            int columns = Columns;
            var left = a._matrix;
            var right = b._matrix;
            var result = _matrix;

            // this[i, j] += sum_k a[i, k] * bT[k, j] = sum_k a[i, k] * b[j, k]
            void Row(int i)
            {
                for (int j = 0; j < columns; j++)
                {
                    double temp = 0.0;

                    for (int k = 0; k < length; k++)
                    {
                        temp += left[i * length + k] * right[j * length + k];
                    }

                    result[i * columns + j] += temp;
                }
            }

            RunRows(Rows, (long)Rows * length * columns, Row);
        }

        // this += b in place
        internal void AddInPlace(Matrix b)
        {
            CheckSameSize(this, b);

            for (int i = 0; i < _matrix.Length; i++)
            {
                _matrix[i] += b._matrix[i];
            }
        }

        internal void Clear()
        {
            Array.Clear(_matrix);
        }

        // Direct access to the storage for in-place updates (e.g. the optimizers)
        internal double[] Data { get { return _matrix; } }

        // Calls row(i) for every row index, in parallel if the total work (number of
        // multiply-adds) is large enough. The rows are independent: each call writes
        // only its own row of the result, so no synchronization is needed.
        private static void RunRows(int rows, long work, Action<int> row)
        {
            if (work >= PARALLEL_THRESHOLD && rows > 1)
            {
                Parallel.For(0, rows, row);
            }
            else
            {
                for (int i = 0; i < rows; i++)
                {
                    row(i);
                }
            }
        }

        public static Matrix operator *(double scalar, Matrix b)
        {
            var m = new Matrix(b.Rows, b.Columns);

            for (int i = 0; i < m._matrix.Length; i++)
            {
                m._matrix[i] = b._matrix[i] * scalar;
            }

            return m;
        }

        public static Matrix operator *(Matrix a, double scalar)
        {
            var m = new Matrix(a.Rows, a.Columns);

            for (int i = 0; i < m._matrix.Length; i++)
            {
                m._matrix[i] = a._matrix[i] * scalar;
            }

            return m;
        }

        /* Division */

        public static Matrix operator /(Matrix a, Matrix b)
        {
            CheckSameSize(a, b);

            var m = new Matrix(a.Rows, a.Columns);

            for (int i = 0; i < m._matrix.Length; i++)
            {
                m._matrix[i] = a._matrix[i] / b._matrix[i];
            }

            return m;
        }

        public static Matrix operator /(Matrix a, double scalar)
        {
            var m = new Matrix(a.Rows, a.Columns);

            for (int i = 0; i < m._matrix.Length; i++)
            {
                m._matrix[i] = a._matrix[i] / scalar;
            }

            return m;
        }

        /* Transpose */

        public Matrix Transpose()
        {
            var m = new Matrix(Columns, Rows); //rows --> cols, cols --> rows

            for (int row = 0; row < Rows; row++)
            {
                for (int col = 0; col < Columns; col++)
                {
                    m._matrix[col * Rows + row] = _matrix[row * Columns + col];
                }
            }

            return m;
        }

        /* Loop */

        // Returns a new matrix with func applied to every element (element-wise map)
        public Matrix Loop(Func<double, double> func)
        {
            var m = new Matrix(Rows, Columns);

            for (int i = 0; i < _matrix.Length; i++)
            {
                m._matrix[i] = func(_matrix[i]);
            }

            return m;
        }

        public double Max()
        {
            double maxValue = double.MinValue;

            for (int i = 0; i < _matrix.Length; i++)
            {
                if (maxValue < _matrix[i])
                {
                    maxValue = _matrix[i];
                }
            }

            return maxValue;
        }

        public double Sum()
        {
            double result = 0.0;

            for (int i = 0; i < _matrix.Length; i++)
            {
                result += _matrix[i];
            }

            return result;
        }
    }
}
