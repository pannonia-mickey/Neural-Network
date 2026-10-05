using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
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
        // Below this number of multiply-adds the overhead of Parallel.For outweighs its benefit.
        // A matrix times a single column vector is limited by the memory traffic (every weight
        // is loaded for one multiply-add), the blocked mini-batch product (AddProduct) does
        // several times more arithmetic in the same time, so it pays off only later.
        const long PARALLEL_THRESHOLD_VECTOR = 1 << 16;
        const long PARALLEL_THRESHOLD_BLOCKED = 1 << 20;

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

        // A matrix over existing storage (see Reshape)
        private Matrix(int rows, int cols, double[] storage)
        {
            Rows = rows;
            Columns = cols;
            _matrix = storage;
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

        // The element-wise operators below are all built on these two helpers:
        // Map applies func to every element of a, Zip to every pair of elements of two
        // matrices of the same size. Both return a new matrix.
        private static Matrix Map(Matrix a, Func<double, double> func)
        {
            var m = new Matrix(a.Rows, a.Columns);

            for (int i = 0; i < m._matrix.Length; i++)
            {
                m._matrix[i] = func(a._matrix[i]);
            }

            return m;
        }

        private static Matrix Zip(Matrix a, Matrix b, Func<double, double, double> func)
        {
            CheckSameSize(a, b);

            var m = new Matrix(a.Rows, a.Columns);

            for (int i = 0; i < m._matrix.Length; i++)
            {
                m._matrix[i] = func(a._matrix[i], b._matrix[i]);
            }

            return m;
        }

        /* Addition */

        public static Matrix operator +(Matrix a, Matrix b)
        {
            return Zip(a, b, (x, y) => x + y);
        }

        public static Matrix operator +(Matrix a, double b)
        {
            return Map(a, x => x + b);
        }

        public static Matrix operator +(double a, Matrix b)
        {
            return Map(b, x => a + x);
        }

        /* Subtraction */

        public static Matrix operator -(Matrix a, Matrix b)
        {
            return Zip(a, b, (x, y) => x - y);
        }

        public static Matrix operator -(double a, Matrix b)
        {
            return Map(b, x => a - x);
        }

        public static Matrix operator -(Matrix a, double b)
        {
            return Map(a, x => x - b);
        }

        /* Multiplication */

        public static Matrix operator *(Matrix a, Matrix b)
        {
            /* If two matrices have the same size, operations are often by default applied element-wise.
             * This is not matrix multiplication but is rather called the Hadamard product or simply
             * the element-wise product. */

            return Zip(a, b, (x, y) => x * y);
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

            if (columns == 1)
            {
                // Matrix * column vector (the forward pass W * x): m[i] = row i of a . b,
                // both contiguous in memory
                RunRanges(a.Rows, (long)a.Rows * length, PARALLEL_THRESHOLD_VECTOR, (from, to) =>
                {
                    for (int i = from; i < to; i++)
                    {
                        result[i] = DotProduct(left.AsSpan(i * length, length), right);
                    }
                });
            }
            else
            {
                AddProduct(result, left, length, 1, right, a.Rows, length, columns);
            }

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
            // Column i of a is strided in memory, so instead of reading it element by element
            // the rows of a are added up: m = sum_k (row k of a)T * (row k of b).
            if (columns == 1)
            {
                // WT * deltas (the backward pass): m = sum_k b[k] * (row k of a). In parallel
                // the result is split into column ranges, each is a contiguous slice of every row of a.
                RunRanges(aColumns, (long)aColumns * length, PARALLEL_THRESHOLD_VECTOR, (from, to) =>
                {
                    var slice = result.AsSpan(from, to - from);
                    for (int k = 0; k < length; k++)
                    {
                        MultiplyAdd(right[k], left.AsSpan(k * aColumns + from, to - from), slice);
                    }
                });
            }
            else
            {
                // aT[i, k] = a[k, i]: the product reads a with swapped strides, no transpose needed
                AddProduct(result, left, 1, aColumns, right, m.Rows, length, columns);
            }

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
            if (length == 1)
            {
                // Outer product of two column vectors (deltas * inputsT): row i += a[i] * bT
                RunRanges(Rows, (long)Rows * columns, PARALLEL_THRESHOLD_VECTOR, (from, to) =>
                {
                    for (int i = from; i < to; i++)
                    {
                        MultiplyAdd(left[i], right, result.AsSpan(i * columns, columns));
                    }
                });
            }
            else
            {
                // A sum over the mini-batch (deltas * inputsT). The product needs contiguous rows
                // of the right factor, so b (inputs x batch, small) is transposed once.
                AddProduct(result, left, length, 1, b.Transpose()._matrix, Rows, length, columns);
            }
        }

        // result += left * right: (rows x length) * (length x columns). result and right are
        // row-major, element (i, k) of left is left[i * rowStride + k * columnStride], so left
        // can be read transposed. Row i of the result is a linear combination of the rows of right:
        // result[i, :] += sum_k left[i, k] * right[k, :], so every inner loop runs over
        // contiguous rows. Every element is still summed over k in order, so the result does
        // not depend on how the rows are split between the threads.
        private static void AddProduct(double[] result, double[] left, int rowStride, int columnStride, double[] right, int rows, int length, int columns)
        {
            RunRanges(rows, (long)rows * length * columns, PARALLEL_THRESHOLD_BLOCKED, (from, to) =>
                AddProductRows(result, left, rowStride, columnStride, right, from, to, length, columns));
        }

        // Background: register blocking. A 4 x (2 vectors) tile of the result is kept in CPU
        // registers while k runs over the whole length: for every k, two vectors of row k of
        // right and four elements of left (one per row, broadcast to a vector) give eight
        // fused multiply-adds. Every value loaded from memory is used 2-4 times, instead of
        // loading and storing the result for every single multiply-add, so the loop is
        // limited by the arithmetic instead of the memory traffic.
        // The loads skip the bounds checks (LoadUnsafe), the indices are kept in range by the
        // loop bounds and the size checks of the callers.
        private static void AddProductRows(double[] result, double[] left, int rowStride, int columnStride, double[] right, int from, int to, int length, int columns)
        {
            int width = Vector<double>.Count;
            ref double res = ref MemoryMarshal.GetArrayDataReference(result);
            ref double l = ref MemoryMarshal.GetArrayDataReference(left);
            ref double r = ref MemoryMarshal.GetArrayDataReference(right);

            int i = from;
            for (; i + 4 <= to; i += 4)
            {
                int j = 0;
                for (; j + 2 * width <= columns; j += 2 * width)
                {
                    nuint o0 = (nuint)(i * columns + j), o1 = o0 + (nuint)columns, o2 = o1 + (nuint)columns, o3 = o2 + (nuint)columns;
                    nuint w = (nuint)width;
                    var c00 = Vector.LoadUnsafe(ref res, o0); var c01 = Vector.LoadUnsafe(ref res, o0 + w);
                    var c10 = Vector.LoadUnsafe(ref res, o1); var c11 = Vector.LoadUnsafe(ref res, o1 + w);
                    var c20 = Vector.LoadUnsafe(ref res, o2); var c21 = Vector.LoadUnsafe(ref res, o2 + w);
                    var c30 = Vector.LoadUnsafe(ref res, o3); var c31 = Vector.LoadUnsafe(ref res, o3 + w);

                    for (int k = 0; k < length; k++)
                    {
                        int a0 = i * rowStride + k * columnStride;
                        nuint ok = (nuint)(k * columns + j);
                        var b0 = Vector.LoadUnsafe(ref r, ok);
                        var b1 = Vector.LoadUnsafe(ref r, ok + w);

                        var a = new Vector<double>(Unsafe.Add(ref l, a0));
                        c00 = Vector.MultiplyAddEstimate(a, b0, c00); c01 = Vector.MultiplyAddEstimate(a, b1, c01);
                        a = new Vector<double>(Unsafe.Add(ref l, a0 + rowStride));
                        c10 = Vector.MultiplyAddEstimate(a, b0, c10); c11 = Vector.MultiplyAddEstimate(a, b1, c11);
                        a = new Vector<double>(Unsafe.Add(ref l, a0 + 2 * rowStride));
                        c20 = Vector.MultiplyAddEstimate(a, b0, c20); c21 = Vector.MultiplyAddEstimate(a, b1, c21);
                        a = new Vector<double>(Unsafe.Add(ref l, a0 + 3 * rowStride));
                        c30 = Vector.MultiplyAddEstimate(a, b0, c30); c31 = Vector.MultiplyAddEstimate(a, b1, c31);
                    }

                    c00.StoreUnsafe(ref res, o0); c01.StoreUnsafe(ref res, o0 + w);
                    c10.StoreUnsafe(ref res, o1); c11.StoreUnsafe(ref res, o1 + w);
                    c20.StoreUnsafe(ref res, o2); c21.StoreUnsafe(ref res, o2 + w);
                    c30.StoreUnsafe(ref res, o3); c31.StoreUnsafe(ref res, o3 + w);
                }

                // The columns that do not fill two vectors
                for (int row = i; row < i + 4; row++)
                {
                    AddProductRowTail(result, left, rowStride, columnStride, right, row, j, length, columns);
                }
            }

            // The rows that do not fill a block of four
            for (; i < to; i++)
            {
                AddProductRowTail(result, left, rowStride, columnStride, right, i, 0, length, columns);
            }
        }

        // result[i, j..] += sum_k left[i, k] * right[k, j..], one vector at a time, then element-wise
        private static void AddProductRowTail(double[] result, double[] left, int rowStride, int columnStride, double[] right, int i, int j, int length, int columns)
        {
            int width = Vector<double>.Count;
            ref double res = ref MemoryMarshal.GetArrayDataReference(result);
            ref double r = ref MemoryMarshal.GetArrayDataReference(right);

            for (; j + width <= columns; j += width)
            {
                nuint o = (nuint)(i * columns + j);
                var c = Vector.LoadUnsafe(ref res, o);
                for (int k = 0; k < length; k++)
                {
                    c = Vector.MultiplyAddEstimate(new Vector<double>(left[i * rowStride + k * columnStride]), Vector.LoadUnsafe(ref r, (nuint)(k * columns + j)), c);
                }
                c.StoreUnsafe(ref res, o);
            }

            for (; j < columns; j++)
            {
                double c = result[i * columns + j];
                for (int k = 0; k < length; k++)
                {
                    c += left[i * rowStride + k * columnStride] * right[k * columns + j];
                }
                result[i * columns + j] = c;
            }
        }

        // Background: the inner loops below use SIMD (single instruction, multiple data):
        // Vector<double> holds several doubles (4 with AVX2) and one instruction multiplies
        // or adds all of them at once. DotProduct keeps one partial sum per vector lane and
        // adds them up at the end, so its summation order (and the last bits of the result)
        // differs from a plain left-to-right loop; MultiplyAdd computes every element
        // independently, so its result is the same as the scalar loop.

        // sum_i x[i] * y[i]
        private static double DotProduct(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
        {
            int width = Vector<double>.Count;
            var sum0 = Vector<double>.Zero;
            var sum1 = Vector<double>.Zero;
            var sum2 = Vector<double>.Zero;
            var sum3 = Vector<double>.Zero;
            int i = 0;
            for (; i <= x.Length - 4 * width; i += 4 * width)
            {
                sum0 += new Vector<double>(x.Slice(i)) * new Vector<double>(y.Slice(i));
                sum1 += new Vector<double>(x.Slice(i + width)) * new Vector<double>(y.Slice(i + width));
                sum2 += new Vector<double>(x.Slice(i + 2 * width)) * new Vector<double>(y.Slice(i + 2 * width));
                sum3 += new Vector<double>(x.Slice(i + 3 * width)) * new Vector<double>(y.Slice(i + 3 * width));
            }
            for (; i <= x.Length - width; i += width)
            {
                sum0 += new Vector<double>(x.Slice(i)) * new Vector<double>(y.Slice(i));
            }

            double result = Vector.Sum((sum0 + sum1) + (sum2 + sum3));
            for (; i < x.Length; i++)
            {
                result += x[i] * y[i];
            }
            return result;
        }

        // y += alpha * x
        private static void MultiplyAdd(double alpha, ReadOnlySpan<double> x, Span<double> y)
        {
            var factor = new Vector<double>(alpha);
            int i = 0;
            for (; i <= x.Length - Vector<double>.Count; i += Vector<double>.Count)
            {
                (new Vector<double>(y.Slice(i)) + factor * new Vector<double>(x.Slice(i))).CopyTo(y.Slice(i));
            }

            for (; i < x.Length; i++)
            {
                y[i] += alpha * x[i];
            }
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

        // A (rows x count) matrix whose column j is column(j), e.g. the samples of a mini-batch
        internal static Matrix FromColumns(int rows, int count, Func<int, double[]> column)
        {
            var m = new Matrix(rows, count);
            for (int j = 0; j < count; j++)
            {
                var values = column(j);
                for (int i = 0; i < rows; i++)
                {
                    m._matrix[i * count + j] = values[i];
                }
            }
            return m;
        }

        // Inverse of FromColumns: stores column j as a new array in columns[start + j], e.g.
        // the per-sample results of a chunk of a mini-batch
        internal void CopyColumnsTo(double[][] columns, int start)
        {
            for (int j = 0; j < Columns; j++)
            {
                columns[start + j] = Column(j);
            }
        }

        internal double[] Column(int j)
        {
            var column = new double[Rows];
            for (int i = 0; i < Rows; i++)
            {
                column[i] = _matrix[i * Columns + j];
            }
            return column;
        }

        // this[i, j] += column[i] for every column j in place (e.g. the bias of every sample)
        internal void AddToEachColumn(Matrix column)
        {
            if (column.Rows != Rows || column.Columns != 1)
            {
                throw new ArgumentException($"Matrix sizes do not match: {Rows}x{Columns} += {column.Rows}x{column.Columns} per column.");
            }

            for (int i = 0; i < Rows; i++)
            {
                double value = column._matrix[i];
                for (int j = 0; j < Columns; j++)
                {
                    _matrix[i * Columns + j] += value;
                }
            }
        }

        // this[i, j] += m[j, i] in place (e.g. a gradient that was computed transposed)
        internal void AddTransposed(Matrix m)
        {
            if (m.Rows != Columns || m.Columns != Rows)
            {
                throw new ArgumentException($"Matrix sizes do not match: {Rows}x{Columns} += ({m.Rows}x{m.Columns})T.");
            }

            for (int i = 0; i < Rows; i++)
            {
                for (int j = 0; j < Columns; j++)
                {
                    _matrix[i * Columns + j] += m._matrix[j * m.Columns + i];
                }
            }
        }

        // this[i] += sum_j m[i, j] in place, this is a column vector (e.g. the bias gradient
        // summed over the samples of a mini-batch)
        internal void AddRowSums(Matrix m)
        {
            if (m.Rows != Rows || Columns != 1)
            {
                throw new ArgumentException($"Matrix sizes do not match: {Rows}x{Columns} += row sums of {m.Rows}x{m.Columns}.");
            }

            for (int i = 0; i < Rows; i++)
            {
                double sum = 0.0;
                for (int j = 0; j < m.Columns; j++)
                {
                    sum += m._matrix[i * m.Columns + j];
                }
                _matrix[i] += sum;
            }
        }

        // this[i, j] *= factor(j) in place (e.g. per-sample weights)
        internal void ScaleColumns(Func<int, double> factor)
        {
            for (int j = 0; j < Columns; j++)
            {
                double value = factor(j);
                for (int i = 0; i < Rows; i++)
                {
                    _matrix[i * Columns + j] *= value;
                }
            }
        }

        internal void Clear()
        {
            Array.Clear(_matrix);
        }

        // Direct access to the storage for in-place updates (e.g. the optimizers)
        internal double[] Data { get { return _matrix; } }

        // The same elements in the same row-major order with another shape, WITHOUT copying:
        // the result shares its storage with this matrix, so writes show through in both.
        // E.g. a convolution computes an (outputChannels x positions * B) product that is
        // already the (outputChannels * positions x B) layer output, element for element.
        internal Matrix Reshape(int rows, int columns)
        {
            if ((long)rows * columns != _matrix.Length)
            {
                throw new ArgumentException($"Cannot reshape {Rows}x{Columns} into {rows}x{columns}.");
            }
            return new Matrix(rows, columns, _matrix);
        }

        // Calls body(from, to) on consecutive ranges that cover [0, count), in parallel (one
        // range per processor) if the total work (number of multiply-adds) reaches threshold,
        // otherwise once for the whole range. The ranges are independent: each call writes only
        // its own part of the result, so no synchronization is needed, and the result does
        // not depend on how the work is split.
        private static void RunRanges(int count, long work, long threshold, Action<int, int> body)
        {
            int chunks = work >= threshold ? Math.Min(count, Environment.ProcessorCount) : 1;
            if (chunks <= 1)
            {
                body(0, count);
                return;
            }

            // Whole cache lines (64 bytes = 8 doubles) per range, so two threads never write
            // the same cache line of the result ("false sharing" makes the cores keep
            // invalidating each other's copy of the line)
            int size = ((count + chunks - 1) / chunks + 7) & ~7;
            chunks = (count + size - 1) / size;
            Parallel.For(0, chunks, chunk => body(chunk * size, Math.Min(count, (chunk + 1) * size)));
        }

        public static Matrix operator *(double scalar, Matrix b)
        {
            return Map(b, x => x * scalar);
        }

        public static Matrix operator *(Matrix a, double scalar)
        {
            return Map(a, x => x * scalar);
        }

        /* Division */

        public static Matrix operator /(Matrix a, Matrix b)
        {
            return Zip(a, b, (x, y) => x / y);
        }

        public static Matrix operator /(Matrix a, double scalar)
        {
            return Map(a, x => x / scalar);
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
            return Map(this, func);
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
