using System;

namespace NeuralNetwork
{
    // The shape of an image (or of the feature maps a convolution produces). A sample that
    // has a shape is still one column of a batch matrix: the (channels x height x width)
    // values are laid out channel by channel, row by row (CHW), so the value at
    // (c, y, x) is element c * height * width + y * width + x of the column.
    public readonly record struct ImageShape(int Channels, int Height, int Width)
    {
        // Number of values of one sample, i.e. the number of rows of a batch matrix
        public int Size { get { return Channels * Height * Width; } }

        // Throws if a dimension is not positive or the sample does not fit in a column
        internal void Validate(string paramName)
        {
            if (Channels <= 0 || Height <= 0 || Width <= 0)
            {
                throw new ArgumentOutOfRangeException(paramName, this, "Channels, height and width must be positive.");
            }
            CheckSize(Channels, Height, Width, paramName);
        }

        internal static void CheckSize(long channels, long height, long width, string paramName)
        {
            if (channels * height * width > int.MaxValue)
            {
                throw new ArgumentOutOfRangeException(paramName, $"{channels}x{height}x{width} values do not fit in one sample.");
            }
        }
    }
}
