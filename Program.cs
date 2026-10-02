using System;
using System.Collections.Generic;
using System.Diagnostics;

namespace NeuralNetwork
{
    class Program
    {
        static void Main(string[] args)
        {            
            NeuralNetwork neuralNetwork = new NeuralNetwork(
                new Layer(2, ActivationType.LEAKY_RELU, 4)
                 .AddLayer(ActivationType.LEAKY_RELU, 8)
                 .AddLayer(ActivationType.SOFTMAX, 2),
                LossType.MULTICLASS_CROSS_ENTROPY,
                OptimizerType.ADAM,
                // The default Adam learning rate (0.001) is too slow for 1000 full-batch epochs
                learningRate: 0.01
            );

            Stopwatch watch = Stopwatch.StartNew();

            var batch = new List<(double[] input, double[] target)>();
            batch.Add((new double[] { 0, 0 }, new double[] { 0, 1 }));
            batch.Add((new double[] { 1, 0 }, new double[] { 1, 0 }));
            batch.Add((new double[] { 0, 1 }, new double[] { 1, 0 }));
            batch.Add((new double[] { 1, 1 }, new double[] { 0, 1 }));

            var cost = neuralNetwork.Train(batch, 1000);
            Console.WriteLine("Cost: " + cost);

            watch.Stop();

            Console.WriteLine(string.Format("Training elapse time: {0} ms", watch.ElapsedMilliseconds));

            var predict = neuralNetwork.Forward(new double[] { 0, 1 });
            Console.Write("[0, 1] -> [");
            string separator = string.Empty;
            foreach (double value in predict)
            {
                Console.Write(string.Format("{0}{1}", separator, value));
                separator = ", ";
            }
            Console.WriteLine("]");

            predict = neuralNetwork.Forward(new double[] { 1, 0 });
            Console.Write("[1, 0] -> [");
            separator = string.Empty;
            foreach (double value in predict)
            {
                Console.Write(string.Format("{0}{1}", separator, value));
                separator = ", ";
            }
            Console.WriteLine("]");

            predict = neuralNetwork.Forward(new double[] { 0, 0 });
            Console.Write("[0, 0] -> [");
            separator = string.Empty;
            foreach (double value in predict)
            {
                Console.Write(string.Format("{0}{1}", separator, value));
                separator = ", ";
            }
            Console.WriteLine("]");

            predict = neuralNetwork.Forward(new double[] { 1, 1 });
            Console.Write("[1, 1] -> [");
            separator = string.Empty;
            foreach (double value in predict)
            {
                Console.Write(string.Format("{0}{1}", separator, value));
                separator = ", ";
            }
            Console.WriteLine("]");
        }
    }
}
