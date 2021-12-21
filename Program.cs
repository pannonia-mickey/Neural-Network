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
                new Layer(2, ActivationType.RELU, 4)
                 .AddLayer(ActivationType.RELU, 8)
                 .AddLayer(ActivationType.SOFTMAX, 2),
                LossType.MULTICLASS_CROSS_ENTROPY,
                OptimizerType.ADAM
            );

            Stopwatch watch = Stopwatch.StartNew();

            var batch = new List<(double[] input, double[] target)>();
            batch.Add((new double[] { 0, 0 }, new double[] { 0, 1 }));
            batch.Add((new double[] { 1, 0 }, new double[] { 1, 0 }));
            batch.Add((new double[] { 0, 1 }, new double[] { 1, 0 }));
            batch.Add((new double[] { 1, 1 }, new double[] { 0, 1 }));

            for (int i = 0; i < 1000; i++)
            {
                var cost = neuralNetwork.Train(batch, 0.75);
                Console.WriteLine(cost);
            }

            watch.Stop();

            var predict = neuralNetwork.Forward(new double[] { 0, 1 });
            predict = neuralNetwork.Forward(new double[] { 1, 1 });

            Console.WriteLine(watch.ElapsedMilliseconds);
        }
    }
}
