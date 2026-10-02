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

            var trainingData = new List<(double[] input, double[] target)>
            {
                (new double[] { 0, 0 }, new double[] { 0, 1 }),
                (new double[] { 1, 0 }, new double[] { 1, 0 }),
                (new double[] { 0, 1 }, new double[] { 1, 0 }),
                (new double[] { 1, 1 }, new double[] { 0, 1 }),
            };

            const int epochs = 1000;
            Stopwatch watch = Stopwatch.StartNew();
            var cost = neuralNetwork.Train(trainingData, epochs);
            watch.Stop();

            Console.WriteLine("Cost: " + cost);
            if (neuralNetwork.LastTrainingEpochs < epochs)
            {
                Console.WriteLine($"Early stop after {neuralNetwork.LastTrainingEpochs} epochs");
            }
            Console.WriteLine($"Training elapsed time: {watch.ElapsedMilliseconds} ms");

            foreach (var (input, _) in trainingData)
            {
                var predict = neuralNetwork.Forward(input);
                Console.WriteLine($"[{string.Join(", ", input)}] -> [{string.Join(", ", predict)}]");
            }
        }
    }
}
