using System;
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
            
            for (int i = 0; i < 1000; i++)
            {
                double[] inputs = { 0, 1 };
                double[] outputs = { 0, 1 };

                neuralNetwork.Train(inputs, outputs, 1);

                inputs = new double[] { 1, 0 };
                outputs = new double[] { 1, 0 };

                neuralNetwork.Train(inputs, outputs, 1);
            }

            watch.Stop();

            var predict = neuralNetwork.Forward(new double[] { 0, 1 });

            Console.WriteLine(watch.ElapsedMilliseconds);
        }
    }
}
