# Neural Network

A small, dependency-free feed-forward neural network library in C# (.NET 9), written from scratch for learning. The math is explained in the code: every main step (forward pass, backpropagation, activations, losses, optimizers, initialization, dropout) has a comment saying what it does and why.

## Features

- **Layers**, chained with a fluent API: fully connected, 2D convolution (stride, padding) and max pooling for images
- **Activations:** Linear, Sigmoid, TanH, ReLU, Leaky ReLU, ELU, GELU, Softmax
- **Losses:** MSE, Huber, binary cross-entropy, multiclass cross-entropy
- **Optimizers:** SGD, Momentum, AdaGrad, Adam
- **Training options:** full-batch or mini-batch training (reshuffled every epoch), dropout, element-wise gradient clipping, and early stopping when the cost converges
- **Numerically stable output gradients:** for softmax + multiclass cross-entropy and sigmoid + binary cross-entropy, the output layer's gradient is computed directly as `a − y` (for softmax `a·Σy − y`, which is the same for one-hot targets)
- **Weight initialization** based on the activation: Glorot for sigmoid, tanh and softmax; He for all other activations (the ReLU family and linear)
- **Reinforcement-learning helpers:**
  - sample-weighted training (`TrainWeighted`)
  - training from caller-supplied output gradients (`TrainOnGradients`)
  - soft updates for target networks (`SoftUpdateFrom`)
  - `Clone`
  - flat weight get/set
- **Saving and loading** as JSON, with validation on load
- **Reproducible runs** with `RandomGen.SetSeed`

## Getting started

Requires the [.NET 9 SDK](https://dotnet.microsoft.com/download).

```bash
dotnet build NeuralNetwork.slnx
dotnet run --project NeuralNetwork.csproj   # trains the XOR demo
dotnet test NeuralNetwork.slnx
```

## Usage

```csharp
using NeuralNetwork;

// 2 inputs -> 4 -> 8 -> 2 outputs
var network = new NeuralNetwork.NeuralNetwork(
    new DenseLayer(2, ActivationType.LEAKY_RELU, 4)
        .AddLayer(ActivationType.LEAKY_RELU, 8)
        .AddLayer(ActivationType.SOFTMAX, 2),
    LossType.MULTICLASS_CROSS_ENTROPY,
    OptimizerType.ADAM,
    learningRate: 0.01);   // omit to use the optimizer's default

// XOR as 2-class classification with one-hot targets
var data = new List<(double[] input, double[] target)>
{
    (new double[] { 0, 0 }, new double[] { 0, 1 }),
    (new double[] { 1, 0 }, new double[] { 1, 0 }),
    (new double[] { 0, 1 }, new double[] { 1, 0 }),
    (new double[] { 1, 1 }, new double[] { 0, 1 }),
};

double cost = network.Train(data, epochs: 1000);
// Optional: dropout: 0.2, batchSize: 32, gradientClipValue: 1.0

double[] prediction = network.Forward(new double[] { 1, 0 });

network.Save("xor.json");
var loaded = NeuralNetwork.NeuralNetwork.Load("xor.json");
```

`Train` returns the mean cost of the last epoch. `LastTrainingEpochs` tells you whether training stopped early. The optimizer state (e.g. Adam's moment estimates) carries over between `Train` calls; `ResetOptimizer()` clears it. A saved file holds the architecture, the weights and the optimizer settings, but not the optimizer state.

### Image networks (CNN)

An image is passed as a flat `double[]` in channel, row, column order (`ImageShape` describes it). Convolution and pooling layers are chained with `AddLayer(Layer)`; a dense layer can follow directly, no flatten step is needed.

```csharp
// 28x28 grayscale image -> conv 8 channels 5x5 -> pool 2x2 -> dense softmax over 10 classes
var cnn = new NeuralNetwork.NeuralNetwork(
    new Conv2DLayer(new ImageShape(1, 28, 28), outputChannels: 8, kernelSize: 5, ActivationType.RELU)
        .AddLayer(new MaxPool2DLayer(new ImageShape(8, 24, 24), poolSize: 2))
        .AddLayer(ActivationType.SOFTMAX, 10),
    LossType.MULTICLASS_CROSS_ENTROPY,
    OptimizerType.ADAM);
```

The shape of a layer's input must match the output of the previous one (`Conv2DLayer.OutputShape` tells it). `AddLayer` rejects two image layers whose shapes differ, even if they have the same number of values; a dense layer accepts any image of the right size. The padding must be smaller than the kernel size.

A convolution keeps its patch matrix (`inChannels·k·k × positions × samples` doubles) for the backward pass, per layer and per chunk of up to 64 samples. For large images or many channels this is the main memory cost, e.g. about 150 MB per chunk for a 32-channel 3x3 convolution on 32x32 feature maps.

### Choosing the output layer and loss

| Task | Output activation | Loss |
|---|---|---|
| Regression | `LINEAR` | `MSE` or `HUBER` |
| Binary / multi-label classification | `SIGMOID` | `BINARY_CROSS_ENTROPY` |
| Multiclass classification (one-hot targets) | `SOFTMAX` | `MULTICLASS_CROSS_ENTROPY` |

The default learning rate is 0.001 for Adam and 0.075 for the other optimizers.

## Project structure

| Path | Contents |
|---|---|
| `NeuralNetwork/NeuralNetwork.cs` | Network API: training loops, prediction, saving and loading, RL helpers |
| `NeuralNetwork/Layer.cs` | Abstract layer base: the layer chain, dropout, cache and parameter bookkeeping |
| `NeuralNetwork/ParametricLayer.cs` | Base of the layers with weights: gradients, optimizer, parameter layout |
| `NeuralNetwork/DenseLayer.cs` | Fully connected layer, forward pass and backpropagation |
| `NeuralNetwork/Conv2DLayer.cs`, `MaxPool2DLayer.cs`, `ImageShape.cs` | Convolution (im2col) and max pooling for images |
| `NeuralNetwork/Matrix.cs` | Row-major matrix type; large products run in parallel |
| `NeuralNetwork/Activation.cs`, `LossFunction.cs`, `Optimizer.cs` | Activations, losses, optimizers, each with its factory |
| `NeuralNetwork/Initializer.cs`, `Random.cs` | Weight initialization, seedable thread-local random numbers |
| `NeuralNetwork/Serialization.cs` | JSON format and validation |
| `Program.cs` | XOR demo |
| `NeuralNetwork.Tests/` | xUnit tests, including gradient checks against finite differences |
