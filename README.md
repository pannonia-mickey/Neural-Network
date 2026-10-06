# Neural Network

A small, dependency-free feed-forward neural network library in C# (.NET 9), written from scratch for learning. The math is explained in the code: every main step (forward pass, backpropagation, activations, losses, optimizers, initialization, dropout) has a comment saying what it does and why.

## Features

- **Layers**, chained with a fluent API: fully connected, batch normalization, and for images 2D convolution (stride, padding), max and average pooling, and flatten
- **Activations:** Linear, Sigmoid, TanH, ReLU, Leaky ReLU, ELU, GELU, Softmax
- **Losses:** MSE, Huber, binary cross-entropy, multiclass cross-entropy
- **Optimizers:** SGD, Momentum, AdaGrad, Adam
- **Training options:** full-batch or mini-batch training (reshuffled every epoch), dropout, element-wise gradient clipping, and early stopping when the cost converges
- **Fast matrix math:** a mini-batch is one matrix, the products use SIMD and run in parallel when they are large
- **Numerically stable output gradients:** for softmax + multiclass cross-entropy and sigmoid + binary cross-entropy, the output layer's gradient is computed directly as `a − y` (for softmax `a·Σy − y`, which is the same for one-hot targets)
- **Weight initialization** based on the activation: Glorot for sigmoid, tanh and softmax; He for all other activations (the ReLU family and linear)
- **Reinforcement-learning helpers:**
  - sample-weighted training (`TrainWeighted`)
  - training from caller-supplied output gradients (`TrainOnGradients`)
  - soft updates for target networks (`SoftUpdateFrom`)
  - `Clone`
  - flat weight get/set
  - a low-level API (`ForwardTraining`, `Backpropagate`, `ApplyGradients`, `DiscardGradients`) for networks you combine yourself, e.g. a shared trunk with an actor and a critic head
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

An image is passed as a flat `double[]` in channel, row, column order (`ImageShape` describes it). Convolution, pooling, flatten and batch norm layers are chained with `AddLayer(Layer)`; a dense layer can follow an image layer directly, so a `FlattenLayer` is optional (it only marks the boundary between the image and the vector part).

```csharp
// 28x28 grayscale image -> conv 8 channels 5x5 -> pool 2x2 -> dense softmax over 10 classes
var cnn = new NeuralNetwork.NeuralNetwork(
    new Conv2DLayer(new ImageShape(1, 28, 28), outputChannels: 8, kernelSize: 5, ActivationType.RELU)
        .AddLayer(new MaxPool2DLayer(new ImageShape(8, 24, 24), poolSize: 2))
        .AddLayer(ActivationType.SOFTMAX, 10),
    LossType.MULTICLASS_CROSS_ENTROPY,
    OptimizerType.ADAM);
```

A larger network with batch normalization and average pooling:

```csharp
// 3x32x32 color image -> conv 16 (3x3, padding 1, linear) -> batch norm (ReLU) -> avg pool 2x2
//   -> flatten -> dense 64 (ReLU) -> dense softmax over 10 classes
var shape = new ImageShape(3, 32, 32);
var conv = new Conv2DLayer(shape, outputChannels: 16, kernelSize: 3, ActivationType.LINEAR, padding: 1);
var pool = new AvgPool2DLayer(conv.OutputShape, poolSize: 2);
var net = new NeuralNetwork.NeuralNetwork(
    conv.AddLayer(new BatchNormLayer(conv.OutputShape, ActivationType.RELU))
        .AddLayer(pool)
        .AddLayer(new FlattenLayer(pool.OutputShape))
        .AddLayer(ActivationType.RELU, 64)
        .AddLayer(ActivationType.SOFTMAX, 10),
    LossType.MULTICLASS_CROSS_ENTROPY,
    OptimizerType.ADAM);
```

The shape of a layer's input must match the output of the previous one (`Conv2DLayer.OutputShape` tells it). `AddLayer` rejects two image layers whose shapes differ, even if they have the same number of values; a dense layer accepts any image of the right size. The padding must be smaller than the kernel size.

A convolution keeps its patch matrix (`inChannels·k·k × positions × samples` doubles) for the backward pass, per layer and per chunk of up to 64 samples. For large images or many channels this is the main memory cost, e.g. about 150 MB per chunk for a 32-channel 3x3 convolution on 32x32 feature maps.

### Batch normalization

`BatchNormLayer(features, activation)` normalizes every feature of a vector, `BatchNormLayer(imageShape, activation)` every channel of an image (over the samples and all positions). It has a learnable scale and shift and an activation of its own, so the usual pattern is a `LINEAR` convolution or dense layer followed by a batch norm with the real activation; the bias of the layer before it gets no gradient.

During training the layer uses the statistics of the current chunk of the mini-batch: `Train` splits a mini-batch into chunks of at most 64 samples of about equal size ("ghost batch norm"). It also keeps running averages, which `Forward` (inference) uses. A mini-batch of a single sample has no batch statistics and is normalized with the running ones. The running statistics are saved in the JSON and copied by `Clone` and `SoftUpdateFrom`, but they are not part of the flattened weights, so copy such a network with `Clone` or `SoftUpdateFrom` rather than `GetWeightsFlattened`/`SetWeightsFlattened`.

### Combining networks (low-level training)

For networks that share layers or feed each other (e.g. actor-critic), train step by step instead of calling `Train`:

1. `ForwardTraining(inputs)` on every network, front to back (a head gets the trunk outputs)
2. `Backpropagate(outputGradients)` on every network, back to front; it returns dL/dx per sample, which is the output gradient of the network in front (sum the gradients of several heads)
3. `ApplyGradients()` on every network

`DiscardGradients()` drops the accumulated gradients when a combined step is abandoned. For a softmax policy, pass the policy gradient as dL/dz with `outputGradientsArePreActivation: true`. `TrainOnGradients` does all three steps for a single network.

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
| `NeuralNetwork/Conv2DLayer.cs`, `ImageShape.cs` | Convolution (im2col) and the image shape |
| `NeuralNetwork/Pool2DLayer.cs`, `MaxPool2DLayer.cs`, `AvgPool2DLayer.cs` | Pooling base class, max and average pooling |
| `NeuralNetwork/FlattenLayer.cs` | Image → vector boundary |
| `NeuralNetwork/BatchNormLayer.cs` | Batch normalization for vectors and images |
| `NeuralNetwork/Matrix.cs`, `ParallelWork.cs` | Row-major matrix type with SIMD products; parallel loops for large work |
| `NeuralNetwork/Activation.cs`, `LossFunction.cs`, `Optimizer.cs` | Activations, losses, optimizers, each with its factory |
| `NeuralNetwork/Initializer.cs`, `Random.cs` | Weight initialization, seedable thread-local random numbers |
| `NeuralNetwork/Guard.cs` | Shared argument checks |
| `NeuralNetwork/Serialization.cs` | JSON format and validation |
| `Program.cs` | XOR demo |
| `NeuralNetwork.Tests/` | xUnit tests, including gradient checks against finite differences |
