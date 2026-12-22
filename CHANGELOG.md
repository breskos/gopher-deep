# Change Log
All notable changes to this project will be documented in this file.

## [0.2.0] unreleased

Images. See [docs/images.md](docs/images.md).

### Added
- **`nn`:** `Conv`, `MaxPool`, `AvgPool`, `GlobalAvgPool`, `BatchNorm` and `Residual` layers.
- **`models`:** `CNN` and `ResNet`.
- **`data`:** `ImageFolder`, `LoadMNIST`, `ReadImage` and `FromImage`; `Apply` with `Flip`, `Shift`, `Noise` and `Normalize`; `Load` keeps a data set in memory.
- **`grad`:** `Conv2D`, `MaxPool2D`, `AvgPool2D`, `MeanLast` and `BatchNorm`.
- Quality tests on generated digits: 98.9 % with the CNN, 99.8 % with the ResNet.
- Example: digits.

## [0.1.0] unreleased

Foundation: define, train, save, load and run dense networks. See [docs/training.md](docs/training.md).

### Added
- **`tensor`:** shapes and float32 data, from slices or `[][]float64` rows.
- **`grad`:** automatic differentiation with a tape. The first error is kept and returned by `Backward`, with the operation and the shapes. Memory is reused between passes.
- **`data`:** the `Dataset` interface, in-memory data for classification and regression, random splits and class names.
- **`nn`:** `Dense`, `ReLU`, `Sigmoid`, `Tanh`, `Dropout`, `Flatten` and `Sequential` layers, layers of your own with a `Builder`, `Fit` with SGD, momentum, Adam, weight decay, schedules, clipping and early stopping, `Evaluate`, and predictions without allocations.
- **`persist`:** models as safetensors files, validated and fuzz-tested.
- Quality tests on synthetic data: 98.9 % test accuracy on spirals, R² 0.95 on Friedman #1, and the same accuracy in float32 and float64.
- Examples: spirals and a custom layer.
