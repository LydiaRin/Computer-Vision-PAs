# Computer Vision Programming Assignments

My programming assignments (PAs) for CAP 5415 Computer Vision. Each PA folder has the code, the printed output (`output*.txt`) and the result figures.

| PA | Topic | Main result |
|----|-------|-------------|
| [PA1](PA1-Canny-Edge-Detection/5660506-Lydia-Rinderknecht-PA1/PA-1/code) | Canny edge detector from scratch | σ = 2 gives the best trade-off between noise and detail |
| [PA2](PA2-CNN-MNIST/code) | MLP and CNNs on MNIST | 97.9% (MLP) → 99.4% (CNN + ReLU + dropout) |
| [PA3](PA3-Autoencoders-KNN) | Autoencoders on MNIST, k-NN on digits | k-NN: 99.0% at k = 3 and k = 5 |
| [PA4](PA4-CNN-CIFAR10/code) | Deeper CNNs on CIFAR-10 | 75.5% (3 conv layers) vs 75.6% (9 conv layers) |
| [PA5](PA5-Thresholding-Segmentation/code) | Thresholding segmentation | Otsu thresholds: 169, 122, 119 |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The MNIST and CIFAR-10 datasets are not in the repo. PA2, PA3 and PA4 download them into `./data/` the first time they run.

## PA1: Canny edge detection

[pa1.py](PA1-Canny-Edge-Detection/5660506-Lydia-Rinderknecht-PA1/PA-1/code/pa1.py) implements Canny with NumPy:

1. Gaussian smoothing with separable 1D kernels.
2. Gradients from Gaussian-derivative kernels.
3. Gradient magnitude and orientation.
4. Non-maximum suppression.
5. Hysteresis thresholding.

It runs on three test images with σ = 1, 2 and 3 and saves the intermediate steps and the final edges for each σ.

```bash
cd PA1-Canny-Edge-Detection/5660506-Lydia-Rinderknecht-PA1/PA-1/code && python pa1.py
```

## PA2: CNNs on MNIST

[ConvNet.py](PA2-CNN-MNIST/code/ConvNet.py) defines five models. Each step changes one thing from the step before:

| Mode | Model | Test accuracy |
|------|-------|---------------|
| 1 | One hidden fully connected layer (100 units, sigmoid) | 97.93% |
| 2 | Two conv + max-pool layers, sigmoid | 99.24% |
| 3 | Mode 2 with ReLU instead of sigmoid | 99.42% |
| 4 | Mode 3 with a second hidden FC layer | 99.32% |
| 5 | 1000-unit FC layers with dropout (p = 0.5) | 99.43% |

```bash
cd PA2-CNN-MNIST/code && python train_evaluate_CNN.py --mode 1   # modes 1-5
```

## PA3: Autoencoders and nearest neighbors

**Q1.** [Autoencoder.py](PA3-Autoencoders-KNN/Q1/Autoencoder.py) compares two autoencoders on MNIST. Both are trained with MSE loss and the Adam optimizer.

| Model | Parameters | Final test loss |
|-------|------------|-----------------|
| Fully connected (784 → 256 → 128) | 468,368 | 0.0034 |
| Convolutional | 11,889 | 0.0065 |

The convolutional model has about 40× fewer parameters, at about twice the reconstruction loss.

**Q2.** [KNNClassifier.py](PA3-Autoencoders-KNN/Q2/KNNClassifier.py) is a k-nearest-neighbor classifier. It uses raw pixels as features and L2 distance. It is tested on the scikit-learn digits dataset, with 500 test images (50 per class):

| k | 1 | 3 | 5 | 7 |
|---|---|---|---|---|
| Accuracy | 98.4% | 99.0% | 99.0% | 98.8% |

```bash
cd PA3-Autoencoders-KNN/Q1 && python train_AE.py
cd PA3-Autoencoders-KNN/Q2 && python evaluate_KNN.py
```

## PA4: Deeper CNNs on CIFAR-10

[ConvNet.py](PA4-CNN-CIFAR10/code/ConvNet.py) extends the PA2 network to CIFAR-10. It compares 3 conv layers (mode 1) with 9 conv layers (mode 2). Both use the same channel widths (32/64/128), the same pooling and the same FC layers.

The test accuracies are 75.45% (mode 1) and 75.60% (mode 2). Tripling the depth gave almost no gain. The training accuracy of 96% shows that overfitting is the main problem.

```bash
cd PA4-CNN-CIFAR10/code && python train_evaluate_CNN.py --mode 1   # or --mode 2
```

## PA5: Thresholding segmentation

[pa5.py](PA5-Thresholding-Segmentation/code/pa5.py) converts each image to grayscale and computes its intensity histogram. It then makes two kinds of binary segmentation:

- Three segmentations at thresholds I picked by hand from the histogram.
- One segmentation at the threshold from Otsu's method, implemented from scratch.

The results are saved as `<image>_results.png`.

```bash
cd PA5-Thresholding-Segmentation/code && python pa5.py
```
