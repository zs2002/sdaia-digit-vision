# SDAIA Digit Vision

A small end-to-end computer-vision application that recognizes handwritten digits (0–9) with a PyTorch convolutional neural network and an interactive Streamlit interface.

## Project Overview

The project covers the complete vision workflow: data preparation, augmentation, CNN training, test-set evaluation, saved inference artifacts, and an application that accepts an uploaded image or a bundled MNIST example. The output is the predicted digit and its class probabilities.

## Problem Description

Handwritten digits vary in shape, rotation, position, and stroke thickness, making fixed image rules unreliable. This project learns visual patterns from labeled examples so a user can submit a digit image and receive a machine-learning prediction. It demonstrates image **classification**, one of the core computer-vision tasks in the course.

## Dataset & Model Used

- **Dataset:** [MNIST](http://yann.lecun.com/exdb/mnist/), downloaded through `torchvision.datasets.MNIST`.
- **Training data:** 60,000 labeled grayscale images; **test data:** 10,000 separate labeled images.
- **Input size:** 28 × 28 pixels, normalized with MNIST mean `0.1307` and standard deviation `0.3081`.
- **Augmentation:** random rotations up to ±10° and translations up to 10% during training only.
- **Model:** a compact CNN with two convolutional layers (16 and 32 channels), max pooling, a 64-unit fully connected layer, dropout (`0.25`), and ten output classes.
- **Training:** Adam optimizer, learning rate `0.001`, batch size `128`, two epochs, fixed random seed `42`.

The model is trained from scratch; no external API key or paid service is required.

## Workflow / Architecture

```mermaid
flowchart LR
    A[Image upload or MNIST sample] --> B[Grayscale conversion]
    B --> C[Foreground crop, centering and 28 x 28 resize]
    C --> D[Two-layer CNN]
    D --> E[Softmax probabilities]
    E --> F[Predicted digit and confidence]
```

The training pipeline applies augmentation, saves `artifacts/model.pt`, evaluates the held-out test set, and exports metrics, a confusion matrix, and real successful/failed predictions.

## Results & Evaluation

Evaluation used all **10,000 MNIST test images**. Macros give each digit class equal weight.

| Metric | Result |
|---|---:|
| Accuracy | **97.97%** |
| Macro precision | **97.99%** |
| Macro recall | **97.92%** |
| Macro F1 | **97.94%** |
| Test cross-entropy loss | **0.05699** |

The complete values, including per-class precision/recall/F1 and training history, are in [`artifacts/metrics.json`](artifacts/metrics.json). The class-by-class counts are in [`artifacts/confusion_matrix.csv`](artifacts/confusion_matrix.csv).

### Successful prediction

MNIST test image **4236** has label **5** and was correctly classified as **5** with approximately **100.00%** confidence.

![Successful MNIST prediction](artifacts/success.png)

### Failure case

MNIST test image **9729** has label **5** but was classified as **6** with **98.89%** confidence. This confident error is included to show a concrete limitation of the trained model.

![Misclassified MNIST example](artifacts/failure.png)

This failure provides a concrete target for improvement. More varied augmentation, additional training with learning-rate tuning, and a larger validation study could reduce similar errors. The current metrics describe MNIST test performance; photographed digits also depend on capture quality and preprocessing.

## Deployment / Optimization

`app.py` demonstrates real use through Streamlit: upload a PNG/JPEG/BMP image, optionally invert dark ink on white paper, inspect the processed model input, and view the predicted digit with probabilities. Inference runs locally on CPU and the trained state dictionary is included.

ONNX export and quantization are future optimization options for a production deployment.

## Technologies Used

- Python
- PyTorch and Torchvision
- Streamlit
- NumPy
- Pillow

## How to Run the Project

Requires Python 3.10+.

```bash
git clone https://github.com/zs2002/sdaia-digit-vision.git
cd sdaia-digit-vision
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and start the application:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. The trained model is included, so training is not required to use the app.

To reproduce training and evaluation:

```bash
python train.py --epochs 2
```

To use the notebook instead, open [`notebooks/train_and_evaluate.ipynb`](notebooks/train_and_evaluate.ipynb) and run its cells in order.

## Repository Structure

```text
├── app.py                         # Streamlit application
├── model.py                       # CNN, preprocessing and inference
├── train.py                       # Training and evaluation pipeline
├── notebooks/train_and_evaluate.ipynb
├── artifacts/                     # Model, metrics, confusion matrix and examples
└── requirements.txt
```

## Future Improvements

- Add a digit-drawing canvas and webcam/mobile capture flow.
- Validate on a second handwritten-digit dataset and collect representative real-world images.
- Tune the architecture and augmentation using a validation split.
- Export to ONNX and compare quantized model size, latency and accuracy.

## SDAIA Academy

Course organization: [SDAIA Academy on GitHub](https://github.com/SDAIAAcademy)
