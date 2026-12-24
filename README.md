# CAPTCHA-Scope

A computer vision project for recognizing alphanumeric text in synthetic CAPTCHA images using a Convolutional Recurrent Neural Network (CRNN).

The project explores image preprocessing, data augmentation, transfer learning, and sequence recognition using PyTorch.

## Architecture

- **ResNet18:** Visual feature extraction.
- **BiLSTM:** Sequential feature modeling.
- **CTC Loss:** Variable-length text recognition.

## Dataset

The project uses a subset of 45,000 synthetic CAPTCHA images containing uppercase letters, lowercase letters, and digits.

| Split | Samples |
|---|---:|
| Training | 36,000 |
| Validation | 4,500 |
| Testing | 4,500 |

## Repository Structure

```text
captcha-scope-crnn/
├── Dataset Exploration & Preparation/
├── preprocessing/
├── augmentation/
├── modelling/
├── experiments/
├── data_pipeline.py
├── requirements.txt
└── README.md
```

## Getting Started

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Open `modelling/CRNN_Modeling.ipynb` to explore the model architecture, training pipeline, and evaluation results.

## Technologies

Python, PyTorch, Torchvision, OpenCV, NumPy, Pandas, and Matplotlib.

## Project Purpose

Developed as an academic Computer Vision project to explore deep learning-based text recognition and evaluate its limitations on synthetic images.