# 3D Brain Tumor Segmentation Using Deep Learning

An end-to-end deep learning application for automatic brain tumor segmentation from 3D MRI scans using **MONAI SegResNet, PyTorch, FastAPI, and Streamlit**.

The system processes multi-modal MRI scans, predicts tumor regions, visualizes segmentation masks, and estimates tumor volumes in cm³.

## Overview

Brain tumor segmentation involves identifying and outlining abnormal tissue regions in MRI scans. Manual segmentation can be time-consuming, especially when working with 3D medical images.

This project explores an automated approach using a 3D convolutional neural network trained on the BraTS 2021 dataset.

The application provides an end-to-end pipeline covering model training, inference, backend API integration, and interactive visualization.

## Key Features

- 3D brain MRI segmentation using deep learning.
- MONAI-based SegResNet architecture.
- Multi-modal MRI processing (T1, T1ce, T2, FLAIR).
- Prediction of three tumor regions:
  - Whole Tumor (WT)
  - Tumor Core (TC)
  - Enhancing Tumor (ET)
- Sliding-window inference for memory-efficient 3D processing.
- Automated tumor volume estimation in cm³.
- FastAPI backend for model inference.
- Streamlit frontend for interactive visualization.
- Saved model weights for inference without retraining.

## System Architecture

```text
        3D MRI Scans
     (T1, T1ce, T2, FLAIR)
              |
              v
         Preprocessing
              |
              v
        SegResNet Model
           (MONAI)
              |
              v
     Sliding Window Inference
              |
              v
      Tumor Segmentation
         (WT / TC / ET)
              |
              v
       Volume Estimation
              |
              v
        FastAPI Backend
              |
              v
      Streamlit Frontend
              |
              v
      Interactive Results
```

## Model and Training

| Parameter | Configuration |
|---|---|
| Architecture | 3D SegResNet |
| Framework | PyTorch |
| Medical AI Library | MONAI |
| Dataset | BraTS 2021 |
| Training subset | 100 cases |
| Training samples | 80 |
| Validation samples | 20 |
| Input channels | 4 |
| Output channels | 3 |
| Patch size | 96 × 96 × 96 |
| Loss function | Dice Loss |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Training platform | Kaggle GPU |

The model uses 3D MRI patches, random flips, and intensity augmentation during training. The best-performing weights are saved based on validation performance.

## Evaluation

The model uses the **Dice Similarity Coefficient (DSC)** to evaluate segmentation quality.

Dice measures the overlap between predicted segmentation masks and ground-truth annotations.

A score of 1.0 represents perfect overlap, while 0 represents no overlap.

### Future Performance Improvements

With access to more powerful GPUs and computational resources, potential improvements include:

- Training on the complete BraTS dataset.
- Increasing training epochs and experimenting with larger patches.
- Exploring advanced segmentation architectures.
- Hyperparameter optimization.
- Test-time augmentation.
- Ensemble learning.

An ambitious future research target is to approach a Dice score of 0.95 on suitable tumor regions through architectural improvements, additional training data, and rigorous validation. This is a target, not a measured result or guaranteed performance.

## Tech Stack

- **Programming:** Python
- **Deep Learning:** PyTorch, MONAI
- **Medical Imaging:** NiBabel
- **Numerical Computing:** NumPy
- **Backend:** FastAPI
- **Frontend:** Streamlit
- **Training:** Kaggle GPU
- **Version Control:** Git, GitHub

## Project Structure

```text
Brain-Tumor-Segmentation/
│
├── models/
│   └── segresnet_best.pth
│
├── backend.py
├── config.py
├── frontend.py
├── predict.py
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sankalpvaish43/Brain-Tumor-Segmentation-3D.git

cd Brain-Tumor-Segmentation-3D
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify model weights

Ensure the trained model exists at:

```text
models/segresnet_best.pth
```

### 5. Start the backend

```bash
uvicorn backend:app --host 127.0.0.1 --port 8000
```

### 6. Start the frontend

Open another terminal:

```bash
streamlit run frontend.py
```

### 7. Run segmentation

1. Open the Streamlit application.
2. Upload four MRI modalities belonging to the same patient.
3. Click **Run Segmentation**.
4. View the predicted tumor regions.
5. Explore MRI slices and segmentation overlays.
6. Examine the estimated tumor volumes in cm³.

## Training the Model

Training is performed separately using Kaggle GPU resources.

1. Create a Kaggle notebook.
2. Enable GPU acceleration.
3. Add a compatible BraTS 2021 dataset.
4. Install the training dependencies:

```bash
pip install monai nibabel tqdm
```

5. Configure the dataset path in `config.py`.
6. Run:

```bash
python train.py
```

7. Download the saved model weights and place them in the `models/` directory.

## Future Scope

- Improve segmentation performance with larger datasets.
- Experiment with Attention U-Net, SwinUNETR, and nnU-Net.
- Implement ensemble-based segmentation.
- Integrate Grad-CAM for model explainability.
- Add interactive 3D tumor visualization.
- Generate downloadable PDF reports.
- Explore cloud deployment.
- Optimize inference speed and GPU utilization.

## Limitations and Disclaimer

- The current model is trained on a limited BraTS 2021 subset.
- Predictions may not generalize to all MRI scanners and patient populations.
- Performance depends on image quality and preprocessing.
- CPU inference can be computationally expensive.
- This project is intended for educational and research purposes only.

**This application is not clinically validated and must not be used for medical diagnosis or treatment decisions.**

## References

- BraTS 2021 Brain Tumor Segmentation Benchmark.
- Myronenko (2018), 3D MRI Brain Tumor Segmentation Using Autoencoder Regularization.
- [MONAI](https://monai.io/)
- [PyTorch](https://pytorch.org/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Streamlit](https://streamlit.io/)

---

**Developed with Python, Deep Learning, and Medical Imaging Technologies.**
