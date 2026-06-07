# DermAI — Skin Condition Classification System

## Overview

DermAI is an AI-based skin condition classification system built using **EfficientNetB0 transfer learning**. The model classifies uploaded dermatoscopic skin images into **10 skin condition categories**, displaying prediction confidence, top-3 predictions, model performance charts, prediction history, and downloadable PDF reports.

This work was presented as **Presenting Author at ICIPCN 2026** (6th International Conference on Image Processing & Capsule Networks, IEEE CIS-supported, Kathmandu University, Nepal) and published on IEEE Xplore.

📄 **Publication:** https://ieeexplore.ieee.org/document/11439006

> Created for educational and AI/ML portfolio purposes only. Not a medical diagnostic tool.

## Key Results

- **81% overall accuracy** across 10 disease classes
- Trained on **27,153 dermatoscopic images**
- Strong melanoma classification performance (high recall on the most clinically critical class)
- Architecture: EfficientNetB0 (ImageNet transfer learning) + CLAHE preprocessing + data augmentation

## Dataset

This project uses the **HAM10000 dermatoscopic dataset, expanded to 10 classes (27,153 images)** with additional dermatoscopic image data covering three common conditions beyond the original 7-class benchmark (acne, eczema, and healthy skin).

**Classes (10):**

```
0. akiec    - Actinic Keratoses
1. bcc      - Basal Cell Carcinoma
2. bkl      - Benign Keratosis-like Lesions
3. df       - Dermatofibroma
4. mel      - Melanoma
5. nv       - Melanocytic Nevi
6. vasc     - Vascular Lesions
7. acne     - Acne
8. eczema   - Eczema
9. healthy  - Healthy Skin
```

> **Note:** Class index order above must match `class_names.txt`, which defines the model's output mapping.

## Features

- Skin image upload + camera input
- EfficientNetB0-based classification
- Confidence score and top-3 predictions
- Prediction history
- Downloadable PDF report
- Accuracy and loss chart display
- Medical safety disclaimer

## Tech Stack

Python · TensorFlow · Keras · EfficientNetB0 · Streamlit · OpenCV (CLAHE) · ReportLab

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit web application |
| `derm_ai_model.keras` | Trained EfficientNetB0 model |
| `class_names.txt` | Class label mapping (model output order) |
| `train_model.py` | Model training script |
| `predict.py` | Standalone prediction script |
| `requirements.txt` | Python dependencies |
| `accuracy_chart.png`, `loss_chart.png` | Training performance charts |

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Live Demo

🔗 _Hugging Face Spaces demo: (add link once deployed)_

## Author

**Roopamalini R** — B.Tech Computer Science & Engineering (AI & ML), Kalasalingam Academy of Research and Education
[LinkedIn](https://linkedin.com/in/roopamalini) · [GitHub](https://github.com/Roopa174)
