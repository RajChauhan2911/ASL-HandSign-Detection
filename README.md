# 🤟 ASL Hand Sign Detection using MediaPipe and SVM

## 📌 Overview

This project is a real-time American Sign Language (ASL) hand sign detection system built using Python, MediaPipe, OpenCV, and Scikit-learn.

The system detects and classifies ASL hand signs using:
- MediaPipe Hand Landmarks
- Machine Learning (SVM)
- Real-time webcam input
- Landmark-based feature extraction

The project supports live prediction for ASL letters:

```text
A, B, C, D, S, T
```

The system includes:
- Dataset collection
- Feature extraction
- Model training
- Real-time webcam prediction

---

# 🧠 Features

✅ Real-time ASL hand sign detection  
✅ MediaPipe hand tracking  
✅ 21 hand landmark extraction  
✅ SVM-based classification  
✅ Live webcam prediction  
✅ Confidence score visualization  
✅ Prediction smoothing  
✅ Dataset collection system  
✅ Automatic landmark extraction  
✅ GridSearchCV hyperparameter tuning  
✅ Confusion matrix and classification report  

---

# 🛠️ Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy
- Scikit-learn
- Joblib

---

# 📂 Project Structure

```text
ASL-HandSign-Detection/
│
├── asl_dataset/
│   ├── A/
│   ├── B/
│   ├── C/
│   ├── D/
│   ├── S/
│   └── T/
│
├── asl_detection.py
├── landmarks.csv
├── asl_svm_model.pkl
├── label_encoder.pkl
├── README.md
└── requirements.txt
```

---

# ⚙️ Working Principle

## 1️⃣ Dataset Collection

The system records webcam clips for each ASL letter.

Features:
- Live webcam recording
- Countdown before recording
- Multiple clips per letter
- Automatic dataset organization

---

## 2️⃣ Hand Landmark Extraction

MediaPipe detects:
- 21 hand landmarks
- x, y, z coordinates

Total features extracted:

```text
63 features
```

The landmarks are:
- normalized
- centered
- scaled

to improve prediction accuracy.

---

## 3️⃣ Model Training

The project trains:
- SVM (Support Vector Machine) classifier

using:
- StandardScaler
- GridSearchCV
- Cross-validation

---

## 4️⃣ Real-Time Prediction

The webcam feed is processed in real time.

Pipeline:

```text
Webcam Frame
      ↓
MediaPipe Hand Detection
      ↓
Landmark Extraction
      ↓
Feature Normalization
      ↓
SVM Prediction
      ↓
Confidence Score
      ↓
Display Result
```

---

# 🎯 Supported ASL Letters

```text
A, B, C, D, S, T
```

---

# 📊 Machine Learning Features

- RBF Kernel SVM
- Hyperparameter tuning
- Stratified K-Fold validation
- Probability prediction
- Prediction smoothing

---

# 🖥️ Live Prediction Features

✅ Real-time webcam detection  
✅ Hand landmark visualization  
✅ Confidence percentage display  
✅ Probability bars  
✅ Prediction smoothing window  

---

# ▶️ How to Run

## Clone Repository

```bash
git clone https://github.com/your-username/ASL-HandSign-Detection.git
```

---

# 📦 Install Dependencies

```bash
pip install opencv-python mediapipe scikit-learn numpy joblib
```

---

# 📹 Collect Dataset

```bash
python asl_detection.py --mode collect
```

This records webcam clips for ASL letters.

---

# 🧠 Train Model

```bash
python asl_detection.py --mode train
```

This:
- extracts landmarks
- trains SVM model
- saves trained model

---

# 🤟 Run Live Prediction

```bash
python asl_detection.py --mode predict
```

---

# 📈 Model Outputs

The project generates:
- `landmarks.csv`
- `asl_svm_model.pkl`
- `label_encoder.pkl`

---

# 📚 Concepts Used

- Computer Vision
- Hand Tracking
- MediaPipe
- Machine Learning
- SVM Classification
- Landmark Detection
- Real-Time Prediction
- Feature Engineering


# 📈 Learning Outcomes

This project helped in understanding:

- MediaPipe hand tracking
- Landmark-based feature extraction
- Real-time computer vision
- SVM classifiers
- Hyperparameter tuning
- Webcam processing
- Machine Learning pipelines

---

# 👨‍💻 Author

Raj Chauhan

---

# ⭐ GitHub

If you found this project useful, consider giving it a ⭐ on GitHub.
