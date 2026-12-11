# Personalized Mobile-Based Driver Drowsiness Detection System

## Project Overview

The Personalized Mobile-Based Driver Drowsiness Detection System is a machine learning-based application designed to detect driver drowsiness in real time using eye images captured through a camera.

The system analyzes eye conditions and classifies them as **AWAKE** or **DROWSY**. When repeated drowsiness is detected, it generates a visual warning and an audio alert to help improve driver safety.

## Key Features

- Real-time eye detection through a camera.
- Awake and drowsy state classification.
- Personalized eye-image model support.
- Visual warning for repeated drowsiness.
- Audio alert (beep) when drowsiness is detected.
- Mobile-accessible web application.
- Flask-based backend.

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- MediaPipe
- YOLO
- Flask
- HTML, CSS and JavaScript

## Datasets Used

The project uses the following eye and driver drowsiness datasets:

1. MRL Eye Dataset
2. NTHU-DDD Dataset
3. UTA-RLDD Dataset

## Model Performance

The trained model was evaluated on the separate MRL Eye Dataset test set.

| Metric | Result |
|---|---:|
| Test Accuracy | **93.21%** |
| Awake Precision | 0.95 |
| Awake Recall | 0.91 |
| Sleepy Precision | 0.91 |
| Sleepy Recall | 0.95 |
| Macro F1-Score | 0.93 |

**Note:** The reported 93.21% accuracy is specifically from the MRL test set. It should not be interpreted as combined accuracy across all three datasets.

## Application Workflow

1. The camera captures the driver's face and eye region.
2. YOLO and MediaPipe assist with face and eye-region processing.
3. The trained CNN model analyzes the eye images.
4. The system predicts AWAKE or DROWSY.
5. Repeated drowsiness predictions trigger a visual and audio alert.

## Project Structure

```text
Personalized-Mobile-Based-Driver-Drowsiness-Detection-System/
│
├── data/
├── models/
├── mobile_app/
├── src/
├── weights/
├── results/
├── requirements.txt
└── README.md
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/ishuyadu22-ai/Personalized-Mobile-Based-Driver-Drowsiness-Detection-System.git
```

2. Open the project folder:

```bash
cd Personalized-Mobile-Based-Driver-Drowsiness-Detection-System
```

3. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Run the Flask application:

```bash
python mobile_app/server.py
```

6. Open the application in your browser using the local address configured by the Flask server.

## Future Scope

- Improve model efficiency and prediction stability.
- Optimize the application for low-resource devices.
- Improve personalization for individual drivers.
- Explore native Android application development.
- Add further real-world testing under different lighting conditions.

## Project Repository

GitHub: https://github.com/ishuyadu22-ai/Personalized-Mobile-Based-Driver-Drowsiness-Detection-System

## Disclaimer

This project is developed for academic and research purposes. It is a driver-assistance prototype and should not replace safe driving practices or certified vehicle safety systems.
