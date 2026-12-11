
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from ultralytics import YOLO
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp

from pathlib import Path
import numpy as np
import cv2
import time
import threading
import os

app = Flask(__name__)
CORS(app)

# =====================================
# PROJECT PATHS AND SETTINGS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "augmented_drowsiness_model.keras"
YOLO_PATH = BASE_DIR / "weights" / "yolov11n-face.pt"
LANDMARKER_PATH = BASE_DIR / "face_landmarker.task"

IMG_SIZE = (128, 128)
THRESHOLD = 0.05

model = None
detector = None
landmarker = None

last_timestamp = -1
processing_lock = threading.Lock()


# =====================================
# EYE LANDMARK INDICES
# =====================================

left_eye = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398
]

right_eye = [
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246
]


# =====================================
# LOAD MODELS
# =====================================

def load_detection_models():
    global model, detector, landmarker

    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        model = load_model(MODEL_PATH, compile=False)

    if detector is None:
        if not YOLO_PATH.exists():
            raise FileNotFoundError(f"YOLO model not found: {YOLO_PATH}")

        detector = YOLO(str(YOLO_PATH))

    if landmarker is None:
        if not LANDMARKER_PATH.exists():
            raise FileNotFoundError(
                f"Face landmarker file not found: {LANDMARKER_PATH}"
            )

        base_options = python.BaseOptions(
            model_asset_path=str(LANDMARKER_PATH)
        )

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1
        )

        landmarker = vision.FaceLandmarker.create_from_options(options)


# =====================================
# HEALTH CHECK
# =====================================

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "running",
        "model_exists": MODEL_PATH.exists(),
        "yolo_exists": YOLO_PATH.exists(),
        "landmarker_exists": LANDMARKER_PATH.exists()
    })


# =====================================
# DROWSINESS PREDICTION
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    global last_timestamp

    if "image" not in request.files:
        return jsonify({
            "status": "ERROR",
            "message": "Image file is required"
        }), 400

    raw = np.frombuffer(
        request.files["image"].read(),
        np.uint8
    )

    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({
            "status": "ERROR",
            "message": "Invalid image"
        }), 400

    try:
        with processing_lock:

            load_detection_models()

            # Match webcam preprocessing orientation
            frame = cv2.flip(frame, 1)

            frame_h, frame_w = frame.shape[:2]

            # ---------------------------------
            # STEP 1: YOLO FACE DETECTION
            # ---------------------------------

            yolo_result = detector.predict(
                frame,
                conf=0.25,
                verbose=False
            )[0]

            if (
                yolo_result.boxes is None
                or len(yolo_result.boxes) == 0
            ):
                return jsonify({
                    "status": "NO_FACE",
                    "message": "Face not detected. Face the camera."
                })

            confidences = yolo_result.boxes.conf.cpu().numpy()
            best_index = int(np.argmax(confidences))

            x1, y1, x2, y2 = map(
                int,
                yolo_result.boxes.xyxy[best_index].cpu().numpy()
            )

            # ---------------------------------
            # STEP 2: FACE CROP WITH PADDING
            # ---------------------------------

            face_width = x2 - x1
            face_height = y2 - y1

            px = int(face_width * 0.15)
            py = int(face_height * 0.20)

            fx1 = max(0, x1 - px)
            fy1 = max(0, y1 - py)
            fx2 = min(frame_w, x2 + px)
            fy2 = min(frame_h, y2 + py)

            face_crop = frame[fy1:fy2, fx1:fx2]

            if face_crop.size == 0:
                return jsonify({
                    "status": "NO_FACE",
                    "message": "Invalid face crop"
                })

            # ---------------------------------
            # STEP 3: MEDIAPIPE LANDMARKS
            # ---------------------------------

            rgb_face = cv2.cvtColor(
                face_crop,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_face
            )

            timestamp = max(
                last_timestamp + 1,
                int(time.monotonic() * 1000)
            )

            last_timestamp = timestamp

            result = landmarker.detect_for_video(
                mp_image,
                timestamp
            )

            if not result.face_landmarks:
                return jsonify({
                    "status": "EYES_NOT_DETECTED",
                    "message": "Face landmarks not detected. Improve lighting."
                })

            landmarks = result.face_landmarks[0]

            face_h, face_w = face_crop.shape[:2]

            # ---------------------------------
            # STEP 4: EXTRACT BOTH EYES
            # ---------------------------------

            eye_probabilities = []

            for name, indices in [
                ("LEFT", left_eye),
                ("RIGHT", right_eye)
            ]:

                points = np.array([
                    [
                        int(landmarks[i].x * face_w),
                        int(landmarks[i].y * face_h)
                    ]
                    for i in indices
                ])

                ex, ey, ew, eh = cv2.boundingRect(points)

                pad_x = int(ew * 0.50)
                pad_y = int(ew * 0.30)

                ex1 = max(0, ex - pad_x)
                ey1 = max(0, ey - pad_y)
                ex2 = min(face_w, ex + ew + pad_x)
                ey2 = min(face_h, ey + eh + pad_y)

                eye_crop = face_crop[ey1:ey2, ex1:ex2]
                debug_folder = BASE_DIR / "mobile_debug"
                debug_folder.mkdir(exist_ok=True)

                cv2.imwrite(
    str(debug_folder / f"{name.lower()}_eye.jpg"),
    eye_crop
)
   


                if eye_crop.size == 0:
                    continue

                # Same preprocessing as webcam_test.py
                eye_rgb = cv2.cvtColor(
                    eye_crop,
                    cv2.COLOR_BGR2RGB
                )

                resized = cv2.resize(
                    eye_rgb,
                    IMG_SIZE
                )

                input_image = np.expand_dims(
                    resized.astype(np.float32),
                    axis=0
                )

                # ---------------------------------
                # STEP 5: CNN PREDICTION
                # ---------------------------------

                prediction = model.predict(
                    input_image,
                    verbose=0
                )

                sleepy_probability = float(
                    np.squeeze(prediction)
                )

                eye_probabilities.append(sleepy_probability)

                print(
                    f"{name}: {sleepy_probability:.12e}"
                )

            # ---------------------------------
            # STEP 6: FINAL PREDICTION
            # ---------------------------------

            if not eye_probabilities:
                return jsonify({
                    "status": "EYES_NOT_DETECTED",
                    "message": "Eye crops could not be extracted"
                })

            average_probability = float(
                np.mean(eye_probabilities)
            )

            status = (
                "DROWSY"
                if average_probability >= THRESHOLD
                else "AWAKE"
            )

            print(
                f"STATUS: {status} | "
                f"Probability: {average_probability:.12e}"
            )

            return jsonify({
                "status": status,
                "sleepy_probability": round(
                    average_probability, 4
                ),
                "individual_eye_scores": [
                    round(score, 4)
                    for score in eye_probabilities
                ],
                "eyes_detected": len(eye_probabilities),
                "threshold": THRESHOLD,
                "message": "Prototype testing only."
            })

    except Exception as error:
        print("Prediction error:", error)

        return jsonify({
            "status": "ERROR",
            "message": str(error)
        }), 500


# =====================================
# RUN SERVER
# =====================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5050)),
        debug=False,
        threaded=True
    )
