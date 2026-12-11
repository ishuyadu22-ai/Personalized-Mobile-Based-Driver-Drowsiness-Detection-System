
import cv2
import numpy as np
import time
import os
import tensorflow as tf

from ultralytics import YOLO
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp


# =====================================
# PROJECT SETTINGS
# =====================================

YOLO_PATH = "weights/yolov11n-face.pt"
LANDMARKER_PATH = "face_landmarker.task"
MODEL_PATH = "models/augmented_drowsiness_model.keras"

IMG_SIZE = (128, 128)
THRESHOLD = 0.05

# Automatic eye image collection
SAVE_FOLDER = "eye_samples"
SAVE_INTERVAL = 1.0

os.makedirs(SAVE_FOLDER, exist_ok=True)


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

print("Loading CNN model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Loading YOLO face detector...")
detector = YOLO(YOLO_PATH)

print("Models loaded successfully!")
print("CNN input shape:", model.input_shape)
print("Classification threshold:", THRESHOLD)


# =====================================
# OPEN WEBCAM
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError(
        "Webcam could not be opened. Check camera permission."
    )

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# =====================================
# MEDIAPIPE VIDEO SETTINGS
# =====================================

base_options = python.BaseOptions(
    model_asset_path=LANDMARKER_PATH
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)


# =====================================
# MAIN WEBCAM LOOP
# =====================================

start_time = time.monotonic()
last_timestamp = -1
last_save_time = 0

try:

    with vision.FaceLandmarker.create_from_options(
        options
    ) as landmarker:

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Could not read webcam frame.")
                break

            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                print("KEY DETECTED:", key, chr(key))

            if key == ord("q"):
                break

            # Mirror webcam image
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

                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )
 

                cv2.imshow(
                    "Driver Drowsiness Detection",
                    frame
                )

                continue

            # Select face with highest confidence
            confidences = yolo_result.boxes.conf.cpu().numpy()
            best_index = int(np.argmax(confidences))

            x1, y1, x2, y2 = map(
                int,
                yolo_result.boxes.xyxy[best_index].cpu().numpy()
            )

            # Add padding around face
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
                continue

            # ---------------------------------
            # STEP 2: MEDIAPIPE LANDMARKS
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
                int((time.monotonic() - start_time) * 1000)
            )

            last_timestamp = timestamp

            result = landmarker.detect_for_video(
                mp_image,
                timestamp
            )

            # Draw face rectangle
            cv2.rectangle(
                frame,
                (fx1, fy1),
                (fx2, fy2),
                (0, 255, 0),
                2
            )

            if not result.face_landmarks:

                cv2.putText(
                    frame,
                    "LANDMARKS NOT DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

                cv2.imshow(
                    "Driver Drowsiness Detection",
                    frame
                )

                continue

            landmarks = result.face_landmarks[0]

            face_h, face_w = face_crop.shape[:2]

            # ---------------------------------
            # STEP 3: EXTRACT BOTH EYE CROPS
            # ---------------------------------

            eye_probabilities = []

            current_time = time.monotonic()

            save_images = (
                current_time - last_save_time
            ) >= SAVE_INTERVAL

            if save_images:
                cv2.imwrite(
                    os.path.join(SAVE_FOLDER, "debug_full_face.jpg"),
                    face_crop
                )

            captured_eye_crops = []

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

                if eye_crop.size == 0:
                    continue

                captured_eye_crops.append((name, eye_crop.copy()))

                # Save eye images automatically
                if save_images:

                    filename = (
                        f"{name.lower()}_"
                        f"{int(current_time * 1000)}.jpg"
                    )

                    save_path = os.path.join(
                        SAVE_FOLDER,
                        filename
                    )

                    cv2.imwrite(save_path, eye_crop)

                # Prepare CNN input
                # Prepare CNN input
                    eye_rgb = cv2.cvtColor(
                    eye_crop,
                    cv2.COLOR_BGR2RGB
                 )

                # Direct resize (same as training preprocessing)
                    resized = cv2.resize(eye_rgb, IMG_SIZE)

                    input_image = np.expand_dims(
                    resized.astype("float32"),
                    axis=0
                )
                
                # ---------------------------------
                # STEP 4: CNN PREDICTION
                # ---------------------------------

                prediction = model.predict(
                    input_image,
                    verbose=0
                )

                sleepy_probability = float(
                    np.squeeze(prediction)
                )
#                 print(
#     f"{name} | "
#     f"Crop: {eye_crop.shape} | "
#     f"Input Min: {input_image.min():.2f} | "
#     f"Input Max: {input_image.max():.2f} | "
#     f"Input Mean: {input_image.mean():.2f} | "
#     f"Input Std: {input_image.std():.2f} | "
#     f"Probability: {sleepy_probability:.10f}"
# )


                eye_probabilities.append(
                    sleepy_probability
                )

                # Draw eye crop rectangle
                cv2.rectangle(
                    frame,
                    (fx1 + ex1, fy1 + ey1),
                    (fx1 + ex2, fy1 + ey2),
                    (255, 0, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"{name}: {sleepy_probability:.2f}",
                    (20, 75 if name == "LEFT" else 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 0),
                    2
                )

            # Update image save timer after both eyes
            if save_images:
                last_save_time = current_time

            # ---------------------------------
            # STEP 5: FINAL PREDICTION
            # ---------------------------------

            if eye_probabilities:

                average_probability = float(
                    np.mean(eye_probabilities)
                )


                if average_probability >= THRESHOLD:
                    label = "DROWSY"
                    color = (0, 0, 255)

                else:
                    label = "AWAKE"
                    color = (0, 255, 0)

                print(
             f"\rSTATUS: {label} | Probability: {average_probability:.4f}",
             end="",
             flush=True
                )

                cv2.putText(
                    frame,
                    f"STATUS: {label}",
                    (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    color,
                    3
                )

                cv2.putText(
                    frame,
                    f"Sleepy Probability: {average_probability:.3f}",
                    (20, 185),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"Threshold: {THRESHOLD}",
                    (20, 215),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "EYES NOT DETECTED",
                    (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            # ---------------------------------
            # DISPLAY WEBCAM
            # ---------------------------------

            cv2.imshow(
                "Driver Drowsiness Detection",
                frame
            )

            # Keyboard dataset collection
            if key in (ord("o"), ord("c")):

                class_name = "awake" if key == ord("o") else "sleepy"
                timestamp = int(time.time() * 1000)

                saved_count = 0

                for eye_name, crop in captured_eye_crops:

                    filename = (
                        f"{class_name}_{eye_name.lower()}_{timestamp}.jpg"
                    )

                    save_path = os.path.join(
                        "data",
                        "webcam_eye_samples",
                        class_name,
                        filename
                    )

                    if cv2.imwrite(save_path, crop):
                        saved_count += 1

                print(f"Saved {saved_count} {class_name} eye crops.")

            elif key == ord("q"):
                break

finally:

    cap.release()
    cv2.destroyAllWindows()

    print("\nWebcam testing stopped.")
