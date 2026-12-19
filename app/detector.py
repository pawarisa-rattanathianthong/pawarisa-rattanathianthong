import os
import threading
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import joblib


model_path = Path(
    os.getenv(
        "MODEL_PATH",
        "models/Original_RF_200.pkl"
    )
)

if not model_path.is_file():
    raise FileNotFoundError(
        f"Trained model not found: {model_path}"
    )

model = joblib.load(model_path)

mp_pose = mp.solutions.pose

pose = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

pose_lock = threading.Lock()


def detect_posture(frame):

    image_rgb = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    with pose_lock:
        results = pose.process(image_rgb)

    if not results.pose_landmarks:

        return frame, "Unknown position", False

    features = []

    for landmark in results.pose_landmarks.landmark:

        features.extend([
            landmark.x,
            landmark.y,
            landmark.z,
            landmark.visibility
        ])

    features = np.array(features).reshape(1, 132)

    prediction = model.predict(features)[0]

    return frame, prediction, True
