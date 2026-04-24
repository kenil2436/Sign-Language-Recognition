import json
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model


MODEL_PATH = Path("models/sign_language_cnn.keras")
CLASS_PATH = Path("models/class_names.json")
IMG_SIZE = (64, 64)


def preprocess_roi(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    roi = frame[y1:y2, x1:x2]
    roi = cv2.resize(roi, IMG_SIZE)
    roi = roi.astype("float32") / 255.0
    roi = np.expand_dims(roi, axis=0)
    return roi


def main() -> None:
    if not MODEL_PATH.exists() or not CLASS_PATH.exists():
        raise FileNotFoundError(
            "Model or class labels not found. Train first with: python src/train.py"
        )

    model = load_model(MODEL_PATH)
    with CLASS_PATH.open("r", encoding="utf-8") as f:
        class_names = json.load(f)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Center ROI for hand placement.
        box_size = min(h, w) // 2
        x1 = (w - box_size) // 2
        y1 = (h - box_size) // 2
        x2 = x1 + box_size
        y2 = y1 + box_size

        input_img = preprocess_roi(frame, x1, y1, x2, y2)
        preds = model.predict(input_img, verbose=0)[0]
        idx = int(np.argmax(preds))
        confidence = float(preds[idx])
        label = class_names[idx]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"{label} ({confidence:.2f})",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Sign Language Detection (A-Z)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
