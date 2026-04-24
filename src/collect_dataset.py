from pathlib import Path

import cv2


DATA_DIR = Path("data/train")
LETTERS = [chr(code) for code in range(ord("A"), ord("Z") + 1)]
IMAGES_PER_CLASS = 250
COUNTDOWN_FRAMES = 60


def ensure_class_dirs() -> None:
    for letter in LETTERS:
        (DATA_DIR / letter).mkdir(parents=True, exist_ok=True)


def get_roi_box(width: int, height: int) -> tuple[int, int, int, int]:
    box_size = min(width, height) // 2
    x1 = (width - box_size) // 2
    y1 = (height - box_size) // 2
    x2 = x1 + box_size
    y2 = y1 + box_size
    return x1, y1, x2, y2


def main() -> None:
    ensure_class_dirs()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("Dataset collection started.")
    print("Keys: [s] start/pause capture, [n] next letter, [q] quit")

    is_capturing = False
    letter_index = 0
    countdown = 0
    saved_for_letter = 0

    while letter_index < len(LETTERS):
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        x1, y1, x2, y2 = get_roi_box(w, h)
        roi = frame[y1:y2, x1:x2]

        letter = LETTERS[letter_index]
        class_dir = DATA_DIR / letter

        if is_capturing:
            if countdown > 0:
                countdown -= 1
            else:
                file_name = f"{letter}_{saved_for_letter:04d}.jpg"
                cv2.imwrite(str(class_dir / file_name), roi)
                saved_for_letter += 1
                if saved_for_letter >= IMAGES_PER_CLASS:
                    is_capturing = False
                    letter_index += 1
                    saved_for_letter = 0
                    countdown = COUNTDOWN_FRAMES

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"Letter: {letter} ({letter_index + 1}/26)",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Saved: {saved_for_letter}/{IMAGES_PER_CLASS}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

        if countdown > 0:
            cv2.putText(
                frame,
                f"Starting in: {countdown // 10}",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 200, 255),
                2,
                cv2.LINE_AA,
            )

        status = "CAPTURING" if is_capturing else "PAUSED"
        cv2.putText(
            frame,
            f"Status: {status}",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if is_capturing else (0, 165, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Collect Sign Dataset (A-Z)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            is_capturing = not is_capturing
            if is_capturing:
                countdown = COUNTDOWN_FRAMES
        if key == ord("n"):
            is_capturing = False
            letter_index += 1
            saved_for_letter = 0
            countdown = 0

    cap.release()
    cv2.destroyAllWindows()
    print("Collection finished.")


if __name__ == "__main__":
    main()
