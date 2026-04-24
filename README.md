# Sign Language Detection (A-Z) using CNN

This project builds a Convolutional Neural Network (CNN) model to recognize the 26 English alphabet hand signs (`A` to `Z`) from images and webcam frames.

It is built with:
- Python
- TensorFlow / Keras
- OpenCV

## Project Structure

```
Sign Language Detection/
├── data/
│   └── train/                 # Put dataset folders here (A, B, C, ... Z)
├── models/
│   ├── sign_language_cnn.keras
│   └── class_names.json
├── src/
│   ├── collect_dataset.py
│   ├── train.py
│   └── predict_realtime.py
├── requirements.txt
└── README.md
```

## 1) Setup

Create and activate a virtual environment (recommended), then install dependencies:

```bash
pip install -r requirements.txt
```

## 2) Create Dataset (Recommended: Webcam Collection)

You can auto-collect your own dataset for all 26 letters:

```bash
python src/collect_dataset.py
```

Controls:
- `s` start/pause capture for current letter
- `n` skip to next letter
- `q` quit

The script creates folders `data/train/A` to `data/train/Z` and saves images inside them.

## 3) Dataset Format (if using your own images)

Place your training dataset inside `data/train/` in this format:

```
data/train/
├── A/
├── B/
├── C/
...
└── Z/
```

Each folder should contain images of that letter sign.

## 4) Train the CNN Model

Run:

```bash
python src/train.py
```

Outputs:
- `models/sign_language_cnn.keras`
- `models/class_names.json`

## 5) Real-time Prediction (Webcam)

Run:

```bash
python src/predict_realtime.py
```

Controls:
- Press `q` to quit.

## Notes

- Good lighting and clear hand visibility improve prediction quality.
- If your dataset background is very different from webcam background, accuracy may drop. Add more varied samples for better generalization.
- You can tune image size, batch size, and epochs directly in `src/train.py`.
- Training will now validate that all 26 classes (`A` to `Z`) exist before starting.
