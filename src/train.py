import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator


DATA_DIR = Path("data/train")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "sign_language_cnn.keras"
CLASS_PATH = MODEL_DIR / "class_names.json"
EXPECTED_CLASSES = [chr(code) for code in range(ord("A"), ord("Z") + 1)]

IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42


def build_model(num_classes: int) -> tf.keras.Model:
    model = models.Sequential(
        [
            layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR}. "
            "Create data/train/A ... data/train/Z with images."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        zoom_range=0.2,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=False,
        validation_split=0.2,
    )

    train_data = datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        seed=SEED,
    )

    val_data = datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        seed=SEED,
    )

    class_names = sorted(train_data.class_indices, key=train_data.class_indices.get)
    missing = [label for label in EXPECTED_CLASSES if label not in class_names]
    if missing:
        raise ValueError(
            "Training dataset is incomplete. Missing classes: "
            f"{', '.join(missing)}. Ensure folders A to Z exist in data/train."
        )

    with CLASS_PATH.open("w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    model = build_model(num_classes=len(class_names))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        )
    ]

    model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    loss, acc = model.evaluate(val_data, verbose=0)
    print(f"Validation accuracy: {acc:.4f}")
    print(f"Validation loss: {loss:.4f}")

    model.save(MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved class labels to: {CLASS_PATH}")


if __name__ == "__main__":
    main()
