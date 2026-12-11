"""Train a MobileNetV2 classifier on the PlantVillage folders that contain images.

Run from the project root:

    virtual_env/bin/python -m backend.train

Color is used when it has photos. Otherwise segmented, then grayscale.
Empty class folders are skipped. Each class is capped so one large folder
does not dominate the run.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset

import numpy as np
import tensorflow as tf
from tensorflow import keras

from backend.imaging import IMAGE_SIZE, prepare_rgb, read_image

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "plantvillage dataset"
# DATASET_ROOT = load_dataset("mohanty/PlantVillage", "color", "segmented", "grayscale")
MODEL_DIR = ROOT / "models"

MAX_PER_CLASS = 480
MIN_PER_CLASS = 30
VAL_FRACTION = 0.18
BATCH_SIZE = 32
SEED = 42
HEAD_EPOCHS = 6
FINE_EPOCHS = 4

# img_height = 180
# img_width = 180

# train_ds = tf.keras.utils.image_dataset_from_directory(
#   DATASET_ROOT,
#   validation_split=0.2,
#   subset="training",
#   seed=123,
#   image_size=(img_height, img_width),
#   batch_size= BATCH_SIZE)



def choose_variant() -> tuple[Path, str, dict[str, list[Path]]]:
    best: tuple[int, str, Path, dict[str, list[Path]]] | None = None
    preference = {"color": 3, "segmented": 2, "grayscale": 1}
    for name in ("color", "segmented", "grayscale"):
        folder = DATASET_ROOT / name
        if not folder.is_dir():
            continue
        grouped: dict[str, list[Path]] = {}
        total = 0
        for class_dir in sorted(path for path in folder.iterdir() if path.is_dir()):
            files = [
                path
                for path in class_dir.iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ]
            if len(files) < MIN_PER_CLASS:
                continue
            grouped[class_dir.name] = files
            total += len(files)
        if total == 0:
            continue
        rank = (total, preference.get(name, 0))
        if best is None or rank > (best[0], preference.get(best[1], 0)):
            best = (total, name, folder, grouped)
    if best is None:
        raise SystemExit(
            f"No class folder under {DATASET_ROOT} has at least {MIN_PER_CLASS} images."
        )
    _, name, folder, grouped = best
    return folder, name, grouped


def split_items(grouped: dict[str, list[Path]]) -> tuple[list[str], list[tuple[Path, int]], list[tuple[Path, int]]]:
    rng = random.Random(SEED)
    class_names = sorted(grouped)
    train: list[tuple[Path, int]] = []
    val: list[tuple[Path, int]] = []
    for index, name in enumerate(class_names):
        files = list(grouped[name])
        rng.shuffle(files)
        files = files[:MAX_PER_CLASS]
        val_count = max(1, int(round(len(files) * VAL_FRACTION)))
        val_count = min(val_count, len(files) - 1)
        val.extend((path, index) for path in files[:val_count])
        train.extend((path, index) for path in files[val_count:])
    rng.shuffle(train)
    rng.shuffle(val)
    return class_names, train, val


def load_arrays(items: list[tuple[Path, int]]) -> tuple[np.ndarray, np.ndarray]:
    images = np.empty((len(items), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    labels = np.empty((len(items),), dtype=np.int32)
    for i, (path, label) in enumerate(items):
        rgb, _ = prepare_rgb(read_image(str(path)), IMAGE_SIZE)
        images[i] = rgb
        labels[i] = label
        if (i + 1) % 400 == 0 or i + 1 == len(items):
            print(f"  prepared {i + 1}/{len(items)}", flush=True)
    return images, labels


def augment(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, 0.12)
    image = tf.image.random_contrast(image, 0.9, 1.1)
    image = tf.clip_by_value(image, 0, 255)
    return image, label


def make_dataset(images: np.ndarray, labels: np.ndarray, training: bool) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(len(images), seed=SEED, reshuffle_each_iteration=True)
        dataset = dataset.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def class_weights(labels: np.ndarray, class_count: int) -> dict[int, float]:
    counts = np.bincount(labels, minlength=class_count).astype(np.float32)
    total = float(len(labels))
    return {index: total / (class_count * count) for index, count in enumerate(counts) if count > 0}


def macro_scores(y_true: np.ndarray, y_pred: np.ndarray, class_count: int) -> dict[str, float]:
    """Macro-averaged precision, recall and F1 plus the weighted F1."""
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)
    precision: list[float] = []
    recall: list[float] = []
    f1: list[float] = []
    support: list[int] = []
    for index in range(class_count):
        true_positive = confusion[index, index]
        false_positive = int(confusion[:, index].sum()) - true_positive
        false_negative = int(confusion[index, :].sum()) - true_positive
        p = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        r = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        precision.append(p)
        recall.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
        support.append(int(confusion[index, :].sum()))
    return {
        "precision": round(float(np.mean(precision)), 4),
        "recall": round(float(np.mean(recall)), 4),
        "f1": round(float(np.mean(f1)), 4),
        "weighted_f1": round(float(np.average(f1, weights=support)), 4),
    }


class ValidationMetrics(keras.callbacks.Callback):
    """Compute macro P/R/F1 on the validation set at the end of every epoch."""

    def __init__(self, val_x: np.ndarray, val_y: np.ndarray, class_count: int) -> None:
        super().__init__()
        self.val_x = val_x
        self.val_y = val_y
        self.class_count = class_count
        self.history: list[dict[str, float]] = []

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        probabilities = self.model.predict(self.val_x, verbose=0)
        predicted = np.argmax(probabilities, axis=1)
        scores = macro_scores(self.val_y, predicted, self.class_count)
        self.history.append(scores)
        if logs is not None:
            logs.update({f"val_{key}": value for key, value in scores.items()})


def build_model(class_count: int) -> tuple[keras.Model, keras.Model]:
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    x = keras.applications.mobilenet_v2.preprocess_input(inputs) #use of mobile net
    base = keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    )
    base.trainable = False
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(class_count, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="plant_disease")
    return model, base


def compile_model(model: keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    print("TensorFlow", tf.__version__, flush=True)
    variant_dir, variant, grouped = choose_variant()
    class_names, train_items, val_items = split_items(grouped)
    print(f"Variant: {variant} ({variant_dir})", flush=True)
    print(f"Classes ({len(class_names)}):", flush=True)
    for name in class_names:
        print(f"  {len(grouped[name]):5d}  {name}", flush=True)
    print(f"Using up to {MAX_PER_CLASS} images per class.", flush=True)
    print(f"Train images: {len(train_items)}   Validation images: {len(val_items)}", flush=True)

    print("Preparing training images with OpenCV...", flush=True)
    train_x, train_y = load_arrays(train_items)
    print("Preparing validation images with OpenCV...", flush=True)
    val_x, val_y = load_arrays(val_items)

    train_ds = make_dataset(train_x, train_y, training=True)
    val_ds = make_dataset(val_x, val_y, training=False)
    weights = class_weights(train_y, len(class_names))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "plant_disease.keras"
    model, base = build_model(len(class_names))
    compile_model(model, 1e-3)

    val_x_float = val_x.astype(np.float32)
    head_metrics = ValidationMetrics(val_x_float, val_y, len(class_names))
    fine_metrics = ValidationMetrics(val_x_float, val_y, len(class_names))
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=2,
        restore_best_weights=True,
    )
    checkpoint = keras.callbacks.ModelCheckpoint(
        str(model_path),
        monitor="val_accuracy",
        save_best_only=True,
    )

    print("Training the classifier head...", flush=True)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=HEAD_EPOCHS,
        class_weight=weights,
        callbacks=[early_stop, checkpoint, head_metrics],
    )

    print("Fine-tuning the top of MobileNetV2...", flush=True)
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    compile_model(model, 1e-5)
    fine_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_EPOCHS,
        class_weight=weights,
        callbacks=[early_stop, checkpoint, fine_metrics],
    )

    # Checkpoint already holds the best weights. Reload so meta matches the file.
    model = keras.models.load_model(model_path)
    val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)
    probabilities = model.predict(val_ds, verbose=0)
    predicted = np.argmax(probabilities, axis=1)
    overall = macro_scores(val_y, predicted, len(class_names))
    per_class = []
    for index, name in enumerate(class_names):
        mask = val_y == index
        correct = int(np.sum(predicted[mask] == index))
        total = int(np.sum(mask))
        per_class.append(
            {
                "label": name,
                "val_images": total,
                "val_accuracy": round(correct / total, 4) if total else None,
            }
        )
        print(f"  {name}: {correct}/{total}", flush=True)

    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tensorflow": tf.__version__,
        "architecture": "MobileNetV2",
        "image_size": IMAGE_SIZE,
        "variant": variant,
        "dataset": str(variant_dir),
        "classes": class_names,
        "train_images": len(train_items),
        "val_images": len(val_items),
        "val_loss": round(float(val_loss), 4),
        "val_accuracy": round(float(val_accuracy), 4),
        "precision": overall["precision"],
        "recall": overall["recall"],
        "f1": overall["f1"],
        "weighted_f1": overall["weighted_f1"],
        "per_class": per_class,
        "head_epochs_ran": len(history.history.get("loss", [])),
        "fine_tune_epochs_ran": len(fine_history.history.get("loss", [])),
        "head_history": head_metrics.history,
        "fine_tune_history": fine_metrics.history,
    }
    (MODEL_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {model_path}", flush=True)
    print(f"Validation accuracy: {meta['val_accuracy']:.3f}", flush=True)


if __name__ == "__main__":
    main()
