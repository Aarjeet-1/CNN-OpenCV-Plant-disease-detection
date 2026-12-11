"""Train a CNN that answers only one question: is this photo a leaf?

The disease model has no "other" class, so a face, a room, or a blank page
still gets a disease name. This gate is trained on PlantVillage leaves against
everyday non-leaf photos (CIFAR-10) and sharp pictures that are not leaves.

Leaves are shown both gray and tinted, and non-leaves are shown in color and
in gray, so the decision is the leaf shape and texture rather than "this file
is grayscale".

    virtual_env/bin/python -m backend.train_leaf_gate
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

from backend.imaging import IMAGE_SIZE, read_image, resize_rgb
from backend.train import MIN_PER_CLASS, choose_variant

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
SEED = 42
MAX_PER_CLASS = 280
VAL_FRACTION = 0.18
BATCH_SIZE = 32
EPOCHS = 5
LEAF_RECALL_FLOOR = 0.97

TINTS = (
    (0.75, 1.05, 0.55),  # green
    (0.85, 1.0, 0.45),  # olive
    (1.05, 0.95, 0.4),  # yellowing
    (0.95, 0.72, 0.45),  # brown lesion
    (0.7, 0.85, 0.55),  # blue-green
)


def collect_leaf_paths() -> list[Path]:
    _folder, _name, grouped = choose_variant()
    rng = random.Random(SEED)
    paths: list[Path] = []
    for files in grouped.values():
        chosen = list(files)
        rng.shuffle(chosen)
        paths.extend(chosen[:MAX_PER_CLASS])
    rng.shuffle(paths)
    if len(paths) < MIN_PER_CLASS:
        raise SystemExit("Not enough leaf photos to train the leaf check.")
    return paths


def load_leaves(paths: list[Path]) -> np.ndarray:
    images = np.empty((len(paths), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    for index, path in enumerate(paths):
        images[index] = resize_rgb(read_image(str(path)), IMAGE_SIZE)
        if (index + 1) % 400 == 0 or index + 1 == len(paths):
            print(f"  leaves {index + 1}/{len(paths)}", flush=True)
    return images


def vary_leaf_color(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Keep some gray leaves and tint the rest, so color alone is not the signal."""
    varied = np.empty_like(images)
    for index, image in enumerate(images):
        if rng.random() < 0.35:
            varied[index] = image
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        tint = np.array(TINTS[int(rng.integers(0, len(TINTS)))], dtype=np.float32)
        tint *= float(rng.uniform(0.85, 1.15))
        colored = gray[..., None] * tint
        varied[index] = np.clip(colored, 0, 255).astype(np.uint8)
    return varied


def load_cifar(count: int, rng: np.random.Generator) -> np.ndarray:
    (photos, _), _ = keras.datasets.cifar10.load_data()
    pick = rng.choice(len(photos), size=count, replace=False)
    chosen = photos[pick]
    resized = np.empty((count, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    for index, image in enumerate(chosen):
        # Match the leaf pipeline: some stay colorful, some become gray.
        if rng.random() < 0.45:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        resized[index] = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)
    return resized


def make_synthetic(count: int, rng: np.random.Generator) -> np.ndarray:
    """Sharp non-leaf pictures: noise, documents, shapes, gradients, stripes."""
    images = np.empty((count, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    for index in range(count):
        kind = int(rng.integers(0, 5))
        if kind == 0:
            image = rng.integers(0, 256, size=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        elif kind == 1:
            color = rng.integers(180, 256, size=3, dtype=np.uint8)
            image = np.empty((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
            image[:] = color
            for _ in range(int(rng.integers(4, 9))):
                y = int(rng.integers(8, IMAGE_SIZE - 8))
                cv2.line(image, (12, y), (IMAGE_SIZE - 12, y), (40, 40, 40), 2)
        elif kind == 2:
            image = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
            image[:] = rng.integers(0, 256, size=3, dtype=np.uint8)
            for _ in range(8):
                center = (
                    int(rng.integers(0, IMAGE_SIZE)),
                    int(rng.integers(0, IMAGE_SIZE)),
                )
                radius = int(rng.integers(8, 48))
                color = tuple(int(v) for v in rng.integers(0, 256, size=3))
                cv2.circle(image, center, radius, color, thickness=-1)
        elif kind == 3:
            start = rng.integers(0, 256, size=3).astype(np.float32)
            end = rng.integers(0, 256, size=3).astype(np.float32)
            blend = np.linspace(0, 1, IMAGE_SIZE, dtype=np.float32)[:, None]
            column = start * (1 - blend) + end * blend
            image = np.broadcast_to(column[:, None, :], (IMAGE_SIZE, IMAGE_SIZE, 3)).copy()
            image = image.astype(np.uint8)
        else:
            tile = int(rng.integers(8, 28))
            image = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
            c0 = rng.integers(0, 256, size=3, dtype=np.uint8)
            c1 = rng.integers(0, 256, size=3, dtype=np.uint8)
            for y in range(0, IMAGE_SIZE, tile):
                for x in range(0, IMAGE_SIZE, tile):
                    image[y : y + tile, x : x + tile] = c0 if ((x + y) // tile) % 2 == 0 else c1
        if rng.random() < 0.4:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        images[index] = image
    return images


def split(images: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(images))
    images = images[order]
    labels = labels[order]
    val_count = max(1, int(round(len(images) * VAL_FRACTION)))
    return images[val_count:], labels[val_count:], images[:val_count], labels[:val_count]


def augment(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, 0.12)
    image = tf.clip_by_value(image, 0, 255)
    return image, label


def make_dataset(images: np.ndarray, labels: np.ndarray, training: bool) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(len(images), seed=SEED, reshuffle_each_iteration=True)
        dataset = dataset.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_model() -> keras.Model:
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    x = keras.applications.mobilenet_v2.preprocess_input(inputs)
    base = keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    )
    base.trainable = False
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="leaf_probability")(x)
    return keras.Model(inputs, outputs, name="leaf_gate")


def binary_scores(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    predicted = probabilities >= threshold
    leaf = y_true == 1
    true_positive = int(np.sum(predicted & leaf))
    false_positive = int(np.sum(predicted & ~leaf))
    false_negative = int(np.sum(~predicted & leaf))
    true_negative = int(np.sum(~predicted & ~leaf))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (true_positive + true_negative) / len(y_true) if len(y_true) else 0.0
    specificity = true_negative / (true_negative + false_positive) if true_negative + false_positive else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "specificity": round(specificity, 4),
    }


class ValidationMetrics(keras.callbacks.Callback):
    """Compute binary P/R/F1 on the validation set at the end of every epoch."""

    def __init__(self, val_x: np.ndarray, val_y: np.ndarray, threshold: float = 0.5) -> None:
        super().__init__()
        self.val_x = val_x
        self.val_y = val_y
        self.threshold = threshold
        self.history: list[dict[str, float]] = []

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        probabilities = self.model.predict(self.val_x, verbose=0).reshape(-1)
        scores = binary_scores(self.val_y, probabilities, self.threshold)
        self.history.append(scores)
        if logs is not None:
            logs.update({f"val_{key}": value for key, value in scores.items()})


def choose_threshold(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    best: dict | None = None
    for step in range(20, 91):
        threshold = step / 100
        called_leaf = probabilities >= threshold
        leaf = labels == 1
        other = ~leaf
        leaf_recall = float(np.mean(called_leaf[leaf])) if np.any(leaf) else 0.0
        other_recall = float(np.mean(~called_leaf[other])) if np.any(other) else 0.0
        accuracy = float(np.mean(called_leaf == leaf))
        eligible = leaf_recall >= LEAF_RECALL_FLOOR
        rank = (eligible, other_recall, accuracy)
        if best is None or rank > best["rank"]:
            best = {
                "rank": rank,
                "threshold": threshold,
                "leaf_recall": round(leaf_recall, 4),
                "nonleaf_recall": round(other_recall, 4),
                "accuracy": round(accuracy, 4),
            }
    assert best is not None
    best.pop("rank")
    return best


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED)
    print("Collecting leaf photos...", flush=True)
    leaves = vary_leaf_color(load_leaves(collect_leaf_paths()), rng)
    other_count = len(leaves)
    cifar_count = int(other_count * 0.7)
    synthetic_count = other_count - cifar_count
    print(f"Leaves: {len(leaves)}   CIFAR non-leaves: {cifar_count}   synthetic: {synthetic_count}", flush=True)
    others = np.concatenate(
        [load_cifar(cifar_count, rng), make_synthetic(synthetic_count, rng)],
        axis=0,
    )
    images = np.concatenate([leaves, others], axis=0)
    labels = np.concatenate(
        [np.ones(len(leaves), dtype=np.float32), np.zeros(len(others), dtype=np.float32)]
    )
    train_x, train_y, val_x, val_y = split(images, labels)
    print(f"Train {len(train_x)}   Validation {len(val_x)}", flush=True)

    model = build_model()
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "leaf_gate.keras"
    val_x_float = val_x.astype(np.float32)
    metrics_cb = ValidationMetrics(val_x_float, val_y)
    model.fit(
        make_dataset(train_x, train_y, training=True),
        validation_data=make_dataset(val_x, val_y, training=False),
        epochs=EPOCHS,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=2,
                restore_best_weights=True,
            ),
            metrics_cb,
        ],
    )
    model.save(model_path)

    probabilities = model.predict(val_x_float, verbose=0).reshape(-1)
    chosen = choose_threshold(probabilities, val_y)
    final_scores = binary_scores(val_y, probabilities, chosen["threshold"])
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tensorflow": tf.__version__,
        "architecture": "MobileNetV2 leaf gate",
        "image_size": IMAGE_SIZE,
        "train_images": int(len(train_x)),
        "val_images": int(len(val_x)),
        **chosen,
        "precision": final_scores["precision"],
        "f1": final_scores["f1"],
        "specificity": final_scores["specificity"],
        "history": metrics_cb.history,
    }
    (MODEL_DIR / "leaf_gate_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"Saved {model_path}  threshold {chosen['threshold']:.2f}  "
        f"leaf recall {chosen['leaf_recall']:.3f}  "
        f"non-leaf recall {chosen['nonleaf_recall']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
