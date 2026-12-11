"""OpenCV preprocessing shared by training and the prediction API."""

from __future__ import annotations

import cv2
import numpy as np

IMAGE_SIZE = 160
UPSCALE_EDGE = 1.02
DOWNSCALE_EDGE = 0.98


def _resize_preserve_detail(rgb: np.ndarray, size: int) -> np.ndarray:
    height, width = rgb.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("Invalid image dimensions.")

    scale_y = size / float(height)
    scale_x = size / float(width)
    scale = min(scale_x, scale_y)

    if scale > UPSCALE_EDGE:
        interpolation = cv2.INTER_CUBIC
    elif scale < DOWNSCALE_EDGE:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_LINEAR

    resized = cv2.resize(rgb, (size, size), interpolation=interpolation)

    # Mild unsharp mask to recover edge contrast lost during resize.
    if scale < 1.0:
        blurred = cv2.GaussianBlur(resized, (0, 0), 0.8)
        resized = cv2.addWeighted(resized, 1.12, blurred, -0.12, 0)
    return resized


def estimate_blur_score(bgr: np.ndarray) -> float:
    """Return a focus score where lower values are blurrier.

    The score combines contrast-normalized Laplacian variance and Tenengrad
    gradient energy after resizing to a stable analysis size so it behaves
    consistently across camera resolutions and leaf lighting.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    if height < 8 or width < 8:
        return 0.0

    # Normalize scale so scores are less tied to camera resolution.
    scale = 256.0 / float(min(height, width))
    if scale < 1.0:
        gray = cv2.resize(
            gray,
            (int(round(width * scale)), int(round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    denoised = cv2.GaussianBlur(gray, (3, 3), 0)
    contrast = float(np.std(denoised))
    if contrast < 5.0:
        return 0.0

    # Normalize edge energy by image contrast (clamped for very flat images)
    # so dark/low-contrast sharp leaves are not penalized as blurry.
    denom = max(contrast, 16.0) ** 2
    lap_var = float(cv2.Laplacian(denoised, cv2.CV_64F).var()) / denom

    grad_x = cv2.Sobel(denoised, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(denoised, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(grad_x * grad_x + grad_y * grad_y)) / denom

    return (85.0 * float(np.log1p(lap_var * 100.0))) + (
        15.0 * float(np.log1p(tenengrad * 10.0))
    )


def decode_image(image_bytes: bytes) -> np.ndarray:
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The file is not a readable image.")
    return image


def read_image(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def _colorfulness(bgr: np.ndarray) -> float:
    b, g, r = cv2.split(bgr)
    rg = np.abs(r.astype(np.int16) - g.astype(np.int16))
    rb = np.abs(r.astype(np.int16) - b.astype(np.int16))
    return float(np.mean(rg) + np.mean(rb))


def focus_leaf(bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Crop to the leaf when a clear foreground stands out from the background.

    Color photos use a green/yellow/brown mask. Grayscale PlantVillage photos
    use an inverted Otsu threshold, because the leaf is darker than the backdrop.
    """
    height, width = bgr.shape[:2]
    if _colorfulness(bgr) > 12:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (25, 25, 20), (95, 255, 255))
        yellow_brown = cv2.inRange(hsv, (5, 30, 20), (35, 255, 255))
        mask = cv2.bitwise_or(green, yellow_brown)
    else:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return bgr, False

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.12 * height * width:
        return bgr, False

    x, y, box_w, box_h = cv2.boundingRect(contour)
    pad = int(0.05 * max(box_w, box_h))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(width, x + box_w + pad)
    y1 = min(height, y + box_h + pad)
    if (x1 - x0) < 32 or (y1 - y0) < 32:
        return bgr, False
    return bgr[y0:y1, x0:x1], True


def resize_rgb(bgr: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize the whole photo. Used by the leaf check, which must see the full frame."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return _resize_preserve_detail(rgb, size)


def prepare_rgb(bgr: np.ndarray, size: int = IMAGE_SIZE) -> tuple[np.ndarray, bool]:
    """Return a uint8 RGB image of shape (size, size, 3) and whether it was cropped."""
    cropped, did_crop = focus_leaf(bgr)
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    resized = _resize_preserve_detail(rgb, size)
    return resized, did_crop


def estimate_lesion_percent(rgb: np.ndarray) -> float | None:
    """Rough share (0-100) of leaf pixels that look discolored or damaged.

    Green pixels count as healthy tissue; colored non-green pixels on the leaf
    count as damaged. Returns None for grayscale-style photos where a colour
    estimate would be misleading.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0].astype(np.int16)
    sat = hsv[..., 1].astype(np.int16)
    val = hsv[..., 2].astype(np.int16)

    if float(np.mean(sat)) < 20:
        return None

    leaf = (sat >= 40) & (val >= 25)
    total = int(np.count_nonzero(leaf))
    if total < 0.05 * leaf.size:
        return None

    green = (hue >= 35) & (hue <= 95)
    damaged = leaf & ~green
    return round(100.0 * float(np.count_nonzero(damaged)) / total, 1)


def augment_rgb(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    image = rgb
    if rng.random() < 0.5:
        image = cv2.flip(image, 1)
    if rng.random() < 0.5:
        image = cv2.flip(image, 0)
    if rng.random() < 0.8:
        factor = float(rng.uniform(0.85, 1.15))
        image = np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        angle = float(rng.uniform(-18, 18))
        height, width = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        image = cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    return image


def encode_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Could not encode preview image.")
    return buffer.tobytes()
