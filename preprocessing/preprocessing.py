"""OpenCV preprocessing utilities for CAPTCHA-Scope.

All image functions accept a grayscale uint8 NumPy array (H, W).
The output is grayscale uint8 unless otherwise documented.
"""
from pathlib import Path
import cv2
import numpy as np

SUPPORTED_METHODS = ("raw", "gaussian", "clahe", "adaptive_threshold")

def read_grayscale(image_path):
    """Read an image as grayscale; raises a clear error if it cannot be read."""
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return image

def normalize_image(image, output_range=(0.0, 1.0), dtype=np.float32):
    """Scale uint8 pixels from [0,255] to the requested numeric range."""
    image = np.asarray(image)
    lo, hi = output_range
    scaled = image.astype(np.float32) / 255.0
    scaled = lo + scaled * (hi - lo)
    return scaled.astype(dtype)

def apply_preprocessing(image, method="raw", gaussian_kernel=(3, 3),
                        clahe_clip_limit=2.0, clahe_grid=(8, 8),
                        adaptive_block_size=11, adaptive_c=2):
    """Apply exactly one preprocessing variant (not a chained pipeline)."""
    if image is None or image.ndim != 2:
        raise ValueError("image must be a non-empty grayscale (H,W) array")
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"method must be one of {SUPPORTED_METHODS}")
    image = np.ascontiguousarray(image, dtype=np.uint8)

    if method == "raw":
        return image.copy()
    if method == "gaussian":
        return cv2.GaussianBlur(image, gaussian_kernel, 0)
    if method == "clahe":
        clahe = cv2.createCLAHE(
            clipLimit=float(clahe_clip_limit),
            tileGridSize=tuple(clahe_grid)
        )
        return clahe.apply(image)
    if method == "adaptive_threshold":
        block = int(adaptive_block_size)
        if block < 3:
            raise ValueError("adaptive_block_size must be >= 3")
        if block % 2 == 0:
            block += 1
        return cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, block, int(adaptive_c)
        )

def resize_and_pad(image, target_height=32, target_width=256,
                   pad_value=255, preserve_aspect=True):
    """Resize to fit HxW and pad on the right/bottom without stretching."""
    if target_height <= 0 or target_width <= 0:
        raise ValueError("target dimensions must be positive")
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("empty image")
    if preserve_aspect:
        scale = min(target_height / h, target_width / w)
        new_w = max(1, min(target_width, int(round(w * scale))))
        new_h = max(1, min(target_height, int(round(h * scale))))
    else:
        new_w, new_h = target_width, target_height
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_height, target_width), pad_value, dtype=np.uint8)
    # Center vertically; left-align horizontally to preserve reading order.
    top = (target_height - new_h) // 2
    canvas[top:top + new_h, :new_w] = resized
    return canvas

def preprocess_path(image_path, method="raw", target_height=32, target_width=256):
    """Convenience function: read -> chosen method -> fixed-size image."""
    image = read_grayscale(image_path)
    image = apply_preprocessing(image, method=method)
    return resize_and_pad(image, target_height, target_width)

def to_model_array(image, normalize=True):
    """Return HxW float32 array, suitable for conversion to [1,H,W] tensor."""
    if normalize:
        return normalize_image(image)
    return image.astype(np.float32)
