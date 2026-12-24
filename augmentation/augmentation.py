"""Conservative, label-preserving CAPTCHA image augmentations.

Augmentations change pixels only; the caller must keep the original text label.
Use low magnitudes: excessive transforms can crop or distort characters.
"""
import cv2
import numpy as np

def augment_image(image, rng=None, rotation_degrees=3.0,
                  shift_fraction=0.025, brightness_delta=0.10,
                  contrast_range=(0.90, 1.10), noise_std=3.0,
                  probability=0.8, pad_value=255):
    """Randomly apply small rotation/translation, brightness/contrast and noise.

    Args:
        image: grayscale uint8 array.
        rng: optional numpy.random.Generator for reproducibility.
        probability: probability of applying each augmentation family.
    Returns:
        Augmented grayscale uint8 image with the same HxW dimensions.
    """
    if image is None or image.ndim != 2:
        raise ValueError("image must be a grayscale (H,W) array")
    rng = rng or np.random.default_rng()
    out = np.asarray(image, dtype=np.uint8).copy()
    h, w = out.shape

    # Small rotation and affine translation in one transform.
    if rng.random() < probability:
        angle = float(rng.uniform(-rotation_degrees, rotation_degrees))
        tx = float(rng.uniform(-shift_fraction, shift_fraction) * w)
        ty = float(rng.uniform(-shift_fraction, shift_fraction) * h)
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        matrix[0, 2] += tx
        matrix[1, 2] += ty
        out = cv2.warpAffine(
            out, matrix, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=int(pad_value)
        )

    # Brightness and contrast.
    if rng.random() < probability:
        alpha = float(rng.uniform(*contrast_range))
        beta = float(rng.uniform(-brightness_delta, brightness_delta) * 255.0)
        out = np.clip(alpha * out.astype(np.float32) + beta, 0, 255).astype(np.uint8)

    # Mild additive Gaussian noise.
    if noise_std > 0 and rng.random() < probability:
        noise = rng.normal(0.0, noise_std, size=out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out
